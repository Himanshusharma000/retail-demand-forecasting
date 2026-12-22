"""Credential-free fixed-origin evaluation on real UCI Online Retail II sales."""
from pathlib import Path
import argparse
import json
import sqlite3
from urllib.request import urlretrieve
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
HORIZON = 28
METHODS = ("Seasonal naive", "Moving average", "HistGradientBoosting")
FEATURES = ["lag1", "lag7", "lag28", "mean7", "dow", "month"]


def load_sales():
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "online_retail_ii.zip"
    if not archive.exists():
        urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        with z.open(name) as f:
            sheets = pd.read_excel(f, sheet_name=None, engine="openpyxl")
    data = pd.concat(sheets.values(), ignore_index=True)
    data.columns = data.columns.str.strip()
    date = pd.to_datetime(data["InvoiceDate"], errors="coerce").dt.normalize()
    qty = pd.to_numeric(data["Quantity"], errors="coerce")
    keep = (data["Country"].eq("United Kingdom") & qty.gt(0)
            & pd.to_numeric(data["Price"], errors="coerce").gt(0)
            & ~data["Invoice"].astype(str).str.upper().str.startswith("C")
            & data["StockCode"].astype(str).str.match(r"^\d{5}[A-Za-z]?$")
            & date.notna())
    sales = pd.DataFrame({"date": date[keep], "sku": data.loc[keep, "StockCode"].astype(str),
                          "units": qty[keep]})
    grouped = sales.groupby(["date", "sku"]).units.sum()
    # Exclude the final observed calendar day, which may be incomplete.
    days = pd.date_range(sales.date.min(), sales.date.max() - pd.Timedelta(days=1))
    return grouped.unstack(fill_value=0).reindex(days, fill_value=0)


def features(history, date):
    return [history[-1], history[-7], history[-28], np.mean(history[-7:]),
            date.dayofweek, date.month]


def fit(panel):
    frames = []
    for sku in panel.columns:
        y = panel[sku]
        f = pd.DataFrame({"lag1": y.shift(1), "lag7": y.shift(7),
                          "lag28": y.shift(28), "mean7": y.shift(1).rolling(7).mean(),
                          "dow": y.index.dayofweek, "month": y.index.month, "units": y})
        frames.append(f.dropna())
    rows = pd.concat(frames)
    model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.06,
                                            l2_regularization=1, random_state=42)
    model.fit(rows[FEATURES], rows.units)
    return model


def predict(panel, model, method, horizon=HORIZON):
    history = {sku: list(panel[sku].astype(float)) for sku in panel.columns}
    future = pd.date_range(panel.index[-1] + pd.Timedelta(days=1), periods=horizon)
    result = []
    for date in future:
        x = pd.DataFrame([features(h, date) for h in history.values()], columns=FEATURES)
        if method == "Seasonal naive":
            p = x.lag7.to_numpy()
        elif method == "Moving average":
            p = x.mean7.to_numpy()
        else:
            p = model.predict(x)
        p = np.maximum(0, p)
        for sku, value in zip(history, p):
            history[sku].append(float(value))
        result.append(p)
    return pd.DataFrame(result, index=future, columns=panel.columns)


def score(actual, forecast):
    y, p = actual.to_numpy(), forecast.to_numpy()
    error = y - p
    denominator = np.abs(y).sum()
    return {"MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "WAPE_percent": float(100 * np.abs(error).sum() / denominator) if denominator else None}


def evaluate(panel, out, *, real_source=False):
    if len(panel) < 112:
        raise ValueError("At least 112 days of history are required")
    if panel.isna().any().any() or (panel < 0).any().any():
        raise ValueError("Panel must contain nonnegative and complete daily observations")
    # Select products before either holdout to avoid future-informed selection.
    train_end = len(panel) - 2 * HORIZON
    skus = panel.iloc[:train_end].sum().nlargest(30).index
    panel = panel[skus]
    train, valid, test = panel.iloc[:train_end], panel.iloc[train_end:-HORIZON], panel.iloc[-HORIZON:]
    model = fit(train)
    validation = {m: score(valid, predict(train, model, m)) for m in METHODS}
    winner = min(METHODS, key=lambda m: validation[m]["MAE"])
    before_test = panel.iloc[:-HORIZON]
    model = fit(before_test)
    predictions = {m: predict(before_test, model, m) for m in METHODS}
    metrics = {"data_source": "UCI Online Retail II (historical UK positive merchandise sales)" if real_source else "Synthetic test fixture",
               "dataset_url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii" if real_source else None,
               "evaluation_data_type": "REAL_UCI_RETAIL_II" if real_source else "SYNTHETIC_FIXTURE", "ci_fixture_used": not real_source,
               "evaluation_protocol": "Fixed-origin 28-day recursive validation and test; SKU selection uses training only; model selected by validation MAE.",
               "series_count": int(len(skus)), "test_rows": int(test.size),
               "holdout_start": str(test.index.min().date()), "holdout_end": str(test.index.max().date()),
               "validation": validation, "models": {m: score(test, p) for m, p in predictions.items()},
               "forecast_model": winner,
               "limitations": "Observed sales, not unconstrained demand; zero-filled no-transaction days, no stock availability data."}
    errors = test - predictions[winner]
    error_rmse = np.sqrt((errors ** 2).mean())
    future = predict(panel, fit(panel), winner)
    forecasts = future.rename_axis("date").reset_index().melt(id_vars="date", var_name="series_id", value_name="forecast_units")
    forecasts["day_ahead"] = (forecasts.date - panel.index[-1]).dt.days
    forecasts["holdout_rmse_units"] = forecasts.series_id.map(error_rmse)
    out.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(out / "inventory_forecast.csv", index=False)
    observed=test.rename_axis("date").reset_index().melt(id_vars="date",var_name="series_id",value_name="actual")
    for name, prediction in predictions.items():
        long=prediction.rename_axis("date").reset_index().melt(id_vars="date",var_name="series_id",value_name=name)
        observed=observed.merge(long,on=["date","series_id"],validate="one_to_one")
    observed.to_csv(out / "holdout_predictions.csv",index=False)
    with sqlite3.connect(out / "inventory_forecast.db") as con:
        forecasts.assign(date=forecasts.date.astype(str)).to_sql("inventory_forecast", con, if_exists="replace", index=False)
    (out / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    evaluate(load_sales(), args.output, real_source=True)
