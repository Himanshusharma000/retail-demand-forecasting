from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
ROOT=Path(__file__).resolve().parent; RAW=ROOT/"data"/"raw"; OUT=ROOT/"outputs"
def wape(y,p): return float(np.abs(y-p).sum()/max(np.abs(y).sum(),1)*100)
def main():
    OUT.mkdir(exist_ok=True)
    sales_path=RAW/"sales_train_validation.csv"
    if not sales_path.exists(): raise FileNotFoundError("Run python download_data.py first.")
    # Sample a deterministic subset of SKUs for local reproducibility and memory safety.
    wide=pd.read_csv(sales_path,nrows=500)
    calendar=pd.read_csv(RAW/"calendar.csv")
    dcols=sorted((c for c in wide.columns if c.startswith("d_")), key=lambda c: int(c.split('_')[1]))
    if len(dcols)<84: raise ValueError("At least 84 daily observations are required.")
    # Select the 30 highest-volume SKUs using only pre-holdout sales.
    wide=wide.assign(total=wide[dcols[:-28]].sum(axis=1)).nlargest(30,"total")
    rows=[]
    dates=pd.to_datetime(calendar.set_index('d').loc[dcols,'date']).reset_index(drop=True)
    for _,r in wide.iterrows():
        y=r[dcols].to_numpy(dtype=float)
        for i,val in enumerate(y):
            rows.append((r.id, r.item_id, r.store_id, dates.iloc[i], float(val)))
    df=pd.DataFrame(rows,columns=["series_id","item_id","store_id","date","units"])
    # Last 28 days are held out; model features are strictly lagged.
    features=[]
    for sid,g in df.groupby("series_id"):
        g=g.sort_values("date").copy()
        g["lag_1"]=g.units.shift(1); g["lag_7"]=g.units.shift(7); g["lag_28"]=g.units.shift(28)
        g["roll7"]=g.units.shift(1).rolling(7).mean(); g["dow"]=g.date.dt.dayofweek; g["month"]=g.date.dt.month
        features.append(g)
    d=pd.concat(features).dropna().reset_index(drop=True)
    cutoff=d.date.max()-pd.Timedelta(days=27)
    train=d[d.date<cutoff]; test=d[d.date>=cutoff]
    cols=["lag_1","lag_7","lag_28","roll7","dow","month"]
    model=HistGradientBoostingRegressor(max_iter=120,learning_rate=.06,l2_regularization=1.0,random_state=42)
    model.fit(train[cols],train.units); pred=np.maximum(0,model.predict(test[cols]))
    # Baselines evaluated on the exact same test rows.
    naive=np.maximum(0,test.lag_7.to_numpy())
    moving=np.maximum(0,test[["lag_1","lag_7","lag_28"]].mean(axis=1).to_numpy())
    actual=test.units.to_numpy()
    metrics={"evaluation_protocol":"Rolling one-step-ahead holdout: actual prior-day sales are available when predicting each holdout day; this is not a fixed-origin 28-day backtest.","test_rows":int(len(test)),"series_count":int(test.series_id.nunique()),"holdout_start":str(test.date.min().date()),"holdout_end":str(test.date.max().date()),"models":{}}
    for name,p in [("Seasonal naive (lag 7)",naive),("Mean of lags 1,7,28",moving),("HistGradientBoosting",pred)]:
        metrics["models"][name]={"MAE":float(mean_absolute_error(actual,p)),"RMSE":float(np.sqrt(mean_squared_error(actual,p))),"WAPE_percent":wape(actual,p)}
    synthetic=wide.id.astype(str).str.startswith("FIXTURE_").all()
    metrics["data_source"]="Synthetic M5-shaped fixture" if synthetic else "M5-shaped input files (verify original source)"
    metrics["ci_fixture_used"]=bool(synthetic)
    metrics["forecast_model"]="HistGradientBoostingRegressor (used for the forward 28-day recursive forecast)"
    (OUT/"forecast_metrics.json").write_text(json.dumps(metrics,indent=2))
    # Refit the selected gradient-boosting model on all available history, then forecast recursively.
    model.fit(d[cols],d.units)
    forecast_rows=[]
    last_date=df.date.max()
    for sid,g in df.groupby("series_id"):
        history=list(g.sort_values("date").units.to_numpy(dtype=float))
        for step in range(1,29):
            future_date=last_date+pd.Timedelta(days=step)
            row=pd.DataFrame([{
                "lag_1":history[-1],"lag_7":history[-7],"lag_28":history[-28],
                "roll7":float(np.mean(history[-7:])),"dow":future_date.dayofweek,"month":future_date.month
            }],columns=cols)
            value=max(0.0,float(model.predict(row)[0]))
            forecast_rows.append((sid,step,value)); history.append(value)
    forecasts=pd.DataFrame(forecast_rows,columns=["series_id","day_ahead","forecast_units"])
    forecasts.to_csv(OUT/"inventory_forecast.csv",index=False)
    with sqlite3.connect(OUT/"inventory_forecast.db") as con:
        forecasts.to_sql("inventory_forecast",con,if_exists="replace",index=False)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
