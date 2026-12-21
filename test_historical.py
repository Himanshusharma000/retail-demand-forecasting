import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_historical import evaluate, predict, score, fit

# Synthetic unit test only; do not publish these metrics as real retail results.
rng = np.random.default_rng(7)
dates = pd.date_range("2020-01-01", periods=130)
panel = pd.DataFrame({"A": rng.poisson(12, len(dates)), "B": rng.poisson(4, len(dates))}, index=dates)
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    result = evaluate(panel, out)
    assert result["test_rows"] == 56
    assert result["ci_fixture_used"] is True
    assert result["forecast_model"] in result["models"]
    f = pd.read_csv(out / "inventory_forecast.csv")
    assert len(f) == 56 and f.forecast_units.ge(0).all()
    assert f.day_ahead.min() == 1 and f.day_ahead.max() == 28
    assert f.holdout_rmse_units.ge(0).all()
    assert json.loads((out / "forecast_metrics.json").read_text()) == result
print("Fixed-origin forecasting unit test passed.")
