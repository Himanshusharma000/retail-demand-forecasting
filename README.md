# Demand Forecasting & Inventory Optimization

**Portfolio case study | Forecasting + operations analytics**

![Forecasting dashboard](docs/screenshots/dashboard.png)

> The committed screenshot is explicitly labelled as synthetic CI fixture data. It demonstrates the interface only; it is not a result from the real M5 dataset.

Forecasts daily unit sales from the M5 Walmart retail forecasting dataset and converts forecasts into transparent replenishment guidance. The project uses time-ordered holdout evaluation, compares seasonal-naive and moving-average baselines with a gradient-boosting model, reports MAE/RMSE/WAPE, and calculates reorder points from a user-entered on-hand inventory, lead time and service level.

> **Data:** M5 is a historical Kaggle competition dataset covering Walmart product/store sales. It is subject to Kaggle competition rules; download it through Kaggle after accepting those rules. Raw files are not committed because the complete dataset is hundreds of MB.

## Download
1. Create/enable a Kaggle API token in your Kaggle account and place `kaggle.json` in the standard Kaggle config directory.
2. Accept the competition rules: https://www.kaggle.com/competitions/m5-forecasting-accuracy
3. Run:
```bash
pip install -r requirements.txt
pip install -r requirements-kaggle.txt  # required only for Kaggle data download
python download_data.py
python forecast.py
streamlit run app.py
```

## Required source files
`sales_train_validation.csv`, `calendar.csv`, and `sell_prices.csv`. Downloaded files remain under `data/raw/`.

## Outputs

`outputs/forecast_metrics.json`, `outputs/inventory_forecast.csv`, and `outputs/inventory_forecast.db`. SQL examples are in `sql/analysis.sql`.

## Evaluation design
- Uses chronological train/validation windows; no random shuffling.
- Compares 7-day seasonal naive, 28-day moving average and gradient boosting.
- Reports MAE, RMSE and WAPE on the same holdout window.
- Forecasts are limited to selected product/store series to keep laptop memory requirements reasonable.
- Reorder point = expected demand during lead time + safety stock. Current on-hand stock is user input, not a supplied M5 field.

## Verification status
The GitHub Actions workflow runs a synthetic M5-shaped smoke test and validates forecast files and the SQLite output. A full run on the real Kaggle M5 dataset remains pending Kaggle rule acceptance and API credentials.

## Important caveats
The M5 data is historical and competition-restricted. Inventory on-hand, supplier lead times and service-level targets are not present in the sales files; the dashboard asks the user to enter these assumptions. The output is a planning illustration, not a verified Walmart inventory policy.
