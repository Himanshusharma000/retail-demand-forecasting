# DemandIQ — Retail forecasting and inventory planning
## Business problem
Planning teams need estimates of future sales and transparent reorder scenarios. This verified path uses UK positive merchandise sales from UCI Online Retail II, the same historical source as RetailIQ for a different purpose. The separate original M5 competition route requires Kaggle credentials and rule acceptance; it is not claimed as verified.
## Verified real-data evidence
30 selected SKUs, 840 test SKU-days, holdout Nov 11–Dec 8 2011. Validation MAE selected Moving average. Holdout MAE 81.75 units, RMSE 170.16 units, WAPE 119.43%. Seasonal naive and gradient boosting are comparison models. The high WAPE is a material limitation. Do not present this as an accurate production forecast.
## Architecture
Historical workbook → UK merchandise sales filter → SKU/day panel → training-only SKU selection → chronological validation/test split → recursive 28-day comparison → validation-based model selection → future forecast output and diagnostics → inventory scenario dashboard.
## Technology and why
Python/Pandas for daily aggregation and lagged features; NumPy for calculations; scikit-learn HistGradientBoosting for nonlinear benchmark; seasonal naive and moving average as simple baselines; SQLite for saved forecast outputs; Streamlit/Plotly for exploration.
## Dashboard interpretation
Overview: compare portfolio volume and high forecast SKUs. Forecast explorer: select a SKU and inspect daily/weekly estimates. Inventory planner: specify on-hand units, supplier lead time, nominal service factor and review period; view illustrative lead-time demand, safety allowance and reorder point. Model evaluation: compare MAE, RMSE and WAPE; validation choice must not use test metrics. Holdout diagnostics: actual vs recursive forecasts generated after rerunning historical training. Downloads: CSV and JSON.
## Formulas
MAE = mean absolute error; RMSE = square root of mean squared error; WAPE = absolute error sum divided by absolute observed sales sum × 100. Reorder point = forecast lead-time demand + illustrative safety allowance. Safety allowance uses error proxy × nominal factor × square root of lead time; it is not a calibrated inventory policy.
## Limitations
Recorded sales can differ from demand because stockouts are unknown. Zero-filled dates are no observed transactions, not confirmed zero demand. High errors mean the forecasts need better model/feature validation. No inventory, supplier or cost data; no verified service-level achievement. M5 and UCI results use different evaluation protocols.
## Reproduce
pip install -r requirements.txt; python forecast_historical.py; streamlit run app.py. Run test_historical.py for the labelled synthetic smoke test. Inspect outputs/forecast_metrics.json, inventory_forecast.csv and holdout_predictions.csv.
## Interview checklist
1. Why not randomly shuffle time series? 2. What is a recursive forecast? 3. Why select SKUs on training only? 4. Why compare against simple baselines? 5. Why can WAPE exceed 100%? 6. How would you improve forecast accuracy with additional data?
## Best career alignment
Supply Chain Analyst, Inventory Analyst, Demand Planning Analyst, Operations Analyst, Data Scientist.
## Practice
Plot one SKU, reproduce a seasonal baseline, inspect a 28-day holdout without tuning on it, compare a replenishment scenario with a different lead time, and communicate error honestly.
