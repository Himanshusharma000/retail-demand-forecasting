# SQL extension

The M5 raw sales file is in wide format with one column per day. For SQL practice, load the generated `outputs/inventory_forecast.csv` into SQLite as `inventory_forecast` and use:

```sql
SELECT series_id,
       AVG(forecast_units) AS avg_daily_demand,
       SUM(forecast_units) AS forecast_28d_units,
       MAX(forecast_units) AS peak_daily_demand
FROM inventory_forecast
GROUP BY series_id
ORDER BY forecast_28d_units DESC;
```

This makes the forecast output queryable; it does not imply that the Kaggle competition data itself was originally stored in a relational database.
