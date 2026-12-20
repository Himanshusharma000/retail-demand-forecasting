-- Run: sqlite3 outputs/inventory_forecast.db < sql/analysis.sql
SELECT series_id,
       ROUND(AVG(forecast_units),2) AS avg_daily_demand,
       ROUND(SUM(forecast_units),0) AS forecast_28d_units,
       ROUND(MAX(forecast_units),2) AS peak_daily_demand
FROM inventory_forecast
GROUP BY series_id
ORDER BY forecast_28d_units DESC;
