from pathlib import Path
import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
ROOT=Path(__file__).resolve().parent
FORECAST=ROOT/"outputs"/"inventory_forecast.csv"
st.set_page_config(page_title="Demand & Inventory Planner",layout="wide")
st.title("Demand Forecasting & Inventory Optimization")
if os.getenv("SYNTHETIC_SMOKE_TEST") == "1":
    st.warning("Synthetic CI fixture data — this screenshot does not represent real M5 results.")
if not FORECAST.exists():
    st.warning("Run python download_data.py && python forecast.py first."); st.stop()
df=pd.read_csv(FORECAST)
metrics_path=ROOT/"outputs"/"forecast_metrics.json"
if metrics_path.exists():
    metrics=json.loads(metrics_path.read_text())
    if metrics.get("data_source"):
        st.info(metrics["data_source"])
    st.caption(metrics.get("evaluation_protocol",""))
    if metrics.get("models"):
        st.subheader("Holdout model comparison")
        st.dataframe(pd.DataFrame(metrics["models"]).T, use_container_width=True)
        st.caption("Forward forecast model: "+metrics.get("forecast_model","Not specified"))
series=st.selectbox("Product / store series",sorted(df.series_id.unique()))
g=df[df.series_id==series]
st.plotly_chart(px.line(g,x="day_ahead",y="forecast_units",markers=True,title="28-day forecast (units)"),use_container_width=True)
a,b,c=st.columns(3)
on_hand=a.number_input("Current on-hand units",min_value=0,value=50)
lead=b.number_input("Supplier lead time (days)",min_value=1,max_value=28,value=7)
service=c.selectbox("Service-level safety factor",["90%","95%","98%"],index=1)
z={"90%":1.28,"95%":1.645,"98%":2.054}[service]
daily=float(g.forecast_units.mean()); sigma=float(g.holdout_rmse_units.iloc[0]) if "holdout_rmse_units" in g else float(g.forecast_units.std(ddof=0))
lead_demand=float(g.sort_values("day_ahead").head(lead).forecast_units.sum()); safety=z*sigma*(lead**0.5); reorder=lead_demand+safety
target=float(g.forecast_units.sum())+safety; suggested=max(0,round(target-on_hand))
x,y=st.columns(2); x.metric("Estimated reorder point",f"{reorder:,.1f} units"); y.metric("Suggested order quantity",f"{suggested:,} units")
st.caption("Safety stock uses holdout RMSE when available; otherwise forecast variability is a heuristic, not calibrated uncertainty. Planning estimate only. Lead time, stock-on-hand and service-level assumptions are supplied by the user; validate supplier constraints before ordering.")
