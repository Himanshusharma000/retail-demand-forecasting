import html
from pathlib import Path
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
NAVY="#14263d"; TEAL="#087f8c"; BLUE="#4266e5"; PALETTE=[TEAL,BLUE,"#f59e0b","#8b5cf6","#e76d82"]
def design(title):
    st.set_page_config(page_title=title, page_icon="📊",layout="wide")
    st.markdown("""<style>
    .stApp{background:#f5f7fb} [data-testid="stMainBlockContainer"]{max-width:1500px;padding:2rem 2.5rem}
    [data-testid="stSidebar"]{background:#fff;border-right:1px solid #dce5f0} [data-testid="stHeader"]{background:#f5f7fb}
    h1,h2,h3{letter-spacing:-.04em;color:#14263d} [data-testid="stMetric"]{background:white;border:1px solid #e0e7f0;border-radius:18px;padding:20px;min-height:110px}
    [data-testid="stMetricValue"]{font-weight:750;color:#14263d;font-size:clamp(1.4rem,2vw,2.1rem)}
    [data-testid="stPlotlyChart"]{background:white;border:1px solid #e0e7f0;border-radius:18px;padding:8px}
    .hero{background:linear-gradient(115deg,#14263d,#1c4768 70%,#087f8c);color:white;border-radius:23px;padding:32px 36px;margin:0 0 24px}
    .hero h1{color:#fff;margin:0 0 8px;font-size:clamp(1.8rem,3vw,2.8rem)} .hero p{color:#d5ebf4;margin:0;line-height:1.6}
    .eyebrow{color:#b7e9e7;font-size:.77rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;margin-bottom:10px}
    @media(max-width:800px){[data-testid="stMainBlockContainer"]{padding:1rem}.hero{padding:20px}}
    </style>""",unsafe_allow_html=True)
def hero(name,section,subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(section)}</div><h1>{html.escape(name)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)
def plot(fig,height=385):
    fig.update_layout(height=height,paper_bgcolor="white",plot_bgcolor="white",font=dict(color=NAVY,family="Arial",size=13),colorway=PALETTE,margin=dict(l=28,r=25,t=45,b=30),legend=dict(orientation="h",y=-.17))
    fig.update_xaxes(showgrid=False);fig.update_yaxes(gridcolor="#e8eef5",zeroline=False)
    st.plotly_chart(fig,theme=None,width="stretch",config={"displaylogo":False})
def table(df):
    st.dataframe(df,hide_index=True,width="stretch")
def csv(df,name):
    st.download_button("Download "+name,df.to_csv(index=False).encode("utf-8"),name,"text/csv")
def json_download(data,name):
    st.download_button("Download "+name,json.dumps(data,indent=2),name,"application/json")
def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}
import os
NAME="Demand Forecasting & Inventory Optimization"
design("DemandIQ | Inventory Intelligence")
st.sidebar.title("DemandIQ")
page=st.sidebar.radio("Workspace",["Executive overview","Forecast explorer","Inventory planner","Model evaluation","Holdout diagnostics","Learning & downloads"])
hero(NAME,page,"Historical sales forecasting and transparent inventory planning scenarios")
path=OUT/"inventory_forecast.csv"
metrics=load_json(OUT/"forecast_metrics.json")
if os.getenv("SYNTHETIC_SMOKE_TEST")=="1" or metrics.get("ci_fixture_used"):st.warning("Synthetic CI fixture data — this screenshot does not represent real M5 results.")
if not path.exists():
    st.warning("Run python forecast_historical.py to generate real UCI retail results.")
    st.stop()
f=pd.read_csv(path)
st.info(metrics.get("data_source","Source not verified; inspect the local data."))
st.caption(metrics.get("evaluation_protocol",""))
models=pd.DataFrame(metrics.get("models",{})).T.rename_axis("Model").reset_index()
model=metrics.get("forecast_model","Not documented")
series=st.sidebar.selectbox("Product / store series",sorted(f.series_id.unique()))
g=f[f.series_id==series].sort_values("day_ahead")
total=float(g.forecast_units.sum())
def comparison():
    if models.empty:st.info("Model metrics unavailable.");return
    plot(px.bar(models,x="Model",y="MAE",title="Holdout MAE · lower is better",color_discrete_sequence=[TEAL]))
    table(models);csv(models,"forecast_comparison.csv")
if page=="Executive overview":
    a,b,c,d=st.columns(4)
    a.metric("Series",f'{f.series_id.nunique():,}');b.metric("Forecast horizon",f'{f.day_ahead.max()} days');c.metric("Selected model",model.split(" (")[0]);d.metric("Selected SKU units",f"{total:,.0f}")
    m=f.groupby("day_ahead",as_index=False).forecast_units.sum()
    plot(px.area(m,x="day_ahead",y="forecast_units",title="Portfolio sales forecast · all tracked series",color_discrete_sequence=[TEAL]))
    ranking=f.groupby("series_id",as_index=False).forecast_units.sum().sort_values("forecast_units",ascending=False)
    plot(px.bar(ranking.head(10).sort_values("forecast_units"),x="forecast_units",y="series_id",orientation="h",title="Highest forecast volume",color_discrete_sequence=[BLUE]))
    if not models.empty and model in models.Model.values:
        wape=models.loc[models.Model.eq(model),"WAPE_percent"].iloc[0]
        if pd.notna(wape) and wape>=100: st.warning(f"Selected model holdout WAPE is {wape:.1f}%. Large errors limit operational reliance; use these forecasts as baseline illustrations.")
    csv(ranking,"portfolio_forecast_summary.csv")
elif page=="Forecast explorer":
    st.subheader(f"Series {series}")
    plot(px.line(g,x="date" if "date" in g else "day_ahead",y="forecast_units",markers=True,title="28-day forecast (units)",color_discrete_sequence=[TEAL]))
    weekly=g.assign(Week=((g.day_ahead-1)//7)+1).groupby("Week",as_index=False).forecast_units.sum()
    plot(px.bar(weekly,x="Week",y="forecast_units",title="Forecast units by week",color_discrete_sequence=[BLUE]))
    table(g);csv(g,"selected_series_forecast.csv");csv(f,"all_series_forecast.csv")
elif page=="Inventory planner":
    st.subheader("Replenishment scenario")
    a,b,c=st.columns(3)
    onhand=a.number_input("Current on-hand units",min_value=0,value=50)
    lead=b.number_input("Supplier lead time (days)",min_value=1,max_value=int(g.day_ahead.max()),value=min(7,int(g.day_ahead.max())))
    service=c.selectbox("Nominal service factor",["90%","95%","98%"],index=1)
    review=st.slider("Additional review period (days)",0,int(g.day_ahead.max())-int(lead),min(7,int(g.day_ahead.max())-int(lead))) if int(lead)<int(g.day_ahead.max()) else 0
    z={"90%":1.282,"95%":1.645,"98%":2.054}[service]
    sigma=float(g.holdout_rmse_units.iloc[0]) if "holdout_rmse_units" in g and pd.notna(g.holdout_rmse_units.iloc[0]) else float(g.forecast_units.std(ddof=0))
    demand=float(g.head(int(lead)).forecast_units.sum())
    safety=z*sigma*np.sqrt(lead);reorder=demand+safety
    target=float(g.head(int(lead+review)).forecast_units.sum())+safety
    suggestion=max(0,int(np.ceil(target-onhand)))
    a,b,c,d=st.columns(4);a.metric("Lead-time demand",f"{demand:,.0f}");b.metric("Safety allowance",f"{safety:,.0f}");c.metric("Estimated reorder point",f"{reorder:,.0f}");d.metric("Suggested units",f"{suggestion:,}")
    st.warning("Below illustrative reorder point" if onhand<=reorder else "Above illustrative reorder point")
    plot(go.Figure([go.Bar(name="Forecast demand",x=["Lead time"],y=[demand],marker_color=TEAL),go.Bar(name="Safety allowance",x=["Lead time"],y=[safety],marker_color=BLUE)]).update_layout(barmode="stack",title="Reorder point components"))
    st.caption("Planning heuristic: lead-time sales plus a safety allowance. RMSE is an error proxy, not a calibrated standard deviation; nominal service percentages are not guaranteed. No stockout, supplier or inventory observations are available.")
    csv(pd.DataFrame([dict(series_id=series,on_hand=onhand,lead_days=lead,review_days=review,nominal_service=service,lead_demand=demand,safety_allowance=safety,reorder_point=reorder,suggested_units=suggestion)]),"inventory_scenario.csv")
elif page=="Model evaluation":
    comparison()
    if metrics.get("validation"):
        v=pd.DataFrame(metrics["validation"]).T.rename_axis("Model").reset_index()
        st.subheader("Validation results — selection by MAE");table(v);csv(v,"validation_comparison.csv")
    st.write("MAE = average absolute error in units; RMSE penalizes large misses; WAPE = total absolute error divided by observed sales. Lower values are better.")
    st.caption("Model choice is based on validation, not the test results. Compare protocols only when identical.")
    if metrics:json_download(metrics,"forecast_metrics.json")
elif page=="Holdout diagnostics":
    p=OUT/"holdout_predictions.csv"
    if p.exists():
        h=pd.read_csv(p)
        h=h[h.series_id==series]
        if h.empty:st.info("No holdout data for this series.")
        else:
            cols=[c for c in h if c not in ("date","series_id")]
            plot(px.line(h,x="date",y=cols,title="Actual sales vs recursive holdout forecasts"),450)
            table(h);csv(h,"holdout_predictions.csv")
    else:st.info("Rerun python forecast_historical.py to generate per-series holdout diagnostics.")
    if "holdout_rmse_units" in g:st.metric("Selected series holdout RMSE",f'{g.holdout_rmse_units.iloc[0]:,.1f} units')
else:
    st.subheader("Understand the workflow")
    st.markdown("**1. Aggregate:** build daily SKU-level sales from historical transaction lines.\n\n**2. Split:** choose top SKUs from training only; use separate chronological validation and test blocks.\n\n**3. Forecast:** compare seasonal naive, moving average and lag-based gradient boosting recursively.\n\n**4. Plan:** translate forecast units into scenario-based replenishment estimates.")
    st.write("Best fit: Supply Chain Analyst, Operations Analyst, Demand Planning Analyst and applied Data Scientist.")
    st.markdown("[UCI source](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [Repository](https://github.com/Himanshusharma000/retail-demand-forecasting)")
    if metrics:json_download(metrics,"forecast_metrics.json")
    csv(f,"forecast_series.csv")
st.caption("Historical educational analytics only · observed sales are not unconstrained demand · no production inventory claims.")
