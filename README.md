<div align="center">

# Retail Demand Forecasting & Inventory Planning

**Time-series modelling with transparent replenishment assumptions**

[![CI](https://github.com/Himanshusharma000/retail-demand-forecasting/actions/workflows/python-quality.yml/badge.svg)](https://github.com/Himanshusharma000/retail-demand-forecasting/actions/workflows/python-quality.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Forecasting](https://img.shields.io/badge/Analytics-Time%20Series-6A5ACD)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B)

[Explore the code](https://github.com/Himanshusharma000/retail-demand-forecasting) · [M5 Kaggle dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) · [View workflow](https://github.com/Himanshusharma000/retail-demand-forecasting/actions)

</div>

---

## Premium portfolio workspace

This repository is part of the three-project analytics suite. The [learning guide](docs/LEARNING_GUIDE.md) provides a verified project walkthrough, business use cases, formulas, technology explanations, interview questions and practice tasks. The shared one-command Mac setup and localhost launcher are available in [the portfolio hub](https://github.com/Himanshusharma000/ecommerce-business-intelligence/tree/main/portfolio).

The published UCI holdout results in [forecast_metrics.json](docs/historical/forecast_metrics.json) cover 30 SKUs and 840 observations. Moving average won validation; its test MAE is 81.75 units, RMSE 170.16 units, WAPE 119.43%. High error is a material limitation. The updated pipeline exports actual and recursive holdout predictions; rerun `python forecast_historical.py` to generate them. The separate M5 route remains unverified on real M5 data.

## Project overview

Retail demand planning requires more than producing a line on a chart. Forecasts need a time-aware evaluation strategy, meaningful baselines and clear assumptions before they can inform replenishment decisions.

This project uses the Walmart M5 retail sales competition data as its intended real-data source. It compares simple forecasting baselines with a gradient-boosting approach, evaluates predictions chronologically, and translates demand estimates into reorder guidance using inventory and lead-time inputs supplied by the user.

![Forecasting dashboard](docs/screenshots/dashboard.png)

> **Screenshot and CI data notice:** The committed dashboard screenshot and automated smoke test use a synthetic M5-shaped fixture. They demonstrate that the application and pipeline run; they are not results from the real Kaggle M5 dataset. A full real-data run remains pending Kaggle competition-rule acceptance and API credentials.

## Credential-free real historical retail evaluation

The original M5 workflow remains available and requires Kaggle access. A separate reproducible path uses **UCI Online Retail II**, the same historical transaction source used in the e-commerce portfolio project but for a different task: SKU-level daily sales forecasting.

```bash
pip install -r requirements.txt openpyxl
python test_historical.py
python forecast_historical.py
streamlit run app.py
```

The public-data pipeline aggregates positive UK merchandise sales by product/day, selects the highest-volume 30 SKUs using training history only, and uses disjoint chronological 28-day validation and test blocks. Each model is evaluated recursively from a fixed origin without access to actual holdout sales. The final forward model is chosen by validation MAE, not by test results. The dashboard displays data provenance, evaluation metrics and a planning illustration using holdout RMSE when available.

[Public real retail workflow](https://github.com/Himanshusharma000/retail-demand-forecasting/actions/workflows/public-retail-evaluation.yml) generates and publishes derived metrics and a dashboard screenshot in `docs/historical/` after a successful run. Until then, no real-data scores are claimed. This is not M5 data, and recorded sales are not unconstrained demand. Source: Chen, D. (2012), UCI Online Retail II, [DOI](https://doi.org/10.24432/C5CG6D), CC BY 4.0.

## Business questions

- How well do simple seasonal and moving-average baselines perform?
- Does a feature-based gradient-boosting model improve on those baselines?
- How large are forecast errors in units and relative terms?
- How might forecast demand translate into a reorder point under explicit stock and lead-time assumptions?
- How sensitive are replenishment recommendations to user-entered planning inputs?

## Workflow and architecture

```mermaid
flowchart TD
    A[M5 sales, calendar and price files] --> B[Select product/store series]
    B --> C[Build time-based features]
    C --> D[Chronological holdout evaluation]
    D --> E[Compare baselines and ML model]
    E --> F[MAE / RMSE / WAPE]
    E --> G[Recursive 28-day forecast]
    H[User stock, lead time, service level] --> I[Reorder point calculation]
    G --> I
    I --> J[Streamlit planning dashboard]
```

## Forecasting methodology

The workflow compares:

- **Seasonal naive baseline** — uses recent seasonal demand as a simple benchmark.
- **Moving-average baseline** — smooths recent demand over a defined historical window.
- **Gradient boosting** — uses engineered lag and calendar features to model demand patterns.

### Evaluation design

The holdout is chronological rather than randomly shuffled. The rolling one-step-ahead evaluation uses actual prior-day sales as history when predicting each subsequent holdout day. This is different from a fixed-origin multi-step backtest.

The forward 28-day forecast is recursive: after the first forecast step, later steps use earlier predicted values where future actual sales are unavailable. This distinction matters because recursive forecast error can accumulate over the horizon.

Reported measures:

| Metric | Interpretation |
|---|---|
| MAE | Average absolute error in sales units |
| RMSE | Error measure that penalises larger misses more strongly |
| WAPE | Absolute error relative to total actual demand |

## Inventory planning assumptions

The project calculates a planning reorder point using forecast demand during lead time plus a safety-stock allowance. The dashboard asks the user to supply current stock, supplier lead time and service-level assumptions.

These values are **not supplied by the M5 sales files**. The result is a transparent planning illustration, not a verified Walmart replenishment policy. A production inventory system would also need constraints such as pack sizes, minimum order quantities, supplier calendars, shelf life, stockouts and actual on-hand inventory.

## Technology

- Python and Pandas for data preparation
- scikit-learn for feature-based forecasting
- Time-series feature engineering and chronological evaluation
- SQLite and SQL for storing/querying outputs
- Streamlit for interactive forecast and inventory exploration

## Run locally

### 1. Prepare Kaggle access

1. Create a Kaggle API token in your Kaggle account.
2. Accept the M5 competition rules: https://www.kaggle.com/competitions/m5-forecasting-accuracy
3. Configure the Kaggle API credentials using Kaggle's documented method.

### 2. Install and run

```bash
git clone https://github.com/Himanshusharma000/retail-demand-forecasting.git
cd retail-demand-forecasting

python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -r requirements-kaggle.txt
python download_data.py
python forecast.py
streamlit run app.py
```

Required source files include:

- `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

The large raw competition files are downloaded locally and are not committed to the repository.

## Generated outputs

- `outputs/forecast_metrics.json` — forecast evaluation metrics.
- `outputs/inventory_forecast.csv` — forecast and planning output.
- `outputs/inventory_forecast.db` — SQLite database.
- `sql/analysis.sql` — example analytical queries.

## Data source and terms

Walmart Recruiting. **M5 Forecasting — Accuracy** competition dataset.  
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Access is subject to Kaggle's competition rules and data terms. The real-data workflow requires the user to accept those rules and configure an API token. Do not redistribute restricted competition files.

## Verification status

The automated GitHub Actions workflow uses a small synthetic M5-shaped fixture to validate core pipeline behavior, generated outputs and the dashboard screenshot. This is a smoke test—not a substitute for evaluating on the full competition dataset.

**Latest successful smoke-test workflow:** [Open GitHub Actions run](https://github.com/Himanshusharma000/retail-demand-forecasting/actions/runs/50578253863)


## Run the real M5 evaluation in GitHub Actions

A separate manually triggered workflow is available at [Real M5 data evaluation](https://github.com/Himanshusharma000/retail-demand-forecasting/actions/workflows/real-m5-evaluation.yml). It downloads the competition files, runs the real-data pipeline and uploads the metrics/forecast files as a workflow artifact. It does not commit restricted Kaggle source data to GitHub.

Before running it:

1. Accept the M5 competition rules while signed in to Kaggle: https://www.kaggle.com/competitions/m5-forecasting-accuracy.
2. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**.
3. Add `KAGGLE_USERNAME` with your Kaggle username.
4. Add `KAGGLE_KEY` with the API key from your Kaggle API credentials.
5. Open the workflow link above, choose **Run workflow**, and start it on the `main` branch.
6. When it finishes, open the run and download the `real-m5-evaluation-results` artifact.

Do not paste Kaggle credentials into an issue, README, source file or chat. Keep them in GitHub Actions secrets. The existing synthetic smoke-test workflow remains separate and must not be described as real-data evaluation.

## Limitations and responsible interpretation

- The automated CI result is based on synthetic fixture data.
- Full real M5 data evaluation has not yet been verified in this repository workflow; the separate public UCI data route has its own run status.
- The historical M5 competition period is not a current retail demand benchmark.
- Inventory availability, supplier lead time and service level are user assumptions.
- Forecast accuracy does not by itself establish financial savings or operational impact.

---

<div align="center">

**Built as a transparent forecasting and operations-analytics portfolio case study.**

</div>
