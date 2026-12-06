# Telco Churn Intelligence Dashboard

A live-filtering analytics dashboard for exploring customer churn patterns in the telecommunications industry. Built with **Streamlit** and **Plotly**, this project transforms a static CSV snapshot into an interactive command center for retention analysis.

---

## Overview

This dashboard analyzes the **IBM Telco Customer Churn** dataset — a snapshot of 7,043 customer accounts with 21 source fields. It reveals which customer segments are most likely to leave, what drives their decisions, and the revenue impact of churn.

Every chart, KPI, and table recomputes live as you adjust filters in the sidebar, making it suitable for ad-hoc exploration, stakeholder demos, and data-driven retention strategy meetings.

---

## Features

### Dashboard Tabs

| Tab | Purpose |
|---|---|
| **Overview** | Churn split, rate by contract & internet service, risk heatmap (contract × tenure), tenure distribution |
| **Churn Drivers** | Account-factor comparison (with vs. without each add-on), payment method analysis, billing pressure, tenure-vs-charges scatter |
| **Revenue & Tenure** | Stacked revenue by contract, churn risk over lifetime, average bill by stage, lifetime value distribution |
| **Customer Explorer** | Sortable account ledger, CSV export, single-account inspector with add-on chips |

### Interactive Controls

- **Quick segments** — one-click presets: *High-risk*, *Loyal long-term*, *New customers*, *Premium spend*
- **Filters** — contract, internet service, payment method, gender, senior citizen, paperless billing, tenure range, monthly charges range, customer-ID search
- **Reset all filters** — restores the full customer base

### KPI Cards

Six live metrics at the top of the dashboard:
- Accounts in view
- Churn rate (with delta vs. base)
- Churned accounts
- Monthly revenue
- Revenue lost per month
- Average tenure

---

## Tech Stack

| Layer | Tool |
|---|---|
| App framework | [Streamlit](https://streamlit.io/) |
| Data wrangling | [pandas](https://pandas.pydata.org/) |
| Visualization | [Plotly Express](https://plotly.com/python/plotly-express/) + [Plotly Graph Objects](https://plotly.com/python/) |
| Styling | Custom CSS (dark "command-center" theme) |
| Language | Python 3.10+ |

---

## Installation

### 1. Clone or download the repository

```bash
git clone https://github.com/Faruq871/Data-Analysis-with-Streamlit
cd https://github.com/Faruq871/Data-Analysis-with-Streamlit
```

### 2. Place the dataset

Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the same folder as `app.py`.

### 3. Install dependencies

```bash
pip install pandas numpy plotly streamlit
```

### 4. Run the app

```bash
streamlit run app.py
```

The dashboard opens automatically at `http://localhost:8501`.

---

## Project Structure

```
.
├── app.py                                  # Main Streamlit application
├── WA_Fn-UseC_-Telco-Customer-Churn.csv    # Source dataset
├── .streamlit/
│   └── config.toml                         # Theme & server config
└── README.md
```

---

## Dataset

- **Source:** IBM Telco Customer Churn (publicly available on Kaggle)
- **Rows:** 7,043 customer accounts
- **Columns:** 21 fields including demographics, services, contract, charges, and churn status
- **Churn rate:** ~26.5%

### Data-cleaning assumptions

1. **Blank `TotalCharges`** — 11 rows have `tenure = 0` and empty `TotalCharges`. These are filled with `0.0` (assumption: brand-new accounts with no accumulated bill yet).
2. **`"No internet service"`** — treated as a structural category, not missing data.
3. **Snapshot nature** — one row per account at one point in time; no time-series dimension.

---

## Key Findings (from the dashboard)

- **Contract type is the strongest churn predictor** — month-to-month customers churn at ~43%, vs. ~5% for two-year contracts.
- **Fiber optic customers churn ~2.5× more than DSL** — likely driven by higher price and the fact that fiber is disproportionately sold on month-to-month contracts (confounder).
- **Electronic check** is the highest-churn payment method (~45%), roughly 3× auto-debit methods.
- **Senior citizens** churn at nearly double the rate of non-seniors.
- **Early churn dominates** — the highest risk is in the first 3 months of tenure.
- **Churned customers have higher average monthly bills** ($74 vs. $61) — the most expensive customers are the ones leaving.

> **Important:** All relationships shown are **associations, not causal effects**. This dataset cannot separate confounders like price, service quality, and region.

---

## Usage Notes

### Running in a Jupyter notebook

Streamlit cannot render inside a notebook cell. To launch it from a notebook, run:

```python
import subprocess, sys
subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true"])
```

Then open `http://localhost:8501` in your browser.

### Sharing the dashboard

- **Local network:** share `http://<your-local-ip>:8501` with anyone on the same WiFi.
- **Public link (temporary):** use `ngrok` or `cloudflared` to tunnel the port.
- **Permanent deployment:** push to GitHub and deploy free on [Streamlit Community Cloud](https://share.streamlit.io).

---

## Limitations

1. **No time dimension** — cannot analyze monthly trends, cohort retention, or survival curves.
2. **Class imbalance** — churn is ~26.5%; accuracy is a misleading metric if you build a predictive model on this data.
3. **Confounding** — observed associations may be driven by unmeasured variables.
4. **Single-market snapshot** — results may not generalize to other regions or time periods.

---

## License

This project is provided for educational and analytical purposes. The underlying dataset is publicly available and subject to its own license.

---

## Credits

- Dataset: IBM Telco Customer Churn (via Kaggle)
- Built with Streamlit, Plotly, and pandas
