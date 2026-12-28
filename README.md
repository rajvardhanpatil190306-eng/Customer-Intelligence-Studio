# 💎 CustomerIQ — Customer Intelligence Studio

**AI-Powered Customer Analytics, Segmentation & Churn Prediction Platform**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![SQLite](https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white)](https://sqlite.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

CustomerIQ is a full-stack B2B SaaS **Data Analytics & Machine Learning** web application that enables businesses to upload customer datasets, analyze behavior, identify behavioral segments, predict customer churn with explainable risk drivers, run live SQL queries, and launch AI-assisted retention playbooks — protected behind **bcrypt email + password authentication**.

---

## ✨ Key Features

| Module | Capability |
| :--- | :--- |
| **🔐 Authentication Gate** | Email & password Sign In / Create Account with **bcrypt** password hashing stored in SQLite (`users` table) + instant Demo Workspace button. |
| **🛡️ Churn Detector (Sentinel Agent)** | Hybrid **Logistic Regression + Random Forest** ensemble scoring churn probability, confidence scores, ARR at risk, risk distribution pie chart, segment ARR bar chart, May–Dec actual vs forecast trend line, and **Explain Drivers** panel (ROC-AUC, Precision, Recall, F1, coefficients, RF importances). |
| **👥 Customer 360** | Account-level health diagnostics, usage trend, NPS, support tickets, renewal window, recommended retention playbook, and one-click downloadable personalized email draft. |
| **🎯 K-Means Segmentation** | Unsupervised behavioral clustering (`K=2..6`) with Silhouette Score, 2D **PCA** interactive cluster scatter plot, and business persona summary table. |
| **📈 NRR & CLV Forecast** | Projected Net Revenue Retention (`NRR %`) with 100% benchmark line, 3-year CLV estimates, expansion upside, and churn exposure by segment. |
| **🔥 Cohort Analysis** | Interactive cohort retention heatmap (`M0–M5`) anchored to cohort risk and churn probability. |
| **💚 NPS & Health** | Promoter / Passive / Detractor segmentation alongside Health Score vs Churn Probability scatter analysis. |
| **🗄️ SQL Studio** | Live read-only **SQLite** query editor (`SELECT` / `WITH` CTEs) with curated templates, schema explorer, safety guardrails, and CSV export. |
| **🤖 Playbook Recommender & Campaign Builder** | Driver-weighted retention playbooks matched to each account's top ML risk driver, plus SQLite-persisted retention campaign pipeline. |
| **📂 Upload Dataset** | Upload custom `.csv` or `.xlsx` datasets with **smart column auto-mapping**, automatic imputation, SQLite ingestion, and instant ML model retraining. |
| **📄 Executive Report** | One-click downloadable Markdown stakeholder report summarizing KPIs, model evaluation, key insights, and segment profiles. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U["User (Email/Password)"] --> A["Streamlit Auth Gate (bcrypt)"]
    A --> UI["CustomerIQ SaaS Dashboard"]
    CSV["Uploaded CSV / Excel or Sample Data"] --> NORM["Schema Mapper & Imputer"]
    NORM --> DB["SQLite Warehouse\n(customers, predictions, campaigns, users)"]
    DB --> ML["Scikit-learn ML Engine\n(LR + RF Hybrid & K-Means + PCA)"]
    ML --> DB
    ML --> AN["Analytics & Insights\n(KPIs, Cohorts, NRR/CLV)"]
    ML --> REC["AI Playbook & Email Drafter"]
    DB --> SQL["Read-Only SQL Studio"]
    AN --> UI
    REC --> UI
    SQL --> UI
```

---

## 🚀 Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/rajvardhanpatil190306-eng/Customer-Intelligence-Studio.git
cd customer-intelligence-studio

# 2. Create & activate virtual environment (optional but recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

### Demo Login Credentials
- **Email:** `demo@cisstudio.ai`
- **Password:** `Demo@2026`

*(You can also click **Quick Login with Demo Account** or register your own email/password in the **Create Account** tab.)*

---

## 🧪 Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## 📁 Project Structure

```text
customer-intelligence-studio/
├── app.py                      # Main Streamlit application & SaaS router
├── requirements.txt            # Python package dependencies
├── .gitignore                  # Git exclusions
├── .streamlit/
│   └── config.toml             # Crisp light-mode Streamlit theme
├── data/
│   └── sample_customers.csv    # Preloaded 285-account B2B SaaS portfolio
├── src/
│   ├── auth.py                 # bcrypt signup/login & validation
│   ├── database.py             # SQLite warehouse, campaigns & safe SQL Studio
│   ├── data_generator.py       # Deterministic synthetic SaaS customer generator
│   ├── ml_engine.py            # Hybrid LR+RF churn model, explainability & K-Means/PCA
│   ├── analytics.py            # KPIs, cohort matrix, NRR/CLV forecast & CSV mapper
│   ├── recommender.py          # Playbook recommender, email drafter & executive report
│   ├── charts.py               # Interactive Altair SaaS visualizations
│   └── ui_styles.py            # Custom B2B SaaS CSS & brand SVGs
└── tests/
    └── test_core.py            # Automated unit tests
```

---

## ☁️ Deploy Free on Streamlit Community Cloud

1. Push this repository to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repo, branch `main`, and main file `app.py`.
4. Click **Deploy** — your live portfolio URL is ready in ~60 seconds!

---

## 💼 Portfolio Kit (Copy & Customize)

### Resume Bullet Points
- **Customer Intelligence Studio** | *Python, Pandas, NumPy, Scikit-learn, SQL (SQLite), Altair, Streamlit*
  - Built an end-to-end B2B customer analytics and churn prediction web platform secured with **bcrypt email/password authentication** and backed by a **SQLite** warehouse storing customers, scored predictions, and retention campaigns.
  - Engineered a **hybrid Logistic Regression + Random Forest** churn model with standardized risk-driver explainability, per-account confidence scores, and a **K-Means + PCA** segmentation module to uncover actionable customer personas.
  - Designed an interactive multi-page SaaS dashboard featuring custom CSV upload & smart schema mapping, cohort retention heatmaps, NRR/CLV forecasting, a read-only **SQL Studio**, and automated retention playbook & executive report generation.

### LinkedIn Post Template
> 🚀 Just built **CustomerIQ — Customer Intelligence Studio**, an AI-powered analytics & churn prediction web platform!
>
> I wanted a project that brings together **Data Analytics, Machine Learning, SQL, and real product UI** in one usable app:
> ✅ Email + password authentication (bcrypt + SQLite)
> ✅ Upload any customer CSV with smart column mapping & instant model retraining
> ✅ Hybrid Logistic Regression + Random Forest churn predictor with explainable risk drivers (ROC-AUC, precision, recall, F1)
> ✅ K-Means behavioral segmentation with interactive 2D PCA explorer
> ✅ Cohort retention heatmaps, NRR & CLV forecasting
> ✅ Live read-only SQL Studio & AI-assisted retention playbooks
>
> **Tech Stack:** Python • Pandas • NumPy • Scikit-learn • SQLite • Altair • Streamlit
>
> 🔗 GitHub: https://github.com/rajvardhanpatil190306-eng/Customer-Intelligence-Studio
> 🌐 Live Demo: `<your-streamlit-link>`
>
> Feedback and suggestions are always welcome! #DataScience #MachineLearning #DataAnalytics #Python #Streamlit #SQL #PortfolioProject
