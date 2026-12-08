# NovaPay Brasil — Revenue Leakage, Credit Risk & Marketing ROI Analytics

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/SQL-DuckDB%20%2F%20SQLite-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Dashboard-Plotly%20HTML-3F4F75?logo=plotly&logoColor=white)](novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html)

> 🌐 **Language:** **English** | [Português (BR)](novapay-analytics-portfolio/README.pt-BR.md)
>
> 🔗 **Live Interactive Dashboard Demo:**
> - **GitHub Pages:** [Live Executive Dashboard](https://jcmamoa.github.io/ForTrun/novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html) *(after enabling GitHub Pages on `main` / `(root)`)*
> - **Instant HTML Preview:** [Open Interactive Dashboard Preview](https://htmlpreview.github.io/?https://github.com/JCmamoa/ForTrun/blob/main/novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html)
> - **Local File:** [`novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html`](novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html)

---

## Executive Summary (TL;DR)

End-to-end analytics engineering, credit risk modeling, and marketing attribution case study simulating **18 months** (`2025-07` to `2026-12`) of **NovaPay Brasil**, a digital banking and retail credit fintech operating across **18,003 customers**, **165,898 transactions** (`R$ 9.64M` net transactional revenue), **11,538 credit contracts** (`R$ 39.18M` originated principal), and **R$ 3.60M** in media spend.

By unifying **analytical SQL (CTEs & Window Functions in DuckDB)**, **Python statistical modeling (`scikit-learn` Logistic Regression & concave elasticity optimization)**, and an **interactive 4-tab Plotly executive dashboard**, this project connects acquisition, retention, and credit losses onto a single unit of value: **risk-adjusted net margin per customer**.

### 3 High-Impact Business Decisions & Estimated Financial Gains

| Strategic Pillar | Root Cause Identified | Recommended Action | Quantified Business Impact |
|---|---|---|---|
| **1. Cohort Retention & Activation** | `2026-02`/`2026-03` cohorts (`2,375` users) dropped M1 retention from **78.6% → 61.9%** due to unactivated Affiliate signups (`54.6%` onboarding completion), leaking **R$ 185.4k** in 6-month margin. | Replace unconditional signup cashback with **Guided Onboarding + Conditional R$ 15 Cashback** after the 2nd transaction within 14 days (cost: R$ 18/activated user). | **+R$ 56.5k to +R$ 88.9k** net profit per semester (**673.7% ROI**; ~R$ 113k–R$ 178k/year). |
| **2. Risk-Adjusted Credit Policy** | Naive linear cutoff (`Score >= 650`) lowers 90+ day default from `10.45%` to `3.78%`, but rejects **36.3% of performing borrowers**, **destroying R$ 406.2k** in portfolio profit. | Deploy a **PD Logistic Regression policy** (**ROC-AUC = 0.844 \| KS = 0.539**) approving contracts by Expected Value (`EV > R$ 15`). | Cuts 90+ day default in half (**10.45% → 5.19%**), preserves **86.8%** of good payers, and lifts net profit to **R$ 4.15M (+R$ 220.3k vs. baseline)**. |
| **3. Budget-Neutral Media Mix** | Affiliates (`LTV/CAC = 0.42x`, **-58.3% ROI**) and Meta Ads (`1.08x`) appear cheap at CPL but destroy value after churn and credit LGD losses. | Cut **45%** from Affiliates and **20%** from Meta Ads, reallocating **R$ 582.0k** into **Google Ads**, **Retail Partners**, and **Referrals (MGM)**. | Lifts attributed net profit from **R$ 7.29M → R$ 9.38M (+R$ 2.09M)** and blended ROI from **202.3% → 260.4%** with **R$ 0** extra spend. |

![NovaPay Brasil Executive Summary Overview](novapay-analytics-portfolio/docs/images/04_executive_summary_overview.png)

---

## 1. Business Context & Problem Statement

**NovaPay Brasil** operates a multi-product financial ecosystem combining digital checking accounts, credit cards, retail Buy Now, Pay Later (*BNPL*), and personal loans. Following an aggressive Q1 2026 growth push driven by influencer campaigns and immediate registration cashback, leadership observed three disconnected symptoms across departmental reports:

- **Growth:** Top-of-funnel volume hit record highs with low Cost Per Lead (CPL), yet the active user base stagnated sharply after Month 2.
- **Credit & Collections:** Portfolio delinquency (`>= 90 days`) climbed to **10.45%** (cumulative LGD loss of **R$ 1.44M**), triggering executive pressure to impose a blanket credit score cutoff (`Score >= 650`).
- **Finance:** Consolidated net margin failed to scale alongside rising acquisition budgets.

Rather than optimizing each department in isolation, this project bridges **Marketing**, **Product Retention**, and **Credit Underwriting** into a unified risk-adjusted unit-economics framework.

---

## 2. Core Questions Answered

1. **Revenue Leakage & Retention:** Which monthly customer cohorts churn earliest, how much contribution margin leaked from the critical cohorts, and what is the causal ROI of fixing early activation?
2. **Credit Risk & Underwriting:** Where are 90+ day credit losses concentrated across credit score bands, income brackets, products, and acquisition channels—and how can delinquency be halved without amputating profitable mid-score segments?
3. **Marketing Attribution & Capital Allocation:** Which channels generate customers who pay back their CAC *after* accounting for churn and credit default losses, and how should a fixed budget be reallocated under diminishing marginal returns?

---

## 3. Architecture, Data Pipeline & Methodology

### Repository Structure

```text
ForTrun/
├── README.md                                # Complete project documentation (English)
└── novapay-analytics-portfolio/
    ├── run_all.py                           # End-to-end pipeline orchestrator (full reproducibility)
    ├── requirements.txt                     # Python dependencies
    ├── README.pt-BR.md                      # Original documentation (Portuguese)
    ├── sql/
    │   ├── 01_cohort_retention_ltv.sql      # Cohort retention matrix, hazard churn, ARPU & risk-adjusted LTV
    │   ├── 02_credit_risk_portfolio.sql     # 90d default matrix, product x channel PnL & SQL policy simulation
    │   └── 03_marketing_roi_attribution.sql # Full funnel, CAC, M0–M12 payback & net channel ROI
    ├── src/
    │   ├── 01_generate_data.py              # Causal business simulation + CSV, DuckDB & SQLite export
    │   ├── 02_run_sql_and_models.py         # DuckDB query runner + PD Logistic Regression + Media Optimizer
    │   └── 03_build_visuals.py              # High-res Matplotlib/Seaborn charts + Plotly HTML Dashboard
    ├── dashboard/
    │   └── novapay_executive_dashboard.html # Self-contained 4-tab interactive executive dashboard
    ├── docs/images/                         # Publication-ready PNG visuals embedded in README
    └── data/
        ├── novapay.duckdb                   # Analytical DuckDB database (generated by pipeline)
        ├── novapay.db                       # SQLite mirror database (generated by pipeline)
        ├── raw/                             # Raw simulated CSV tables (generated by pipeline)
        └── processed/                       # Aggregated SQL outputs, simulations & executive_kpis.json
```

### Relational Data Model

The analytical database (`novapay-analytics-portfolio/data/novapay.duckdb` & `data/novapay.db`) connects 5 relational tables covering `2025-07` through `2026-12`:

| Table | Rows | Key Columns & Purpose |
|---|---:|---|
| `marketing_campaigns` | 108 | Monthly channel-level spend, impressions, clicks, leads, and conversions (18 months × 6 channels). |
| `customers` | 18,003 | Customer demographics (`income_bracket`, `region`, `age_band`), `acquisition_channel`, `cohort_month`, `credit_score`, and `onboarding_completed`. |
| `subscriptions_monthly_status` | 104,534 | Monthly longitudinal panel (`months_since_signup`, `is_active`, `churned_in_month`, `monthly_revenue_brl`). |
| `transactions` | 165,898 | Transactional activity (`tx_month`, `gmv_brl`, `net_revenue_brl`, `contribution_margin_brl`). |
| `credit_contracts` | 11,538 | Originated credit across `Cartão de Crédito`, `BNPL / Parcelado`, and `Crédito Pessoal` with `principal_brl`, `expected_margin_brl`, `is_default_90d`, `loss_given_default_brl`, and `net_credit_profit_brl`. |

### Analytical & Modeling Techniques

- **Analytical SQL (`DuckDB` CTEs & Window Functions):**
  - Monthly cohort retention (`M0`–`M12`) and monthly hazard churn rate via `LAG() OVER (PARTITION BY cohort_month ORDER BY months_since_signup)`.
  - Cumulative ARPU and transactional payback curves via `SUM() OVER (... ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`.
  - Cohort ranking via `DENSE_RANK()` and multi-CTE joins separating subscription, transaction, and credit aggregations to avoid Cartesian fan-out.
- **Credit Risk Modeling (`scikit-learn` / `scipy`):**
  - Stratified `75% / 25%` train-test split (`random_state=42`) on `11,538` credit contracts.
  - `Pipeline` combining `ColumnTransformer` (`StandardScaler` on `credit_score`, `credit_limit_brl`, `interest_rate_monthly`, `onboarding_completed`; `OneHotEncoder(drop="first")` on `income_bracket`, `acquisition_channel`, `product_type`) and `LogisticRegression(max_iter=1000, C=1.0)`.
  - Expected Value underwriting simulation per contract:
    $$\text{EV} = \text{Expected Margin} \times (1 - \widehat{PD}) + (0.25 \times \text{Expected Margin} - \widehat{LGD}) \times \widehat{PD}$$
- **Media Mix Optimization (Concave Elasticity):**
  - Budget-neutral reallocation shifting spend from negative/marginal channels into high-LTV/CAC channels under diminishing marginal returns:
    $$\text{New Customers} = \text{Current Customers} \times \left(\frac{\text{New Spend}}{\text{Current Spend}}\right)^{\varepsilon}$$
    with $\varepsilon = 0.72$ for Referral saturation, $\varepsilon = 0.82$ for Google Ads / Retail Partners expansion, and $\varepsilon = 0.94$ for spend reductions (plus a `+12%` quality uplift on Affiliates from pruning bottom-tier sub-publishers).

---

## 4. Deep-Dive Findings & Actionable Recommendations

### Pillar 1 — Revenue Leakage: Cohort Retention, Churn & LTV

![Cohort Retention and Revenue Leakage](novapay-analytics-portfolio/docs/images/01_cohort_retention_and_leakage.png)

**Diagnosis:**
- The **`2026-02` and `2026-03`** cohorts (`2,375` customers) experienced a severe retention collapse: **61.9% M1 retention** (vs. **78.6%** across baseline cohorts) and **43.5% M3 retention** (vs. **61.9%**).
- Observed 6-month transactional margin dropped from **R$ 287.16** (baseline) to **R$ 209.11** (critical cohorts)—a unit gap of **R$ 78.05/customer**, representing **R$ 185,368.75** in leaked margin from those two cohorts alone.
- Root-cause analysis isolates **activation failure (`onboarding_completed`)** concentrated in **Affiliates & Influencers** (**54.6%** onboarding completion, **77.0%** global churn, **2.96 months** average lifespan) and **Meta Ads** (**72.5%** onboarding, **59.4%** churn).

| Acquisition Channel | Customers | Onboarding Rate | Global Churn | Avg. Lifespan (mo) | Avg. Ticket (R$) | Transactional LTV (R$) | Risk-Adjusted LTV (R$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Google Ads** | 3,473 | 87.9% | 38.3% | 6.13 | R$ 1,458.41 | R$ 608.80 | **R$ 982.26** |
| **Referrals (`Indicação MGM`)** | 1,789 | 92.4% | 22.6% | 7.34 | R$ 1,238.41 | R$ 552.95 | **R$ 883.63** |
| **Organic / SEO** | 2,573 | 86.8% | 31.6% | 6.77 | R$ 1,134.49 | R$ 468.97 | **R$ 762.30** |
| **Retail Partners (`Parceiros Varejo`)** | 3,635 | 85.3% | 45.9% | 5.60 | R$ 1,132.88 | R$ 432.45 | **R$ 674.68** |
| **Meta Ads** | 3,232 | 72.5% | 59.4% | 4.31 | R$ 771.39 | R$ 217.08 | **R$ 351.81** |
| **Affiliates & Influencers** | 3,301 | 54.6% | 77.0% | 2.96 | R$ 566.44 | R$ 112.87 | **R$ 104.53** |

**Key SQL Pattern ([`sql/01_cohort_retention_ltv.sql`](novapay-analytics-portfolio/sql/01_cohort_retention_ltv.sql)):**
```sql
ROUND(
    100.0 * a.churned_customers /
    NULLIF(LAG(a.active_customers) OVER (
        PARTITION BY a.cohort_month ORDER BY a.months_since_signup
    ), 0),
    2
) AS monthly_hazard_churn_pct,
ROUND(
    SUM(a.monthly_revenue_brl) OVER (
        PARTITION BY a.cohort_month
        ORDER BY a.months_since_signup
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) / NULLIF(cs.cohort_size, 0),
    2
) AS cumulative_arpu_brl
```

**Recommendation & Financial Impact:**
Replace upfront registration cashback with **Guided Onboarding + Conditional R$ 15 Cashback upon completing 2 transactions (Pix + Card) within 14 days** (estimated incentive + CRM cost of **R$ 18.00/activated customer**). Controlling for acquisition channel mix, activation yields a causal 6-month LTV uplift of **R$ 139.27/customer**:
- **Conservative Scenario (35% activation of non-activated users = 466 users/semester):** **+R$ 56,511.38** net profit/semester (**673.7% ROI**).
- **Optimistic Scenario (55% activation = 733 users/semester):** **+R$ 88,890.22** net profit/semester (**673.7% ROI**).

---

### Pillar 2 — Credit Risk, Delinquency (`>= 90d`) & Underwriting Simulation

![Credit Risk Analysis and Policy Simulator](novapay-analytics-portfolio/docs/images/02_credit_risk_and_policy_sim.png)

**Diagnosis:**
- Destructive credit risk is heavily concentrated in **`Score < 500`** (reaching **44.79%** 90+ day default in the lowest income tier `<= R$ 2,500`, `-R$ 75.5k` net loss) and in **`Affiliates & Influencers` + `BNPL` / `Personal Credit`** (**33.89%** to **41.33%** default, with BNPL generating **-R$ 73,898.19** net loss).
- Conversely, **Mid-High Score (`500–649`)** borrowers earning above `R$ 2,500` generate **+R$ 521,248.19** in combined net credit profit (`R$ 163.5k` in `R$ 2.5k–5k`, `R$ 246.0k` in `R$ 5k–10k`, and `R$ 111.7k` above `R$ 10k`), as risk-adjusted interest spreads more than offset moderate delinquency.
- Consequently, a **linear cutoff (`Score >= 650`) is value-destructive**: it shrinks approval to **59.3%** (`6,844` contracts), cuts **36.3%** of performing borrowers, and reduces total portfolio profit by **-R$ 406,193.78** (**-10.3%**).

| Credit Policy Scenario | Approved Contracts | Approval Rate | Good Payers Preserved | 90+ Day Default | LGD Loss (R$) | Portfolio Net Profit (R$) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Current Policy (Baseline)** | 11,538 | 100.0% | 100.0% | 10.45% | R$ 1,441,411 | R$ 3,931,811 |
| **2. Linear Cutoff (`Score >= 650`)** | 6,844 | 59.3% | 63.7% | 3.78% | R$ 541,096 | R$ 3,525,618 *(-10.3%)* |
| **3. Rule-Based Segmented Policy** | 9,612 | 83.3% | **87.6%** | 5.85% | R$ 890,906 | R$ 4,048,198 *(+3.0%)* |
| **4. PD Model Policy (`EV > R$ 15`)** | 9,461 | 82.0% | **86.8%** | **5.19%** | R$ 917,933 | **R$ 4,152,098 *(+5.6%)*** |

**PD Model Performance (`LogisticRegression`, 25% stratified holdout test set):**
- **ROC-AUC:** `0.8438` | **Gini:** `0.6876` | **KS Statistic:** `0.5392` | **Brier Score:** `0.0735`
- Well-calibrated across predicted risk deciles (`D1`: `0.68%` predicted vs. `0.35%` actual default, `+R$ 741.46` avg. profit; `D10`: `43.98%` predicted vs. `44.02%` actual default, `-R$ 164.42` avg. profit).

**Recommendation:**
Deploy the **PD Expected-Value Policy (`EV > R$ 15`)** in production (or the **Rule-Based Segmented Policy** immediately in the rules engine: hard-block `Score < 500`, restrict `BNPL` and `Personal Credit` for `Score < 620` from Affiliates/Meta and `Score < 580` in the lowest income tier, while preserving calibrated-limit `Credit Cards` for `500–649` mid/high-income borrowers). This captures **+R$ 220,287** net profit over baseline (**+R$ 626,481** over the linear cutoff).

---

### Pillar 3 — Marketing ROI, Payback & Channel Reallocation

![Marketing ROI and Budget Reallocation](novapay-analytics-portfolio/docs/images/03_marketing_roi_and_reallocation.png)

**Diagnosis:**
- Evaluating acquisition against **risk-adjusted LTV** overturns the "cheap lead" illusion: **Affiliates & Influencers** boasts a R$ 54.36 CPL and R$ 250.60 CAC, yet delivers only **R$ 104.53** in risk-adjusted LTV (**LTV/CAC = 0.42x**, **-58.3% ROI**, **-R$ 482,179** net loss) and never reaches transactional payback by M12.
- **Referrals (MGM)** (`11.80x` LTV/CAC, **1-month** payback), **Organic / SEO** (`11.42x`, **1-month** payback), **Google Ads** (`4.33x`, **2-month** payback), and **Retail Partners** (`3.87x`, **2-month** payback) drive virtually all sustainable profitability.

| Channel | Current Spend (R$) | Budget Shift | Proposed Spend (R$) | CAC (Current → Proposed) | Current LTV/CAC | Payback (mo) | Net Profit (Current → Proposed) |
|---|---:|---:|---:|---|---:|---:|---|
| **Google Ads** | R$ 787,160 | **+33.3%** | R$ 1,049,064 | R$ 226.65 → R$ 238.69 | 4.33x | 2 | R$ 2.62M → **R$ 3.27M** |
| **Retail Partners** | R$ 633,470 | **+32.2%** | R$ 837,174 | R$ 174.27 → R$ 183.23 | 3.87x | 2 | R$ 1.82M → **R$ 2.25M** |
| **Referrals (MGM)** | R$ 133,999 | **+86.9%** | R$ 250,401 | R$ 74.90 → R$ 89.24 | 11.80x | 1 | R$ 1.45M → **R$ 2.23M** |
| **Organic / SEO** | R$ 171,683 | 0.0% | R$ 171,683 | R$ 66.72 → R$ 66.72 | 11.42x | 1 | R$ 1.79M → R$ 1.79M |
| **Meta Ads** | R$ 1,048,782 | **-20.0%** | R$ 839,026 | R$ 324.50 → R$ 320.24 | 1.08x | >12 | R$ 88.3k → R$ 82.7k |
| **Affiliates & Influencers** | R$ 827,232 | **-45.0%** | R$ 454,978 | R$ 250.60 → R$ 241.75 | 0.42x | >12 | -R$ 482.2k → -R$ 234.6k |
| **Total (Budget-Neutral)** | **R$ 3,602,326** | **R$ 582.0k shifted** | **R$ 3,602,326** | **R$ 200.10 → R$ 191.16** | — | — | **R$ 7.29M → R$ 9.38M (+R$ 2.09M)** |

**Recommendation:**
Reallocate **R$ 582,010.89** (`-45%` Affiliates retaining only quality-verified sub-partners; `-20%` Meta Ads) toward high-intent Search (`45%`), Retail Checkout Co-branded (`35%`), and Member-Get-Member Referrals (`20%`). Even after accounting for marginal channel saturation, **blended ROI increases from 202.3% to 260.4%**, total customers increase from `18,003` to `18,845`, and attributed net profit rises by **+R$ 2,094,417.81**.

---

## 5. Interactive Executive Dashboard & Demo

The project includes a zero-backend, self-contained Plotly dashboard at [`novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html`](novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html) organized into 4 interactive views:
1. **Executive Overview** (*Visão Executiva*) — Consolidated KPIs and cross-pillar financial impact bridge.
2. **Retention & LTV** (*Retenção & LTV*) — Cohort retention curves, leakage quantification, and activation ROI.
3. **Credit & Delinquency** (*Crédito & Inadimplência*) — PD calibration deciles, default vs. net profit trade-offs across policies.
4. **Marketing ROI** (*ROI de Marketing*) — Channel unit economics, payback curves, and budget-neutral reallocation impact.

### Hosting the Live Demo on GitHub Pages
1. Push this repository to [`https://github.com/JCmamoa/ForTrun`](https://github.com/JCmamoa/ForTrun) (`main` branch).
2. Go to **Settings → Pages → Build and deployment → Source: Deploy from a branch (`main` / `(root)`)**.
3. Your live demo will be available at:
   - **GitHub Pages:** `https://jcmamoa.github.io/ForTrun/novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html`
   - **Instant Preview (no Pages setup required):** `https://htmlpreview.github.io/?https://github.com/JCmamoa/ForTrun/blob/main/novapay-analytics-portfolio/dashboard/novapay_executive_dashboard.html`

---

## 6. Reproducibility & Local Setup

Every dataset, SQL result, model metric, PNG figure, and HTML dashboard is deterministically reproducible (`SEED = 42`) from a single command:

```bash
# 1. Clone the repository
git clone https://github.com/JCmamoa/ForTrun.git
cd ForTrun/novapay-analytics-portfolio

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the complete end-to-end pipeline
python run_all.py
```

*Alternative with [`uv`](https://docs.astral.sh/uv/):*
```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python run_all.py
```

### Tech Stack
- **Data Storage & Query Engine:** DuckDB, SQLite, ANSI SQL (CTEs, Window Functions)
- **Data Processing & Modeling:** Python 3.12, pandas, NumPy, SciPy (`ks_2samp`), scikit-learn (`LogisticRegression`, `ColumnTransformer`, `Pipeline`)
- **Visualization & Reporting:** Matplotlib, Seaborn, Plotly (standalone HTML)
