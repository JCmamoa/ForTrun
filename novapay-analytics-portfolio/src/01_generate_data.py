"""
Simulação realista da operação da NovaPay Brasil (Fintech & Varejo Digital)
para análise integrada de:
  1. Vazamento de Receita, Retenção por Coorte, Churn e LTV
  2. Análise de Crédito, Inadimplência (>=90d) e Política de Risco
  3. ROI de Marketing, CAC, Payback e Atribuição de Canais

Gera CSVs em data/raw/ e popula DuckDB (data/novapay.duckdb) + SQLite (data/novapay.db).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = pd.period_range("2025-07", "2026-12", freq="M")
MONTH_STRS = [str(m) for m in MONTHS]
N_MONTHS = len(MONTHS)

CHANNELS = [
    "Indicação (MGM)",
    "Orgânico / SEO",
    "Google Ads",
    "Parceiros Varejo",
    "Meta Ads",
    "Afiliados & Influencers",
]

INCOME_BRACKETS = [
    "Até R$ 2.500",
    "R$ 2.501–5.000",
    "R$ 5.001–10.000",
    "Acima de R$ 10.000",
]

REGIONS = ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"]
REGION_PROBS = [0.49, 0.17, 0.20, 0.09, 0.05]

AGE_BANDS = ["18–24", "25–34", "35–44", "45–54", "55+"]
AGE_PROBS = [0.21, 0.36, 0.24, 0.13, 0.06]

CREDIT_PRODUCTS = ["Cartão de Crédito", "BNPL / Parcelado", "Crédito Pessoal"]


def assign_score_band(score: int) -> str:
    if score < 500:
        return "Alto Risco (300–499)"
    if score < 650:
        return "Médio-Alto (500–649)"
    if score < 750:
        return "Médio-Baixo (650–749)"
    return "Baixo Risco (750–950)"


def generate_marketing_campaigns() -> pd.DataFrame:
    """Gera funil mensal de marketing por canal e campanha (18 meses x 6 canais)."""
    rows = []
    # Base monthly budgets (BRL) and funnel economics per channel
    channel_cfg = {
        "Indicação (MGM)": {
            "camp_prefix": "MGM_INDIQUE_GANHE",
            "camp_name": "Indique e Ganhe R$ 50",
            "base_spend": 6_800,
            "cpm": 0.0,
            "ctr": 0.14,
            "lead_rate": 0.58,
            "conv_rate": 0.52,
            "base_impr": 1_800,
            "target_monthly_conv": 100,
        },
        "Orgânico / SEO": {
            "camp_prefix": "SEO_CONTEUDO",
            "camp_name": "Conteúdo Financeiro & ASO",
            "base_spend": 8_800,
            "cpm": 0.0,
            "ctr": 0.055,
            "lead_rate": 0.36,
            "conv_rate": 0.34,
            "base_impr": 65_000,
            "target_monthly_conv": 145,
        },
        "Google Ads": {
            "camp_prefix": "GADS_SEARCH",
            "camp_name": "Search Alta Intenção - Crédito & Cartão",
            "base_spend": 39_500,
            "cpm": 28.0,
            "ctr": 0.048,
            "lead_rate": 0.32,
            "conv_rate": 0.29,
            "base_impr": 0,
            "target_monthly_conv": 188,
        },
        "Parceiros Varejo": {
            "camp_prefix": "PARTNER_CHECKOUT",
            "camp_name": "Co-branded Checkout Varejo",
            "base_spend": 31_500,
            "cpm": 18.0,
            "ctr": 0.036,
            "lead_rate": 0.38,
            "conv_rate": 0.33,
            "base_impr": 0,
            "target_monthly_conv": 200,
        },
        "Meta Ads": {
            "camp_prefix": "META_PERF",
            "camp_name": "Meta Conversão & Lookalike",
            "base_spend": 50_000,
            "cpm": 21.0,
            "ctr": 0.022,
            "lead_rate": 0.25,
            "conv_rate": 0.22,
            "base_impr": 0,
            "target_monthly_conv": 170,
        },
        "Afiliados & Influencers": {
            "camp_prefix": "AFIL_CASHBACK",
            "camp_name": "Influencers & Cashback Imediato",
            "base_spend": 38_000,
            "cpm": 13.5,
            "ctr": 0.034,
            "lead_rate": 0.30,
            "conv_rate": 0.24,
            "base_impr": 0,
            "target_monthly_conv": 165,
        },
    }

    for m_idx, month_str in enumerate(MONTH_STRS):
        seasonal_mult = 1.0 + 0.012 * m_idx
        promo_push = month_str in ("2026-02", "2026-03")
        black_friday = month_str == "2026-11"

        for ch in CHANNELS:
            cfg = channel_cfg[ch]
            spend = cfg["base_spend"] * seasonal_mult * rng.uniform(0.93, 1.07)
            target_conv = cfg["target_monthly_conv"] * seasonal_mult * rng.uniform(0.93, 1.07)

            if promo_push and ch in ("Afiliados & Influencers", "Meta Ads"):
                mult = 1.85 if ch == "Afiliados & Influencers" else 1.40
                spend *= mult
                target_conv *= (mult * 1.10 if ch == "Afiliados & Influencers" else mult * 0.95)
            if black_friday and ch in ("Google Ads", "Parceiros Varejo", "Meta Ads"):
                spend *= 1.25
                target_conv *= 1.20

            target_conv = max(35, int(round(target_conv)))
            leads = max(int(target_conv / cfg["conv_rate"]), int(target_conv * 1.6))
            clicks = max(int(leads / cfg["lead_rate"]), int(leads * 1.5))
            if cfg["cpm"] > 0:
                impressions = max(int(clicks / cfg["ctr"]), int((spend / cfg["cpm"]) * 1000))
            else:
                impressions = max(int(clicks / cfg["ctr"]), int(cfg["base_impr"] * seasonal_mult))

            camp_id = f"{cfg['camp_prefix']}_{month_str.replace('-', '')}"
            rows.append(
                {
                    "month": month_str,
                    "acquisition_channel": ch,
                    "campaign_id": camp_id,
                    "campaign_name": cfg["camp_name"],
                    "spend_brl": round(spend, 2),
                    "impressions": impressions,
                    "clicks": clicks,
                    "leads": leads,
                    "target_conversions": target_conv,
                }
            )

    return pd.DataFrame(rows)


def generate_customers(campaigns_df: pd.DataFrame) -> pd.DataFrame:
    """Gera ~18k clientes vinculados às campanhas mensais com perfil socioeconômico e risco realistas."""
    channel_profiles = {
        "Indicação (MGM)": {
            "income_probs": [0.16, 0.36, 0.33, 0.15],
            "score_mean": 715,
            "score_std": 85,
            "onboard_prob": 0.92,
            "first_prod_probs": [0.35, 0.42, 0.16, 0.07],
        },
        "Orgânico / SEO": {
            "income_probs": [0.18, 0.35, 0.32, 0.15],
            "score_mean": 700,
            "score_std": 95,
            "onboard_prob": 0.88,
            "first_prod_probs": [0.38, 0.38, 0.16, 0.08],
        },
        "Google Ads": {
            "income_probs": [0.15, 0.32, 0.35, 0.18],
            "score_mean": 695,
            "score_std": 95,
            "onboard_prob": 0.87,
            "first_prod_probs": [0.22, 0.44, 0.20, 0.14],
        },
        "Parceiros Varejo": {
            "income_probs": [0.22, 0.38, 0.28, 0.12],
            "score_mean": 670,
            "score_std": 95,
            "onboard_prob": 0.85,
            "first_prod_probs": [0.14, 0.34, 0.44, 0.08],
        },
        "Meta Ads": {
            "income_probs": [0.34, 0.37, 0.21, 0.08],
            "score_mean": 625,
            "score_std": 105,
            "onboard_prob": 0.74,
            "first_prod_probs": [0.30, 0.32, 0.28, 0.10],
        },
        "Afiliados & Influencers": {
            "income_probs": [0.47, 0.34, 0.14, 0.05],
            "score_mean": 565,
            "score_std": 110,
            "onboard_prob": 0.58,
            "first_prod_probs": [0.28, 0.24, 0.32, 0.16],
        },
    }

    first_products = ["Conta Digital", "Cartão de Crédito", "BNPL / Parcelado", "Crédito Pessoal"]
    customers = []
    cust_seq = 1

    # Scale target_conversions so total customers ~ 18,000
    total_raw = campaigns_df["target_conversions"].sum()
    scale_factor = 18_000 / total_raw

    for _, row in campaigns_df.iterrows():
        n_cust = max(12, int(round(row["target_conversions"] * scale_factor)))
        ch = row["acquisition_channel"]
        month_str = row["month"]
        prof = channel_profiles[ch]

        # Promo push cohorts (2026-02, 2026-03) had looser onboarding & lower average score on Affiliates/Meta
        is_q1_push = month_str in ("2026-02", "2026-03")
        onboard_p = prof["onboard_prob"]
        score_shift = 0
        if is_q1_push and ch in ("Afiliados & Influencers", "Meta Ads"):
            onboard_p = max(0.38, onboard_p - 0.18)
            score_shift = -35

        # Post-2026-06 improvement after product UX fix in Q3 2026
        if month_str >= "2026-07" and ch in ("Meta Ads", "Google Ads"):
            onboard_p = min(0.95, onboard_p + 0.04)

        period_start = pd.Timestamp(f"{month_str}-01")
        days_in_month = period_start.days_in_month

        incomes = rng.choice(INCOME_BRACKETS, size=n_cust, p=prof["income_probs"])
        regions = rng.choice(REGIONS, size=n_cust, p=REGION_PROBS)
        ages = rng.choice(AGE_BANDS, size=n_cust, p=AGE_PROBS)
        first_prods = rng.choice(first_products, size=n_cust, p=prof["first_prod_probs"])
        onboarded = rng.random(n_cust) < onboard_p
        signup_days = rng.integers(0, days_in_month, size=n_cust)

        # Income correlation with credit score
        income_score_bonus = {
            "Até R$ 2.500": -45,
            "R$ 2.501–5.000": 0,
            "R$ 5.001–10.000": 55,
            "Acima de R$ 10.000": 105,
        }

        for i in range(n_cust):
            inc = incomes[i]
            raw_score = rng.normal(
                prof["score_mean"] + score_shift + income_score_bonus[inc],
                prof["score_std"],
            )
            score = int(np.clip(round(raw_score), 300, 950))
            signup_dt = period_start + pd.Timedelta(days=int(signup_days[i]))

            customers.append(
                {
                    "customer_id": f"CUST_{cust_seq:06d}",
                    "signup_date": signup_dt.strftime("%Y-%m-%d"),
                    "cohort_month": month_str,
                    "acquisition_channel": ch,
                    "campaign_id": row["campaign_id"],
                    "region": regions[i],
                    "age_band": ages[i],
                    "income_bracket": inc,
                    "credit_score": score,
                    "score_band": assign_score_band(score),
                    "onboarding_completed": int(onboarded[i]),
                    "first_product": first_prods[i],
                }
            )
            cust_seq += 1

    cust_df = pd.DataFrame(customers)
    return cust_df


def simulate_lifecycle_and_transactions(
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simula painel mensal de retenção/churn e transações granulares de cada cliente.
    Garante que o vazamento de receita na safra 2026-02/2026-03 e em Afiliados seja claro e causal.
    """
    # Retention hazard parameters by channel (monthly survival probability)
    channel_survival = {
        "Indicação (MGM)": {"m1": 0.87, "m2": 0.90, "steady": 0.945},
        "Orgânico / SEO": {"m1": 0.84, "m2": 0.88, "steady": 0.935},
        "Google Ads": {"m1": 0.81, "m2": 0.86, "steady": 0.925},
        "Parceiros Varejo": {"m1": 0.77, "m2": 0.84, "steady": 0.915},
        "Meta Ads": {"m1": 0.68, "m2": 0.79, "steady": 0.895},
        "Afiliados & Influencers": {"m1": 0.54, "m2": 0.72, "steady": 0.855},
    }

    # Base monthly GMV & net revenue take rate by income and channel
    income_gmv_mult = {
        "Até R$ 2.500": 0.62,
        "R$ 2.501–5.000": 1.00,
        "R$ 5.001–10.000": 1.55,
        "Acima de R$ 10.000": 2.35,
    }
    channel_gmv_mult = {
        "Indicação (MGM)": 1.18,
        "Orgânico / SEO": 1.12,
        "Google Ads": 1.24,
        "Parceiros Varejo": 1.15,
        "Meta Ads": 0.92,
        "Afiliados & Influencers": 0.76,
    }
    prod_economics = {
        "Pix / Conta Digital": {"base_gmv": 420.0, "take_rate": 0.012, "var_cost_pct": 0.25},
        "Cartão de Crédito": {"base_gmv": 980.0, "take_rate": 0.044, "var_cost_pct": 0.28},
        "BNPL / Parcelado": {"base_gmv": 640.0, "take_rate": 0.068, "var_cost_pct": 0.30},
        "Crédito Pessoal": {"base_gmv": 1350.0, "take_rate": 0.092, "var_cost_pct": 0.26},
    }

    month_to_idx = {m: i for i, m in enumerate(MONTH_STRS)}

    status_rows = []
    tx_rows = []
    tx_seq = 1

    for row in cust_df.itertuples(index=False):
        c_idx = month_to_idx[row.cohort_month]
        surv_cfg = channel_survival[row.acquisition_channel]
        onb_bonus = 0.09 if row.onboarding_completed == 1 else -0.14
        is_q1_leak_cohort = row.cohort_month in ("2026-02", "2026-03")
        is_q4_improvement = row.cohort_month >= "2026-08"

        # Determine primary & secondary products for transactions
        primary_prod = (
            "Pix / Conta Digital" if row.first_product == "Conta Digital" else row.first_product
        )

        # Month 0 is always active (acquisition month)
        alive = True
        gmv_scale = income_gmv_mult[row.income_bracket] * channel_gmv_mult[row.acquisition_channel]

        for m_offset in range(0, N_MONTHS - c_idx):
            act_month = MONTH_STRS[c_idx + m_offset]
            churned_now = 0

            if m_offset > 0:
                if m_offset == 1:
                    p_stay = surv_cfg["m1"] + onb_bonus
                    if is_q1_leak_cohort:
                        p_stay -= 0.17 if row.acquisition_channel in ("Afiliados & Influencers", "Meta Ads") else 0.07
                    if is_q4_improvement:
                        p_stay += 0.03
                elif m_offset == 2:
                    p_stay = surv_cfg["m2"] + (0.04 if row.onboarding_completed else -0.08)
                    if is_q1_leak_cohort:
                        p_stay -= 0.09
                else:
                    p_stay = surv_cfg["steady"] + (0.02 if row.onboarding_completed else -0.04)

                # Slight tenure maturation bonus after M5
                if m_offset >= 5:
                    p_stay += 0.025

                p_stay = float(np.clip(p_stay, 0.25, 0.985))
                if rng.random() > p_stay:
                    alive = False
                    churned_now = 1

            monthly_rev = 0.0
            if alive:
                # Active customer performs 1 to 3 transactions in the month
                # Churners/non-onboarded transact less in M0
                if m_offset == 0 and row.onboarding_completed == 0:
                    n_tx = 1
                else:
                    n_tx = int(rng.choice([1, 2, 3], p=[0.42, 0.40, 0.18]))

                # Slight LTV expansion for retained customers (M3+)
                tenure_boost = 1.0 + min(0.28, 0.035 * m_offset)
                act_start = pd.Timestamp(f"{act_month}-01")
                days_m = act_start.days_in_month

                for t_i in range(n_tx):
                    if t_i == 0:
                        prod = primary_prod
                    else:
                        prod = rng.choice(
                            ["Pix / Conta Digital", "Cartão de Crédito", "BNPL / Parcelado", "Crédito Pessoal"],
                            p=[0.42, 0.36, 0.16, 0.06],
                        )
                    pe = prod_economics[prod]
                    gmv = pe["base_gmv"] * gmv_scale * tenure_boost * rng.lognormal(mean=-0.08, sigma=0.35)
                    gmv = round(max(35.0, gmv), 2)
                    net_rev = round(gmv * pe["take_rate"] * rng.uniform(0.92, 1.08), 2)
                    var_cost = round(net_rev * pe["var_cost_pct"], 2)
                    margin = round(net_rev - var_cost, 2)
                    monthly_rev += net_rev

                    tx_day = int(rng.integers(0, days_m))
                    tx_dt = (act_start + pd.Timedelta(days=tx_day)).strftime("%Y-%m-%d")

                    tx_rows.append(
                        {
                            "transaction_id": f"TX_{tx_seq:07d}",
                            "customer_id": row.customer_id,
                            "tx_date": tx_dt,
                            "tx_month": act_month,
                            "product_type": prod,
                            "gmv_brl": gmv,
                            "net_revenue_brl": net_rev,
                            "variable_cost_brl": var_cost,
                            "contribution_margin_brl": margin,
                        }
                    )
                    tx_seq += 1

            status_rows.append(
                {
                    "customer_id": row.customer_id,
                    "cohort_month": row.cohort_month,
                    "activity_month": act_month,
                    "months_since_signup": m_offset,
                    "is_active": 1 if alive else 0,
                    "monthly_revenue_brl": round(monthly_rev, 2),
                    "churned_in_month": churned_now,
                }
            )

            if not alive:
                # Stop emitting rows after recording the churn event month
                break

    return pd.DataFrame(status_rows), pd.DataFrame(tx_rows)


def generate_credit_contracts(cust_df: pd.DataFrame) -> pd.DataFrame:
    """
    Gera carteira de contratos de crédito (~11.5k contratos) com padrões realistas
    de inadimplência (>= 90 dias de atraso) por score, renda, canal e produto.

    Nuance estratégica embutida:
      - Corte linear (score < 650) elimina muitos clientes lucrativos de Cartão de Crédito
        na faixa Médio-Alto (500-649) com renda >= R$ 2.501 e canal Orgânico/Indicação/Google.
      - O risco destrutivo está concentrado em score < 500 OU (score 500-649 + renda <= 2.500 +
        Afiliados/Meta + BNPL/Crédito Pessoal).
    """
    income_limit_base = {
        "Até R$ 2.500": 1_200,
        "R$ 2.501–5.000": 2_800,
        "R$ 5.001–10.000": 5_600,
        "Acima de R$ 10.000": 10_500,
    }
    product_cfg = {
        "Cartão de Crédito": {
            "share_rate": 0.045,  # monthly effective yield on utilized balance
            "term_months": 6.0,
            "pd_mult": 0.72,
            "lgd_rate": 0.58,
            "util_mean": 0.62,
        },
        "BNPL / Parcelado": {
            "share_rate": 0.052,
            "term_months": 5.0,
            "pd_mult": 1.18,
            "lgd_rate": 0.68,
            "util_mean": 0.78,
        },
        "Crédito Pessoal": {
            "share_rate": 0.064,
            "term_months": 9.0,
            "pd_mult": 1.48,
            "lgd_rate": 0.74,
            "util_mean": 0.92,
        },
    }

    channel_pd_adj = {
        "Indicação (MGM)": -0.55,
        "Orgânico / SEO": -0.45,
        "Google Ads": -0.25,
        "Parceiros Varejo": 0.05,
        "Meta Ads": 0.38,
        "Afiliados & Influencers": 0.78,
    }
    income_pd_adj = {
        "Até R$ 2.500": 0.65,
        "R$ 2.501–5.000": 0.12,
        "R$ 5.001–10.000": -0.42,
        "Acima de R$ 10.000": -0.82,
    }

    contracts = []
    seq = 1

    for row in cust_df.itertuples(index=False):
        # ~64% of customers originate a credit contract (higher if first_product is credit)
        adopt_prob = 0.86 if row.first_product in CREDIT_PRODUCTS else 0.34
        if row.onboarding_completed == 0:
            adopt_prob *= 0.45
        if rng.random() > adopt_prob:
            continue

        if row.first_product in CREDIT_PRODUCTS:
            prod = row.first_product
        else:
            prod = rng.choice(CREDIT_PRODUCTS, p=[0.54, 0.30, 0.16])

        pcfg = product_cfg[prod]
        score_norm = (row.credit_score - 300) / 650.0  # 0 to 1

        # Credit limit scales with income and score
        limit_brl = income_limit_base[row.income_bracket] * (0.55 + 0.95 * score_norm)
        limit_brl = round(max(400.0, limit_brl * rng.uniform(0.85, 1.15)), 2)

        util = float(np.clip(rng.normal(pcfg["util_mean"], 0.14), 0.20, 1.00))
        principal = round(limit_brl * util, 2)

        # Interest rate inversely related to score (risk-based pricing!)
        # Higher risk tiers carry higher gross yield, making good mid-risk segments profitable
        base_rate = pcfg["share_rate"] + 0.032 * (1.0 - score_norm)
        interest_rate = round(float(np.clip(base_rate * rng.uniform(0.94, 1.06), 0.022, 0.115)), 4)

        # Expected net interest + fee margin if contract performs
        # (avg outstanding balance ~ 0.60 * principal over term minus funding/servicing cost ~38%)
        expected_margin = round(principal * interest_rate * pcfg["term_months"] * 0.60 * 0.62, 2)

        # Logistic PD formula (log-odds) calibrated for ~11-13% portfolio 90d default
        logit = (
            -2.45
            - 3.10 * (score_norm - 0.45)
            + channel_pd_adj[row.acquisition_channel]
            + income_pd_adj[row.income_bracket]
            + (0.48 if prod == "Crédito Pessoal" else (0.25 if prod == "BNPL / Parcelado" else -0.35))
            + (0.30 if row.onboarding_completed == 0 else -0.15)
        )
        # Interaction: Affiliates + low score + BNPL/Personal Loan is particularly toxic
        if row.acquisition_channel == "Afiliados & Influencers" and row.credit_score < 600:
            logit += 0.35
        # Protective interaction: Credit Card + mid/high income + organic/MGM/Google performs well
        if (
            prod == "Cartão de Crédito"
            and row.income_bracket in ("R$ 5.001–10.000", "Acima de R$ 10.000")
            and row.acquisition_channel in ("Indicação (MGM)", "Orgânico / SEO", "Google Ads")
        ):
            logit -= 0.55

        pd_prob = float(1.0 / (1.0 + np.exp(-logit)))
        is_default = int(rng.random() < pd_prob)

        if is_default == 1:
            dpd = int(rng.choice([90, 120, 150, 180], p=[0.38, 0.28, 0.20, 0.14]))
            lgd = round(principal * pcfg["lgd_rate"] * rng.uniform(0.85, 1.12), 2)
            # Partial interest collected before default (~25% of expected margin)
            net_profit = round(expected_margin * 0.25 - lgd, 2)
        else:
            dpd = int(rng.choice([0, 15, 30, 60], p=[0.84, 0.09, 0.05, 0.02]))
            lgd = 0.0
            net_profit = expected_margin

        orig_dt = pd.Timestamp(row.signup_date) + pd.Timedelta(days=int(rng.integers(0, 22)))
        max_dt = pd.Timestamp("2026-12-28")
        if orig_dt > max_dt:
            orig_dt = pd.Timestamp(row.signup_date)

        contracts.append(
            {
                "contract_id": f"CRD_{seq:06d}",
                "customer_id": row.customer_id,
                "origination_date": orig_dt.strftime("%Y-%m-%d"),
                "origination_month": orig_dt.strftime("%Y-%m"),
                "acquisition_channel": row.acquisition_channel,
                "product_type": prod,
                "income_bracket": row.income_bracket,
                "credit_score": row.credit_score,
                "score_band": row.score_band,
                "credit_limit_brl": limit_brl,
                "principal_brl": principal,
                "interest_rate_monthly": interest_rate,
                "expected_margin_brl": expected_margin,
                "days_past_due": dpd,
                "is_default_90d": is_default,
                "loss_given_default_brl": lgd,
                "net_credit_profit_brl": net_profit,
            }
        )
        seq += 1

    return pd.DataFrame(contracts)


def reconcile_campaigns(campaigns_df: pd.DataFrame, cust_df: pd.DataFrame) -> pd.DataFrame:
    """Atualiza conversões reais nas campanhas e garante consistência com clientes gerados."""
    conv_counts = (
        cust_df.groupby("campaign_id", as_index=False)["customer_id"]
        .count()
        .rename(columns={"customer_id": "conversions"})
    )
    merged = campaigns_df.drop(columns=["target_conversions"]).merge(
        conv_counts, on="campaign_id", how="left"
    )
    merged["conversions"] = merged["conversions"].fillna(0).astype(int)
    # Ensure leads >= conversions and clicks >= leads
    merged["leads"] = np.maximum(merged["leads"], (merged["conversions"] * 1.4).astype(int))
    merged["clicks"] = np.maximum(merged["clicks"], (merged["leads"] * 1.6).astype(int))
    merged["impressions"] = np.maximum(merged["impressions"], (merged["clicks"] * 10).astype(int))
    return merged


def save_databases(tables: dict[str, pd.DataFrame]) -> None:
    """Salva CSVs em data/raw/ e cria bancos analíticos DuckDB e SQLite."""
    for name, df in tables.items():
        df.to_csv(RAW_DIR / f"{name}.csv", index=False)

    duck_path = BASE_DIR / "data" / "novapay.duckdb"
    if duck_path.exists():
        duck_path.unlink()
    con_duck = duckdb.connect(str(duck_path))
    for name, df in tables.items():
        con_duck.register(f"tmp_{name}", df)
        con_duck.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_{name}")
    con_duck.close()

    sqlite_path = BASE_DIR / "data" / "novapay.db"
    if sqlite_path.exists():
        sqlite_path.unlink()
    con_sql = sqlite3.connect(str(sqlite_path))
    for name, df in tables.items():
        df.to_sql(name, con_sql, index=False, if_exists="replace")
    con_sql.close()


def main() -> None:
    print("[1/5] Gerando campanhas de marketing...")
    campaigns_raw = generate_marketing_campaigns()

    print("[2/5] Gerando base de clientes (~18.000)...")
    customers = generate_customers(campaigns_raw)
    campaigns = reconcile_campaigns(campaigns_raw, customers)

    print("[3/5] Simulando retenção por coorte, churn e transações...")
    monthly_status, transactions = simulate_lifecycle_and_transactions(customers)

    print("[4/5] Simulando carteira de crédito e inadimplência (>=90d)...")
    credit_contracts = generate_credit_contracts(customers)

    print("[5/5] Salvando CSVs, DuckDB e SQLite...")
    tables = {
        "marketing_campaigns": campaigns,
        "customers": customers,
        "subscriptions_monthly_status": monthly_status,
        "transactions": transactions,
        "credit_contracts": credit_contracts,
    }
    save_databases(tables)

    print("\nResumo da base gerada:")
    for name, df in tables.items():
        print(f"  - {name}: {len(df):,} linhas x {df.shape[1]} colunas")
    print(f"  - Default rate (>=90d) carteira: {credit_contracts['is_default_90d'].mean():.2%}")
    print(f"  - Receita líquida transacional total: R$ {transactions['net_revenue_brl'].sum():,.2f}")
    print(f"  - Investimento total marketing: R$ {campaigns['spend_brl'].sum():,.2f}")


if __name__ == "__main__":
    main()
