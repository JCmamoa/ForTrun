"""
Executa as consultas SQL analíticas no DuckDB, treina modelos estatísticos/classificação
em Python e gera as simulações de impacto financeiro para os 3 pilares:
  1. Vazamento de Receita & Simulação de Ação de Retenção
  2. Modelo de Risco de Crédito (Regressão Logística PD, ROC-AUC, KS) & Simulador de Políticas
  3. Otimização e Realocação de Orçamento de Marketing (ROI & Payback)

Salva resultados estruturados em data/processed/.
"""

from __future__ import annotations

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "novapay.duckdb"
SQL_DIR = BASE_DIR / "sql"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def split_sql_statements(sql_text: str) -> list[str]:
    """Divide arquivo SQL em statements individuais ignorando blocos vazios."""
    cleaned_lines = [
        line for line in sql_text.splitlines() if not line.strip().startswith("--")
    ]
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def run_sql_suite(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Executa todas as queries SQL dos 3 pilares e exporta para data/processed/."""
    mapping = {
        "01_cohort_retention_ltv.sql": [
            "sql_cohort_retention_matrix",
            "sql_cohort_leakage_summary",
            "sql_channel_ltv_churn",
        ],
        "02_credit_risk_portfolio.sql": [
            "sql_credit_score_income_matrix",
            "sql_credit_product_channel",
            "sql_credit_policy_comparison",
        ],
        "03_marketing_roi_attribution.sql": [
            "sql_marketing_funnel_roi",
            "sql_marketing_payback_cohorts",
        ],
    }

    results: dict[str, pd.DataFrame] = {}
    for filename, output_names in mapping.items():
        sql_text = (SQL_DIR / filename).read_text(encoding="utf-8")
        stmts = split_sql_statements(sql_text)
        assert len(stmts) == len(output_names), (
            f"Esperado {len(output_names)} queries em {filename}, encontrado {len(stmts)}"
        )
        for out_name, stmt in zip(output_names, stmts):
            df = con.execute(stmt).df()
            df.to_csv(PROCESSED_DIR / f"{out_name}.csv", index=False)
            results[out_name] = df
            print(f"  [SQL] {out_name}: {len(df)} linhas exportadas")
    return results


def simulate_retention_action(con: duckdb.DuckDBPyConnection) -> dict:
    """
    Calcula o impacto financeiro do vazamento de receita na safra crítica (2026-02 / 2026-03)
    e projeta o ganho líquido de uma ação de ativação + retenção D+14 (com CTEs separadas
    para evitar produto cartesiano e usando custo realista de incentivo + CRM).
    """
    df = con.execute(
        """
        WITH status_agg AS (
            SELECT
                customer_id,
                MAX(CASE WHEN months_since_signup = 1 AND is_active = 1 THEN 1 ELSE 0 END) AS ret_m1,
                MAX(CASE WHEN months_since_signup = 3 AND is_active = 1 THEN 1 ELSE 0 END) AS ret_m3,
                SUM(CASE WHEN months_since_signup <= 5 THEN is_active ELSE 0 END) AS active_months_6m
            FROM subscriptions_monthly_status
            GROUP BY customer_id
        ),
        tx_agg AS (
            SELECT
                c.customer_id,
                COALESCE(SUM(CASE WHEN (
                    (CAST(SUBSTR(t.tx_month, 1, 4) AS INT) - CAST(SUBSTR(c.cohort_month, 1, 4) AS INT)) * 12
                    + (CAST(SUBSTR(t.tx_month, 6, 2) AS INT) - CAST(SUBSTR(c.cohort_month, 6, 2) AS INT))
                ) BETWEEN 0 AND 5 THEN t.contribution_margin_brl ELSE 0.0 END), 0.0) AS tx_margin_6m_brl,
                COALESCE(SUM(t.contribution_margin_brl), 0.0) AS tx_margin_ltv_brl
            FROM customers c
            LEFT JOIN transactions t ON c.customer_id = t.customer_id
            GROUP BY c.customer_id
        ),
        cr_agg AS (
            SELECT
                customer_id,
                COALESCE(SUM(net_credit_profit_brl), 0.0) AS credit_profit_brl
            FROM credit_contracts
            GROUP BY customer_id
        )
        SELECT
            c.customer_id,
            c.cohort_month,
            c.acquisition_channel,
            c.onboarding_completed,
            sa.ret_m1,
            sa.ret_m3,
            sa.active_months_6m,
            ta.tx_margin_6m_brl,
            (ta.tx_margin_ltv_brl + COALESCE(ca.credit_profit_brl, 0.0)) AS total_ltv_brl
        FROM customers c
        JOIN status_agg sa ON c.customer_id = sa.customer_id
        JOIN tx_agg ta ON c.customer_id = ta.customer_id
        LEFT JOIN cr_agg ca ON c.customer_id = ca.customer_id
        WHERE c.cohort_month <= '2026-07'
        """
    ).df()

    df["cohort_group"] = np.where(
        df["cohort_month"].isin(["2026-02", "2026-03"]),
        "Safra Crítica (2026-02/03)",
        "Safras Baseline",
    )

    grp = (
        df.groupby("cohort_group", as_index=False)
        .agg(
            clientes=("customer_id", "count"),
            onboarding_pct=("onboarding_completed", lambda s: round(100 * s.mean(), 1)),
            ret_m1_pct=("ret_m1", lambda s: round(100 * s.mean(), 1)),
            ret_m3_pct=("ret_m3", lambda s: round(100 * s.mean(), 1)),
            avg_active_months=("active_months_6m", lambda s: round(s.mean(), 2)),
            avg_margin_6m_brl=("tx_margin_6m_brl", lambda s: round(s.mean(), 2)),
            avg_total_ltv_brl=("total_ltv_brl", lambda s: round(s.mean(), 2)),
        )
    )

    crit = grp.loc[grp["cohort_group"] == "Safra Crítica (2026-02/03)"].iloc[0]
    base = grp.loc[grp["cohort_group"] == "Safras Baseline"].iloc[0]

    # Gap unitário na safra crítica (janela 6m transacional e LTV total observado)
    margin_gap_per_user = float(base["avg_margin_6m_brl"] - crit["avg_margin_6m_brl"])
    historical_leakage_brl = round(margin_gap_per_user * int(crit["clientes"]), 2)

    # Estimativa controlada por canal do ganho em LTV (transacional + crédito)
    within_channel = (
        df.groupby(["acquisition_channel", "onboarding_completed"], as_index=False)["total_ltv_brl"]
        .mean()
        .pivot(index="acquisition_channel", columns="onboarding_completed", values="total_ltv_brl")
    )
    within_channel["uplift"] = within_channel[1] - within_channel[0]
    ch_weights = df.loc[df["onboarding_completed"] == 0, "acquisition_channel"].value_counts(normalize=True)
    controlled_uplift_ltv = float((within_channel["uplift"] * ch_weights).sum())

    # Ação: Onboarding Guiado + Cashback R$ 15 na 2ª transação em 14 dias + CRM (R$ 18/ativado)
    semiannual_new_users = 6000
    unactivated_rate = float(1.0 - df["onboarding_completed"].mean())
    target_unactivated = int(round(semiannual_new_users * unactivated_rate))
    # Fator conservador de atribuição causal (45% do gap intra-canal é atribuível à ativação)
    causal_uplift_per_activated = controlled_uplift_ltv * 0.45

    activated_conservative = int(round(target_unactivated * 0.35))
    activated_optimistic = int(round(target_unactivated * 0.55))

    incentive_cost_per_user = 18.0
    gross_gain_cons = round(activated_conservative * causal_uplift_per_activated, 2)
    cost_cons = round(activated_conservative * incentive_cost_per_user, 2)
    net_gain_cons = round(gross_gain_cons - cost_cons, 2)

    gross_gain_opt = round(activated_optimistic * causal_uplift_per_activated, 2)
    cost_opt = round(activated_optimistic * incentive_cost_per_user, 2)
    net_gain_opt = round(gross_gain_opt - cost_opt, 2)

    onb_vs_non = df.groupby("onboarding_completed")["tx_margin_6m_brl"].mean()

    summary = {
        "safra_critica_clientes": int(crit["clientes"]),
        "safra_critica_ret_m1_pct": float(crit["ret_m1_pct"]),
        "safra_critica_ret_m3_pct": float(crit["ret_m3_pct"]),
        "baseline_ret_m1_pct": float(base["ret_m1_pct"]),
        "baseline_ret_m3_pct": float(base["ret_m3_pct"]),
        "baseline_margem_6m_brl": float(base["avg_margin_6m_brl"]),
        "safra_critica_margem_6m_brl": float(crit["avg_margin_6m_brl"]),
        "vazamento_unitario_6m_brl": round(margin_gap_per_user, 2),
        "vazamento_historico_safra_critica_brl": historical_leakage_brl,
        "margem_6m_onboarding_sim_brl": round(float(onb_vs_non[1]), 2),
        "margem_6m_onboarding_nao_brl": round(float(onb_vs_non[0]), 2),
        "uplift_controlado_causal_6m_brl": round(causal_uplift_per_activated, 2),
        "cenario_conservador": {
            "clientes_ativados_semestre": activated_conservative,
            "receita_margem_recuperada_brl": gross_gain_cons,
            "custo_acao_brl": cost_cons,
            "impacto_liquido_semestral_brl": net_gain_cons,
            "roi_acao_pct": round(100.0 * net_gain_cons / cost_cons, 1),
        },
        "cenario_otimista": {
            "clientes_ativados_semestre": activated_optimistic,
            "receita_margem_recuperada_brl": gross_gain_opt,
            "custo_acao_brl": cost_opt,
            "impacto_liquido_semestral_brl": net_gain_opt,
            "roi_acao_pct": round(100.0 * net_gain_opt / cost_opt, 1),
        },
    }

    grp.to_csv(PROCESSED_DIR / "retention_cohort_comparison.csv", index=False)
    return summary


def train_credit_model_and_simulate(con: duckdb.DuckDBPyConnection) -> dict:
    """
    Treina modelo de Probabilidade de Default (Regressão Logística) em Python e compara
    4 cenários de política de crédito, quantificando redução de inadimplência vs.
    preservação de clientes lucrativos.
    """
    df = con.execute(
        """
        SELECT
            cc.*,
            c.onboarding_completed,
            c.region,
            c.age_band
        FROM credit_contracts cc
        JOIN customers c ON cc.customer_id = c.customer_id
        """
    ).df()

    features = [
        "credit_score",
        "income_bracket",
        "acquisition_channel",
        "product_type",
        "credit_limit_brl",
        "interest_rate_monthly",
        "onboarding_completed",
    ]
    num_cols = ["credit_score", "credit_limit_brl", "interest_rate_monthly", "onboarding_completed"]
    cat_cols = ["income_bracket", "acquisition_channel", "product_type"]

    X = df[features]
    y = df["is_default_90d"]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.25, random_state=42, stratify=y
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )
    clf = Pipeline(
        steps=[
            ("pre", pre),
            ("model", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)

    pd_test = clf.predict_proba(X_test)[:, 1]
    pd_all = clf.predict_proba(X)[:, 1]
    df["pred_pd_90d"] = pd_all

    auc = float(roc_auc_score(y_test, pd_test))
    gini = 2 * auc - 1
    brier = float(brier_score_loss(y_test, pd_test))
    ks_stat = float(ks_2samp(pd_test[y_test == 1], pd_test[y_test == 0]).statistic)

    # Extract top risk drivers (odds ratios)
    ohe_names = list(
        clf.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    )
    feat_names = num_cols + ohe_names
    coefs = clf.named_steps["model"].coef_[0]
    drivers_df = pd.DataFrame(
        {
            "feature": feat_names,
            "coef_log_odds": np.round(coefs, 4),
            "odds_ratio": np.round(np.exp(coefs), 3),
        }
    ).sort_values("coef_log_odds", ascending=False)
    drivers_df.to_csv(PROCESSED_DIR / "credit_model_drivers.csv", index=False)

    # Expected profit calculation per contract using model PD and historical LGD ratio
    avg_lgd_pct_by_prod = (
        df[df["is_default_90d"] == 1]
        .assign(lgd_pct=lambda x: x["loss_given_default_brl"] / x["principal_brl"])
        .groupby("product_type")["lgd_pct"]
        .mean()
        .to_dict()
    )
    df["est_lgd_brl"] = df.apply(
        lambda r: r["principal_brl"] * avg_lgd_pct_by_prod.get(r["product_type"], 0.65), axis=1
    )
    df["expected_net_profit_model"] = (
        df["expected_margin_brl"] * (1 - df["pred_pd_90d"])
        + (df["expected_margin_brl"] * 0.25 - df["est_lgd_brl"]) * df["pred_pd_90d"]
    )

    # Define profitable customers (non-defaulting performing contracts)
    performing_mask = df["is_default_90d"] == 0
    total_performing = int(performing_mask.sum())

    # 4 Credit Policy Scenarios on full portfolio
    scenarios = {
        "1. Política Atual (Baseline)": np.ones(len(df), dtype=bool),
        "2. Corte Linear (Score >= 650)": df["credit_score"] >= 650,
        "3. Política Segmentada (Regras)": ~(
            (df["credit_score"] < 500)
            | (
                (df["credit_score"] < 620)
                & (df["acquisition_channel"].isin(["Afiliados & Influencers", "Meta Ads"]))
                & (df["product_type"].isin(["BNPL / Parcelado", "Crédito Pessoal"]))
            )
            | (
                (df["credit_score"] < 580)
                & (df["income_bracket"] == "Até R$ 2.500")
                & (df["product_type"].isin(["BNPL / Parcelado", "Crédito Pessoal"]))
            )
        ),
        "4. Política Otimizada por Modelo PD (EV > R$ 15)": df["expected_net_profit_model"] > 15.0,
    }

    sim_rows = []
    for name, mask in scenarios.items():
        sub = df.loc[mask]
        profitable_retained_pct = 100.0 * (mask & performing_mask).sum() / total_performing
        sim_rows.append(
            {
                "cenario": name,
                "contratos_aprovados": int(mask.sum()),
                "taxa_aprovacao_pct": round(100.0 * mask.mean(), 1),
                "clientes_lucrativos_preservados_pct": round(profitable_retained_pct, 1),
                "volume_originado_brl": round(float(sub["principal_brl"].sum()), 2),
                "inadimplencia_90d_pct": round(100.0 * sub["is_default_90d"].mean(), 2),
                "perda_lgd_brl": round(float(sub["loss_given_default_brl"].sum()), 2),
                "lucro_liquido_carteira_brl": round(float(sub["net_credit_profit_brl"].sum()), 2),
            }
        )

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(PROCESSED_DIR / "credit_policy_simulation.csv", index=False)

    # Also save PD deciles / score calibration table
    df["pd_decile"] = pd.qcut(df["pred_pd_90d"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    calib_df = (
        df.groupby("pd_decile", observed=False, as_index=False)
        .agg(
            contratos=("contract_id", "count"),
            pd_prevista_pct=("pred_pd_90d", lambda s: round(100 * s.mean(), 2)),
            inadimplencia_real_pct=("is_default_90d", lambda s: round(100 * s.mean(), 2)),
            lucro_medio_brl=("net_credit_profit_brl", lambda s: round(s.mean(), 2)),
        )
    )
    calib_df.to_csv(PROCESSED_DIR / "credit_model_calibration.csv", index=False)

    return {
        "n_contracts": int(len(df)),
        "roc_auc_test": round(auc, 4),
        "gini_test": round(gini, 4),
        "ks_test": round(ks_stat, 4),
        "brier_score_test": round(brier, 4),
        "scenarios": sim_rows,
    }


def optimize_marketing_budget(sql_results: dict[str, pd.DataFrame]) -> dict:
    """
    Simula realocação orçamento-neutra entre canais considerando retornos decrescentes
    (elasticidade 0.78 na captação marginal) e LTV ajustado ao risco de crédito.
    """
    mkt = sql_results["sql_marketing_funnel_roi"].copy()

    # Budget-neutral reallocation:
    # Reduce Afiliados (-45%) and Meta Ads (-20%), reallocate into Indicação (MGM), Google Ads, Parceiros Varejo
    total_spend = float(mkt["investimento_brl"].sum())

    shift_from = {
        "Afiliados & Influencers": -0.45,
        "Meta Ads": -0.20,
    }
    freed_budget = 0.0
    for ch, pct in shift_from.items():
        ch_spend = float(mkt.loc[mkt["acquisition_channel"] == ch, "investimento_brl"].iloc[0])
        freed_budget += abs(pct) * ch_spend

    # Distribute freed budget into high-LTV/CAC channels (20% MGM, 45% Google Ads, 35% Parceiros)
    alloc_weights = {
        "Indicação (MGM)": 0.20,
        "Google Ads": 0.45,
        "Parceiros Varejo": 0.35,
        "Orgânico / SEO": 0.0,
    }

    rows = []
    for row in mkt.itertuples(index=False):
        ch = row.acquisition_channel
        cur_spend = float(row.investimento_brl)
        if ch in shift_from:
            new_spend = cur_spend * (1.0 + shift_from[ch])
        else:
            new_spend = cur_spend + freed_budget * alloc_weights.get(ch, 0.0)

        spend_ratio = new_spend / cur_spend
        # Concave volume elasticity (0.72 for MGM saturation, 0.82 for Search/Partners)
        if spend_ratio > 1.0:
            elast = 0.72 if ch == "Indicação (MGM)" else 0.82
        else:
            elast = 0.94
        new_customers = int(round(row.novos_clientes * (spend_ratio ** elast)))
        new_cac = round(new_spend / max(1, new_customers), 2)
        # Quality stays proportional to channel LTV; slight uplift when cutting toxic Affiliate bottom
        ltv_adj = float(row.ltv_ajustado_risco_brl)
        if ch == "Afiliados & Influencers":
            ltv_adj *= 1.12  # cutting lowest-tier affiliate sub-publishers improves average quality

        new_total_net_ltv = new_customers * ltv_adj
        new_net_profit = new_total_net_ltv - new_spend

        cur_total_net_ltv = row.novos_clientes * float(row.ltv_ajustado_risco_brl)
        cur_net_profit = cur_total_net_ltv - cur_spend

        rows.append(
            {
                "acquisition_channel": ch,
                "verba_atual_brl": round(cur_spend, 2),
                "verba_proposta_brl": round(new_spend, 2),
                "delta_verba_pct": round(100.0 * (new_spend - cur_spend) / cur_spend, 1),
                "clientes_atuais": int(row.novos_clientes),
                "clientes_propostos": new_customers,
                "cac_atual_brl": float(row.cac_brl),
                "cac_proposto_brl": new_cac,
                "ltv_ajustado_atual_brl": float(row.ltv_ajustado_risco_brl),
                "ltv_ajustado_proposto_brl": round(ltv_adj, 2),
                "lucro_liquido_atual_brl": round(cur_net_profit, 2),
                "lucro_liquido_proposto_brl": round(new_net_profit, 2),
            }
        )

    realloc_df = pd.DataFrame(rows)
    realloc_df.to_csv(PROCESSED_DIR / "marketing_reallocation.csv", index=False)

    cur_profit = float(realloc_df["lucro_liquido_atual_brl"].sum())
    new_profit = float(realloc_df["lucro_liquido_proposto_brl"].sum())
    cur_cust = int(realloc_df["clientes_atuais"].sum())
    new_cust = int(realloc_df["clientes_propostos"].sum())

    return {
        "orcamento_total_18m_brl": round(total_spend, 2),
        "verba_realocada_brl": round(freed_budget, 2),
        "clientes_atuais": cur_cust,
        "clientes_propostos": new_cust,
        "cac_blended_atual_brl": round(total_spend / cur_cust, 2),
        "cac_blended_proposto_brl": round(total_spend / new_cust, 2),
        "lucro_liquido_mkt_atual_brl": round(cur_profit, 2),
        "lucro_liquido_mkt_proposto_brl": round(new_profit, 2),
        "ganho_liquido_incremental_brl": round(new_profit - cur_profit, 2),
        "roi_blended_atual_pct": round(100.0 * cur_profit / total_spend, 1),
        "roi_blended_proposto_pct": round(100.0 * new_profit / total_spend, 1),
    }


def main() -> None:
    print("[1/4] Conectando ao DuckDB e executando queries SQL...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    sql_results = run_sql_suite(con)

    print("[2/4] Calculando impacto financeiro da ação de retenção...")
    retention_summary = simulate_retention_action(con)

    print("[3/4] Treinando modelo de PD (Regressão Logística) e simulando políticas...")
    credit_summary = train_credit_model_and_simulate(con)

    print("[4/4] Otimizando alocação de verba de marketing (ROI & Payback)...")
    marketing_summary = optimize_marketing_budget(sql_results)

    con.close()

    # Global executive KPIs
    exec_kpis = {
        "retention": retention_summary,
        "credit": credit_summary,
        "marketing": marketing_summary,
    }
    (PROCESSED_DIR / "executive_kpis.json").write_text(
        json.dumps(exec_kpis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nPipeline analítico concluído! Resumo executivo salvo em data/processed/executive_kpis.json")
    print(json.dumps(exec_kpis, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
