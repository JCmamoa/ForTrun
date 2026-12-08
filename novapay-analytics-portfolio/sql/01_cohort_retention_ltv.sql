-- ============================================================================
-- PILAR 1: VAZAMENTO DE RECEITA, RETENÇÃO POR COORTE, CHURN E LTV
-- Engine: DuckDB / ANSI SQL (CTEs + Window Functions)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 1.1 Matriz de Retenção Mensal por Coorte (Safra) e Churn Rate M1/M3/M6
-- ----------------------------------------------------------------------------
WITH cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT customer_id) AS cohort_size
    FROM customers
    GROUP BY cohort_month
),
cohort_activity AS (
    SELECT
        s.cohort_month,
        s.months_since_signup,
        COUNT(DISTINCT CASE WHEN s.is_active = 1 THEN s.customer_id END) AS active_customers,
        SUM(s.churned_in_month) AS churned_customers,
        SUM(s.monthly_revenue_brl) AS monthly_revenue_brl
    FROM subscriptions_monthly_status s
    GROUP BY s.cohort_month, s.months_since_signup
),
retention_enriched AS (
    SELECT
        a.cohort_month,
        cs.cohort_size,
        a.months_since_signup,
        a.active_customers,
        a.churned_customers,
        ROUND(100.0 * a.active_customers / NULLIF(cs.cohort_size, 0), 2) AS retention_pct,
        ROUND(
            100.0 * a.churned_customers /
            NULLIF(LAG(a.active_customers) OVER (
                PARTITION BY a.cohort_month ORDER BY a.months_since_signup
            ), 0),
            2
        ) AS monthly_hazard_churn_pct,
        ROUND(a.monthly_revenue_brl, 2) AS monthly_revenue_brl,
        ROUND(
            SUM(a.monthly_revenue_brl) OVER (
                PARTITION BY a.cohort_month
                ORDER BY a.months_since_signup
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / NULLIF(cs.cohort_size, 0),
            2
        ) AS cumulative_arpu_brl
    FROM cohort_activity a
    JOIN cohort_sizes cs ON a.cohort_month = cs.cohort_month
)
SELECT
    cohort_month,
    cohort_size,
    months_since_signup,
    active_customers,
    churned_customers,
    retention_pct,
    COALESCE(monthly_hazard_churn_pct, 0.0) AS monthly_hazard_churn_pct,
    monthly_revenue_brl,
    cumulative_arpu_brl
FROM retention_enriched
ORDER BY cohort_month, months_since_signup;


-- ----------------------------------------------------------------------------
-- 1.2 Diagnóstico de Vazamento: Comparativo Safra Crítica (2026-02/03) vs Demais
-- ----------------------------------------------------------------------------
WITH customer_lifespan AS (
    SELECT
        c.customer_id,
        c.cohort_month,
        c.acquisition_channel,
        c.onboarding_completed,
        MAX(s.months_since_signup) AS max_observed_month,
        MAX(CASE WHEN s.months_since_signup = 1 AND s.is_active = 1 THEN 1 ELSE 0 END) AS retained_m1,
        MAX(CASE WHEN s.months_since_signup = 3 AND s.is_active = 1 THEN 1 ELSE 0 END) AS retained_m3,
        MAX(s.churned_in_month) AS ever_churned
    FROM customers c
    JOIN subscriptions_monthly_status s ON c.customer_id = s.customer_id
    WHERE c.cohort_month <= '2026-09'  -- garante janela mínima de 3 meses de maturação
    GROUP BY c.customer_id, c.cohort_month, c.acquisition_channel, c.onboarding_completed
),
customer_value AS (
    SELECT
        customer_id,
        COUNT(*) AS total_tx,
        SUM(gmv_brl) AS total_gmv_brl,
        SUM(net_revenue_brl) AS total_net_revenue_brl,
        SUM(contribution_margin_brl) AS total_margin_brl,
        AVG(gmv_brl) AS avg_ticket_brl
    FROM transactions
    GROUP BY customer_id
)
SELECT
    l.cohort_month,
    COUNT(*) AS clientes,
    ROUND(100.0 * AVG(l.onboarding_completed), 1) AS onboarding_pct,
    ROUND(100.0 * AVG(l.retained_m1), 1) AS retencao_m1_pct,
    ROUND(100.0 * AVG(l.retained_m3), 1) AS retencao_m3_pct,
    ROUND(100.0 * AVG(l.ever_churned), 1) AS churn_acumulado_pct,
    ROUND(AVG(v.avg_ticket_brl), 2) AS ticket_medio_gmv_brl,
    ROUND(AVG(v.total_margin_brl), 2) AS ltv_margem_medio_brl,
    DENSE_RANK() OVER (ORDER BY AVG(l.retained_m1) ASC) AS rank_pior_retencao_m1
FROM customer_lifespan l
LEFT JOIN customer_value v ON l.customer_id = v.customer_id
GROUP BY l.cohort_month
ORDER BY l.cohort_month;


-- ----------------------------------------------------------------------------
-- 1.3 LTV Transacional, LTV Ajustado ao Risco de Crédito, Churn e Ticket por Canal
-- ----------------------------------------------------------------------------
WITH tx_by_customer AS (
    SELECT
        customer_id,
        COUNT(*) AS n_tx,
        AVG(gmv_brl) AS avg_ticket_gmv,
        SUM(net_revenue_brl) AS gross_net_revenue,
        SUM(contribution_margin_brl) AS tx_margin_ltv
    FROM transactions
    GROUP BY customer_id
),
credit_by_customer AS (
    SELECT
        customer_id,
        SUM(net_credit_profit_brl) AS net_credit_profit,
        SUM(loss_given_default_brl) AS credit_loss_lgd
    FROM credit_contracts
    GROUP BY customer_id
),
status_by_customer AS (
    SELECT
        customer_id,
        MAX(churned_in_month) AS has_churned,
        SUM(is_active) AS active_months
    FROM subscriptions_monthly_status
    GROUP BY customer_id
)
SELECT
    c.acquisition_channel,
    COUNT(*) AS total_clientes,
    ROUND(100.0 * AVG(c.onboarding_completed), 1) AS taxa_onboarding_pct,
    ROUND(100.0 * AVG(st.has_churned), 1) AS churn_rate_global_pct,
    ROUND(AVG(st.active_months), 2) AS vida_media_meses,
    ROUND(AVG(tx.avg_ticket_gmv), 2) AS ticket_medio_brl,
    ROUND(AVG(tx.tx_margin_ltv), 2) AS ltv_transacional_brl,
    ROUND(AVG(COALESCE(cr.net_credit_profit, 0.0)), 2) AS lucro_credito_medio_brl,
    ROUND(AVG(tx.tx_margin_ltv + COALESCE(cr.net_credit_profit, 0.0)), 2) AS ltv_ajustado_risco_brl,
    ROUND(SUM(COALESCE(cr.credit_loss_lgd, 0.0)), 2) AS perda_credito_total_brl
FROM customers c
LEFT JOIN tx_by_customer tx ON c.customer_id = tx.customer_id
LEFT JOIN credit_by_customer cr ON c.customer_id = cr.customer_id
LEFT JOIN status_by_customer st ON c.customer_id = st.customer_id
GROUP BY c.acquisition_channel
ORDER BY ltv_ajustado_risco_brl DESC;
