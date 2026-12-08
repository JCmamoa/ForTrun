-- ============================================================================
-- PILAR 3: ROI DE MARKETING, CAC, PAYBACK E ATRIBUIÇÃO DE CANAIS
-- Engine: DuckDB / ANSI SQL
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 3.1 Funil Completo por Canal: Verba, CPL, CAC, LTV Bruto vs LTV Ajustado ao Risco
-- ----------------------------------------------------------------------------
WITH mkt_agg AS (
    SELECT
        acquisition_channel,
        SUM(spend_brl) AS total_spend_brl,
        SUM(impressions) AS total_impressions,
        SUM(clicks) AS total_clicks,
        SUM(leads) AS total_leads,
        SUM(conversions) AS total_conversions
    FROM marketing_campaigns
    GROUP BY acquisition_channel
),
cust_tx AS (
    SELECT
        c.acquisition_channel,
        c.customer_id,
        COALESCE(SUM(t.contribution_margin_brl), 0.0) AS tx_margin_brl
    FROM customers c
    LEFT JOIN transactions t ON c.customer_id = t.customer_id
    GROUP BY c.acquisition_channel, c.customer_id
),
cust_cr AS (
    SELECT
        customer_id,
        SUM(net_credit_profit_brl) AS credit_profit_brl
    FROM credit_contracts
    GROUP BY customer_id
),
unit_economics AS (
    SELECT
        ctx.acquisition_channel,
        COUNT(*) AS clientes_ativos_base,
        SUM(ctx.tx_margin_brl) AS total_tx_margin_brl,
        SUM(COALESCE(ccr.credit_profit_brl, 0.0)) AS total_credit_profit_brl,
        SUM(ctx.tx_margin_brl + COALESCE(ccr.credit_profit_brl, 0.0)) AS total_net_ltv_brl
    FROM cust_tx ctx
    LEFT JOIN cust_cr ccr ON ctx.customer_id = ccr.customer_id
    GROUP BY ctx.acquisition_channel
)
SELECT
    m.acquisition_channel,
    ROUND(m.total_spend_brl, 2) AS investimento_brl,
    m.total_leads AS leads,
    m.total_conversions AS novos_clientes,
    ROUND(100.0 * m.total_conversions / NULLIF(m.total_leads, 0), 2) AS conv_lead_cliente_pct,
    ROUND(m.total_spend_brl / NULLIF(m.total_leads, 0), 2) AS cpl_brl,
    ROUND(m.total_spend_brl / NULLIF(m.total_conversions, 0), 2) AS cac_brl,
    ROUND(u.total_tx_margin_brl / NULLIF(u.clientes_ativos_base, 0), 2) AS ltv_transacional_brl,
    ROUND(u.total_net_ltv_brl / NULLIF(u.clientes_ativos_base, 0), 2) AS ltv_ajustado_risco_brl,
    ROUND(
        (u.total_net_ltv_brl / NULLIF(u.clientes_ativos_base, 0)) /
        NULLIF(m.total_spend_brl / NULLIF(m.total_conversions, 0), 0),
        2
    ) AS ratio_ltv_cac,
    ROUND(
        100.0 * (u.total_net_ltv_brl - m.total_spend_brl) / NULLIF(m.total_spend_brl, 0),
        1
    ) AS roi_liquido_pct
FROM mkt_agg m
JOIN unit_economics u ON m.acquisition_channel = u.acquisition_channel
ORDER BY ratio_ltv_cac DESC;


-- ----------------------------------------------------------------------------
-- 3.2 Retorno Acumulado por Canal ao Longo do Tempo (Payback em M0, M3, M6, M12)
-- ----------------------------------------------------------------------------
WITH channel_cac AS (
    SELECT
        acquisition_channel,
        SUM(spend_brl) / NULLIF(SUM(conversions), 0) AS cac_brl
    FROM marketing_campaigns
    GROUP BY acquisition_channel
),
monthly_margin_by_tenure AS (
    SELECT
        c.acquisition_channel,
        CAST(
            (CAST(SUBSTR(t.tx_month, 1, 4) AS INTEGER) - CAST(SUBSTR(c.cohort_month, 1, 4) AS INTEGER)) * 12
            + (CAST(SUBSTR(t.tx_month, 6, 2) AS INTEGER) - CAST(SUBSTR(c.cohort_month, 6, 2) AS INTEGER))
            AS INTEGER
        ) AS tenure_month,
        SUM(t.contribution_margin_brl) AS margin_brl,
        COUNT(DISTINCT c.customer_id) AS cohort_customers
    FROM customers c
    JOIN transactions t ON c.customer_id = t.customer_id
    WHERE c.cohort_month <= '2025-12'  -- apenas safras maduras (12+ meses observáveis)
    GROUP BY c.acquisition_channel, tenure_month
),
mature_cohort_size AS (
    SELECT
        acquisition_channel,
        COUNT(DISTINCT customer_id) AS n_mature_customers
    FROM customers
    WHERE cohort_month <= '2025-12'
    GROUP BY acquisition_channel
),
cum_roas AS (
    SELECT
        m.acquisition_channel,
        m.tenure_month,
        ROUND(
            SUM(m.margin_brl) OVER (
                PARTITION BY m.acquisition_channel
                ORDER BY m.tenure_month
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / NULLIF(ms.n_mature_customers, 0),
            2
        ) AS cumulative_margin_per_cust_brl,
        ROUND(cc.cac_brl, 2) AS cac_brl
    FROM monthly_margin_by_tenure m
    JOIN mature_cohort_size ms ON m.acquisition_channel = ms.acquisition_channel
    JOIN channel_cac cc ON m.acquisition_channel = cc.acquisition_channel
    WHERE m.tenure_month BETWEEN 0 AND 12
)
SELECT
    acquisition_channel,
    cac_brl,
    MAX(CASE WHEN tenure_month = 0 THEN cumulative_margin_per_cust_brl END) AS ltv_m0_brl,
    MAX(CASE WHEN tenure_month = 3 THEN cumulative_margin_per_cust_brl END) AS ltv_m3_brl,
    MAX(CASE WHEN tenure_month = 6 THEN cumulative_margin_per_cust_brl END) AS ltv_m6_brl,
    MAX(CASE WHEN tenure_month = 12 THEN cumulative_margin_per_cust_brl END) AS ltv_m12_brl,
    MIN(CASE WHEN cumulative_margin_per_cust_brl >= cac_brl THEN tenure_month END) AS payback_meses_transacional
FROM cum_roas
GROUP BY acquisition_channel, cac_brl
ORDER BY payback_meses_transacional NULLS LAST, ltv_m12_brl DESC;
