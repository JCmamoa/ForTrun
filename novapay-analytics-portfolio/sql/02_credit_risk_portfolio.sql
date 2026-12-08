-- ============================================================================
-- PILAR 2: ANÁLISE DE CRÉDITO, INADIMPLÊNCIA (>=90d) E RISCO DE CARTEIRA
-- Engine: DuckDB / ANSI SQL
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 2.1 Inadimplência (>= 90d), Margem Esperada, LGD e Lucro Líquido por Faixa de Score & Renda
-- ----------------------------------------------------------------------------
WITH portfolio_base AS (
    SELECT
        contract_id,
        customer_id,
        acquisition_channel,
        product_type,
        income_bracket,
        score_band,
        credit_limit_brl,
        principal_brl,
        expected_margin_brl,
        is_default_90d,
        loss_given_default_brl,
        net_credit_profit_brl
    FROM credit_contracts
)
SELECT
    score_band,
    income_bracket,
    COUNT(*) AS contratos,
    ROUND(SUM(principal_brl), 2) AS volume_originado_brl,
    ROUND(100.0 * AVG(is_default_90d), 2) AS taxa_inadimplencia_90d_pct,
    ROUND(SUM(loss_given_default_brl), 2) AS perda_total_lgd_brl,
    ROUND(SUM(net_credit_profit_brl), 2) AS lucro_liquido_brl,
    ROUND(AVG(net_credit_profit_brl), 2) AS lucro_medio_contrato_brl,
    CASE
        WHEN SUM(net_credit_profit_brl) < 0 THEN 'Destrutivo (Cortar/Restringir)'
        WHEN AVG(is_default_90d) > 0.12 THEN 'Alerta (Ajustar Limite/Preço)'
        ELSE 'Saudável (Manter/Expandir)'
    END AS status_carteira
FROM portfolio_base
GROUP BY score_band, income_bracket
ORDER BY score_band, lucro_liquido_brl DESC;


-- ----------------------------------------------------------------------------
-- 2.2 Matriz Produto x Canal: Onde está a perda vs. onde está o lucro
-- ----------------------------------------------------------------------------
SELECT
    product_type,
    acquisition_channel,
    COUNT(*) AS contratos,
    ROUND(AVG(credit_score), 0) AS score_medio,
    ROUND(AVG(principal_brl), 2) AS principal_medio_brl,
    ROUND(100.0 * AVG(is_default_90d), 2) AS inadimplencia_90d_pct,
    ROUND(SUM(expected_margin_brl), 2) AS margem_bruta_esperada_brl,
    ROUND(SUM(loss_given_default_brl), 2) AS perda_lgd_brl,
    ROUND(SUM(net_credit_profit_brl), 2) AS lucro_liquido_brl,
    ROUND(
        100.0 * SUM(net_credit_profit_brl) / NULLIF(SUM(principal_brl), 0),
        2
    ) AS retorno_sobre_principal_pct
FROM credit_contracts
GROUP BY product_type, acquisition_channel
ORDER BY lucro_liquido_brl DESC;


-- ----------------------------------------------------------------------------
-- 2.3 Simulação SQL Comparativa: Política Atual vs Corte Linear (Score >= 650)
--     vs Política Segmentada por Risco-Retorno
-- ----------------------------------------------------------------------------
WITH policies AS (
    SELECT
        *,
        -- Política B: Corte ingênuo linear (reprova qualquer score < 650)
        CASE WHEN credit_score >= 650 THEN 1 ELSE 0 END AS approved_linear_650,
        -- Política C: Política segmentada inteligente
        -- Corta score < 500 OU (score < 620 em Afiliados/Meta para BNPL/Crédito Pessoal)
        -- OU (score < 580 e renda <= R$ 2.500 em BNPL/Crédito Pessoal), preservando bom Cartão
        CASE
            WHEN credit_score < 500 THEN 0
            WHEN credit_score < 620
                 AND acquisition_channel IN ('Afiliados & Influencers', 'Meta Ads')
                 AND product_type IN ('BNPL / Parcelado', 'Crédito Pessoal') THEN 0
            WHEN credit_score < 580
                 AND income_bracket = 'Até R$ 2.500'
                 AND product_type IN ('BNPL / Parcelado', 'Crédito Pessoal') THEN 0
            ELSE 1
        END AS approved_segmented
    FROM credit_contracts
)
SELECT
    '1. Política Atual (Sem Corte Adicional)' AS cenario,
    COUNT(*) AS contratos_aprovados,
    ROUND(100.0, 1) AS taxa_aprovacao_pct,
    ROUND(SUM(principal_brl), 2) AS volume_originado_brl,
    ROUND(100.0 * AVG(is_default_90d), 2) AS inadimplencia_90d_pct,
    ROUND(SUM(loss_given_default_brl), 2) AS perda_lgd_brl,
    ROUND(SUM(net_credit_profit_brl), 2) AS lucro_liquido_carteira_brl
FROM policies

UNION ALL

SELECT
    '2. Corte Linear (Score >= 650)' AS cenario,
    SUM(approved_linear_650) AS contratos_aprovados,
    ROUND(100.0 * AVG(approved_linear_650), 1) AS taxa_aprovacao_pct,
    ROUND(SUM(CASE WHEN approved_linear_650 = 1 THEN principal_brl ELSE 0 END), 2) AS volume_originado_brl,
    ROUND(
        100.0 * SUM(CASE WHEN approved_linear_650 = 1 THEN is_default_90d ELSE 0 END) /
        NULLIF(SUM(approved_linear_650), 0),
        2
    ) AS inadimplencia_90d_pct,
    ROUND(SUM(CASE WHEN approved_linear_650 = 1 THEN loss_given_default_brl ELSE 0 END), 2) AS perda_lgd_brl,
    ROUND(SUM(CASE WHEN approved_linear_650 = 1 THEN net_credit_profit_brl ELSE 0 END), 2) AS lucro_liquido_carteira_brl
FROM policies

UNION ALL

SELECT
    '3. Política Segmentada (Risco-Retorno)' AS cenario,
    SUM(approved_segmented) AS contratos_aprovados,
    ROUND(100.0 * AVG(approved_segmented), 1) AS taxa_aprovacao_pct,
    ROUND(SUM(CASE WHEN approved_segmented = 1 THEN principal_brl ELSE 0 END), 2) AS volume_originado_brl,
    ROUND(
        100.0 * SUM(CASE WHEN approved_segmented = 1 THEN is_default_90d ELSE 0 END) /
        NULLIF(SUM(approved_segmented), 0),
        2
    ) AS inadimplencia_90d_pct,
    ROUND(SUM(CASE WHEN approved_segmented = 1 THEN loss_given_default_brl ELSE 0 END), 2) AS perda_lgd_brl,
    ROUND(SUM(CASE WHEN approved_segmented = 1 THEN net_credit_profit_brl ELSE 0 END), 2) AS lucro_liquido_carteira_brl
FROM policies;
