# NovaPay Brasil — Diagnóstico de Vazamento de Receita, Risco de Crédito e ROI de Marketing

> **Resumo Executivo (TL;DR)**
> Simulação ponta a ponta da operação de uma fintech/varejo digital (**NovaPay Brasil**, 18 meses, **18.003 clientes**, **165.898 transações**, **11.538 contratos de crédito** e **R$ 3,60M** em mídia) integrando **SQL (CTEs & Window Functions no DuckDB)**, **Python (Regressão Logística, simulação de políticas e otimização com elasticidade)** e **Dashboard Interativo (Plotly/HTML)**.
>
> **3 Decisões de Negócio & Impacto Financeiro Estimado:**
> 1. **Estancar Vazamento de Coorte (`2026-02/03`):** A aceleração de volume via Afiliados sem ativação derrubou a retenção M1 de **78,6% para 61,9%** (vazamento de **R$ 185,4k** em 6 meses). Um fluxo de *Onboarding Guiado + Cashback condicional de R$ 15 na 2ª transação em 14 dias* recupera **+R$ 56,5k a +R$ 88,9k líquidos por semestre** (~R$ 113k–R$ 178k/ano).
> 2. **Política de Crédito Orientada a Lucro (PD vs. Corte Linear):** Um corte linear ingênuo (`Score >= 650`) derrubaria a inadimplência >=90d de 10,45% para 3,78%, mas cortaria **36,3% dos bons pagadores**, **destruindo R$ 406,2k de lucro**. A política baseada no modelo de PD (**ROC-AUC = 0,844 | KS = 0,539**) corta a inadimplência pela metade (**10,45% → 5,19%**), preserva **86,8% dos clientes lucrativos** e aumenta o lucro líquido da carteira para **R$ 4,15M (+R$ 220,3k vs. atual)**.
> 3. **Realocação Orçamento-Neutra de Marketing:** Reduzir **45% em Afiliados** (`LTV/CAC = 0,42x`, ROI `-58,3%`) e **20% em Meta Ads** (`1,08x`), realocando **R$ 582,0k** para **Google Ads**, **Parceiros Varejo** e **Indicação (MGM)** eleva o lucro líquido atribuído de **R$ 7,29M para R$ 9,38M (+R$ 2,09M)** e o ROI blended de **202,3% para 260,4%** sem gastar 1 real adicional.

![Sumário Executivo NovaPay Brasil](docs/images/04_executive_summary_overview.png)

---

## 1. Contexto do Negócio

A **NovaPay Brasil** opera um ecossistema de conta digital, cartão de crédito, parcelamento no varejo (*BNPL*) e crédito pessoal. Após um ciclo agressivo de crescimento no 1º trimestre de 2026 impulsionado por campanhas de cashback imediato com influenciadores e mídia social paga, a diretoria identificou três sintomas desconexos nos relatórios departamentais:

- **Crescimento:** o topo de funil batia recordes com CPL baixo, mas a base ativa estagnava rapidamente após o 2º mês;
- **Crédito & Cobrança:** a inadimplência acima de 90 dias (`>= 90d`) subiu para **10,45%** da carteira (perda LGD acumulada de **R$ 1,44M**), gerando pressão por um corte linear de score (`>= 650`);
- **Financeiro:** a margem líquida consolidada não acompanhava o aumento de verba de aquisição.

O objetivo deste projeto é responder **onde está o vazamento real de valor** conectando aquisição, retenção e risco de crédito na mesma unidade de análise: **margem líquida ajustada ao risco por cliente**.

---

## 2. Perguntas Respondidas

1. **Retenção & Vazamento de Receita:** Qual safra mensal de clientes cancela mais cedo, quanto custou esse vazamento em margem e qual ação de retenção gera maior retorno líquido?
2. **Crédito & Inadimplência:** Onde a perda por inadimplência (`>= 90d`) se concentra (renda, score, canal, produto) e como reduzir o default sem amputar segmentos lucrativos da carteira?
3. **ROI de Marketing & Atribuição:** Quais canais trazem clientes que pagam o CAC após descontar churn e perdas de crédito, e como realocar a verba entre canais para maximizar lucro líquido?

---

## 3. Arquitetura, Tratamento e Análise

### Estrutura do Repositório

```text
novapay-analytics-portfolio/
├── run_all.py                          # Orquestrador ponta a ponta (reprodutibilidade total)
├── requirements.txt                    # Dependências Python
├── sql/
│   ├── 01_cohort_retention_ltv.sql     # Coortes, hazard churn, ticket e LTV ajustado (CTEs + Window)
│   ├── 02_credit_risk_portfolio.sql    # Inadimplência 90d, matriz produto x canal e políticas SQL
│   └── 03_marketing_roi_attribution.sql# Funil, CAC, payback M0–M12 e ROI líquido
├── src/
│   ├── 01_generate_data.py             # Simulação causal da operação + DuckDB / SQLite
│   ├── 02_run_sql_and_models.py        # Execução SQL + Regressão Logística (PD) + Otimização Mkt
│   └── 03_build_visuals.py             # Gráficos PNG (Matplotlib/Seaborn) + Dashboard HTML (Plotly)
├── dashboard/
│   └── novapay_executive_dashboard.html# Dashboard interativo com 4 abas executivas
├── docs/images/                        # Prints limpos dos gráficos para o README
└── data/processed/                     # Tabelas consolidadas e executive_kpis.json
```

### Modelagem de Dados e Regras Analíticas

A base relacional (`data/novapay.duckdb` e `data/novapay.db`) conecta 5 tabelas: `customers`, `marketing_campaigns`, `subscriptions_monthly_status`, `transactions` e `credit_contracts`.

- **SQL Analítico (`CTEs` e `Window Functions`):** cálculo da retenção por safra (`M0` a `M12`), *hazard churn rate* mensal com `LAG() OVER (...)`, ARPU acumulado com `SUM() OVER (... ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`, ranqueamento de safras via `DENSE_RANK()` e reconciliação de **LTV Transacional** vs. **LTV Ajustado ao Risco de Crédito**.
- **Estatística e Machine Learning (`scikit-learn` / `scipy`):** pipeline com `StandardScaler` + `OneHotEncoder` + `LogisticRegression` (split estratificado 75/25) para estimar a Probabilidade de Default (`PD >= 90d`) e simular aprovação por Valor Esperado (`EV = Margem Esperada × (1 - PD) + (0,25 × Margem - LGD) × PD`).
- **Otimização de Portfólio de Mídia:** modelo de elasticidade côncava (`spend_ratio ^ 0.82` para Search/Parceiros e `0.72` para MGM) para simular realocação **orçamento-neutra** respeitando retornos marginais decrescentes.

---

## 4. Insights e Recomendações Práticas

### Pilar 1 — Vazamento de Receita: Retenção por Coorte, Churn e LTV

![Retenção por Coorte e Vazamento](docs/images/01_cohort_retention_and_leakage.png)

**Diagnóstico:**
- As safras **`2026-02` e `2026-03`** (`2.375` clientes) registraram queda abrupta para **61,9% de retenção no M1** (vs. **78,6%** nas safras baseline) e **43,5% no M3** (vs. **61,9%**).
- O vazamento histórico em 6 meses foi de **R$ 78,05/cliente**, totalizando **R$ 185.368,75** evaporados apenas nessas duas safras.
- A causa raiz está na **falha de ativação (`onboarding_completed`)** concentrada em **Afiliados & Influencers** (apenas **54,6%** completam o onboarding, **77,0%** de churn global e vida média de **2,96 meses**) e **Meta Ads** (**72,5%** onboarding, **59,4%** churn).

| Canal de Aquisição | Clientes | Onboarding (%) | Churn Global (%) | Vida Média (m) | Ticket Médio (R$) | LTV Transacional (R$) | LTV Ajustado ao Risco (R$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Google Ads** | 3.473 | 87,9% | 38,3% | 6,13 | R$ 1.458,41 | R$ 608,80 | **R$ 982,26** |
| **Indicação (MGM)** | 1.789 | 92,4% | 22,6% | 7,34 | R$ 1.238,41 | R$ 552,95 | **R$ 883,63** |
| **Orgânico / SEO** | 2.573 | 86,8% | 31,6% | 6,77 | R$ 1.134,49 | R$ 468,97 | **R$ 762,30** |
| **Parceiros Varejo** | 3.635 | 85,3% | 45,9% | 5,60 | R$ 1.132,88 | R$ 432,45 | **R$ 674,68** |
| **Meta Ads** | 3.232 | 72,5% | 59,4% | 4,31 | R$ 771,39 | R$ 217,08 | **R$ 351,81** |
| **Afiliados & Influencers** | 3.301 | 54,6% | 77,0% | 2,96 | R$ 566,44 | R$ 112,87 | **R$ 104,53** |

**Trecho-chave SQL (`sql/01_cohort_retention_ltv.sql`):**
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

**Recomendação Prática & Impacto:**
Substituir o cashback incondicional de cadastro por **Onboarding Guiado + Cashback Condicional de R$ 15 após a 2ª transação (Pix + Cartão) em até 14 dias** (custo estimado de R$ 18/cliente ativado). Controlando pelo mix de canal, o ganho causal em LTV é de **R$ 139,27/cliente ativado**:
- **Cenário Conservador (35% de ativação dos não-ativados = 466 clientes/semestre):** impacto líquido de **+R$ 56.511,38/semestre** (ROI de **673,7%**).
- **Cenário Otimista (55% = 733 clientes/semestre):** impacto líquido de **+R$ 88.890,22/semestre**.

---

### Pilar 2 — Análise de Crédito, Inadimplência e Risco de Carteira

![Análise de Crédito e Simulador de Políticas](docs/images/02_credit_risk_and_policy_sim.png)

**Diagnóstico:**
- O risco destrutivo está concentrado em **Score < 500** (inadimplência de **44,8%** na faixa até R$ 2.500) e na combinação **Afiliados & Influencers + BNPL/Crédito Pessoal** (inadimplência de **33,9% a 41,3%**, com prejuízo líquido de **-R$ 73,9k** em BNPL).
- Contudo, clientes de **Score Médio-Alto (500–649)** com renda acima de R$ 2.500 em **Cartão de Crédito** e canais de alta intenção geram **R$ 521,2k de lucro líquido positivo**, pois o *spread* ajustado ao risco compensa o default moderado.
- Por isso, um **corte linear (`Score >= 650`) é uma armadilha**: reduz a aprovação para **59,3%** e elimina **36,3% dos clientes lucrativos**, derrubando o lucro total da carteira.

| Cenário de Política de Crédito | Contratos Aprovados | Taxa Aprovação | Bons Pagadores Preservados | Inadimplência >= 90d | Perda LGD (R$) | Lucro Líquido Carteira (R$) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Política Atual (Baseline)** | 11.538 | 100,0% | 100,0% | 10,45% | R$ 1.441.411 | R$ 3.931.811 |
| **2. Corte Linear (`Score >= 650`)** | 6.844 | 59,3% | 63,7% | 3,78% | R$ 541.096 | R$ 3.525.618 *(-10,3%)* |
| **3. Política Segmentada (Regras)** | 9.612 | 83,3% | **87,6%** | 5,85% | R$ 890.906 | R$ 4.048.198 *(+3,0%)* |
| **4. Modelo PD (`EV > R$ 15`)** | 9.461 | 82,0% | **86,8%** | **5,19%** | R$ 917.933 | **R$ 4.152.098 *(+5,6%)*** |

**Métricas do Modelo Estatístico (`LogisticRegression`, teste 25% estratificado):**
- **ROC-AUC:** `0,8438` | **Gini:** `0,6876` | **KS:** `0,5392` | **Brier Score:** `0,0735`

**Recomendação Prática:**
Implementar a **Política Orientada por Modelo PD (`EV > R$ 15`)** (ou, em fase imediata de regras rápidas no motor de crédito, a **Política Segmentada**): bloquear `Score < 500`, restringir `BNPL` e `Crédito Pessoal` para `Score < 620` oriundos de Afiliados/Meta e manter a aprovação de `Cartão de Crédito` com limite inicial calibrado para a faixa `500–649` de renda média/alta. Ganho líquido de **+R$ 220,3k** sobre o baseline (**+R$ 626,5k** sobre o corte linear).

---

### Pilar 3 — ROI de Marketing e Atribuição de Canais

![ROI de Marketing e Realocação de Verba](docs/images/03_marketing_roi_and_reallocation.png)

**Diagnóstico:**
- Ao ligar mídia a **margem líquida pós-perda de crédito**, cai o mito do "lead barato": **Afiliados & Influencers** apresenta CPL de R$ 54,36 e CAC de R$ 250,60, mas seu **LTV Ajustado ao Risco é de apenas R$ 104,53** (**LTV/CAC = 0,42x**, prejuízo líquido de **-R$ 482,2k**).
- **Google Ads** (`4,33x`, payback em 2 meses), **Parceiros Varejo** (`3,87x`, payback em 2 meses), **Indicação (MGM)** (`11,80x`, payback em 1 mês) e **Orgânico / SEO** (`11,42x`, payback em 1 mês) sustentam a rentabilidade da operação.

| Canal | Verba Atual (R$) | Realocação | Verba Proposta (R$) | CAC Atual → Proposto | LTV/CAC Atual | Lucro Líquido Atual → Proposto |
|---|---:|---:|---:|---|---:|---|
| **Google Ads** | R$ 787.160 | **+33,3%** | R$ 1.049.064 | R$ 226,65 → R$ 238,69 | 4,33x | R$ 2,62M → **R$ 3,27M** |
| **Parceiros Varejo** | R$ 633.470 | **+32,2%** | R$ 837.174 | R$ 174,27 → R$ 183,23 | 3,87x | R$ 1,82M → **R$ 2,25M** |
| **Indicação (MGM)** | R$ 133.999 | **+86,9%** | R$ 250.401 | R$ 74,90 → R$ 89,24 | 11,80x | R$ 1,45M → **R$ 2,23M** |
| **Orgânico / SEO** | R$ 171.683 | 0,0% | R$ 171.683 | R$ 66,72 → R$ 66,72 | 11,42x | R$ 1,79M → R$ 1,79M |
| **Meta Ads** | R$ 1.048.782 | **-20,0%** | R$ 839.026 | R$ 324,50 → R$ 320,24 | 1,08x | R$ 88,3k → R$ 82,7k |
| **Afiliados & Influencers** | R$ 827.232 | **-45,0%** | R$ 454.978 | R$ 250,60 → R$ 241,75 | 0,42x | -R$ 482,2k → -R$ 234,6k |
| **Total (Orçamento Neutro)** | **R$ 3.602.326** | **R$ 582,0k movidos** | **R$ 3.602.326** | **R$ 200,10 → R$ 191,16** | — | **R$ 7,29M → R$ 9,38M (+R$ 2,09M)** |

**Recomendação Prática:**
Realocar **R$ 582.011** (redução de 45% em Afiliados mantendo apenas sub-parceiros com score/retenção mínima, e redução de 20% em Meta Ads) para escalar Search de alta intenção, co-branded no checkout de varejo e programa de Indicação (MGM). Mesmo considerando saturação marginal, o **ROI blended sobe de 202,3% para 260,4%** com **+R$ 2,09M de lucro líquido incremental**.

---

## 5. Dashboard Interativo e Reprodutibilidade

Abra o arquivo [`dashboard/novapay_executive_dashboard.html`](dashboard/novapay_executive_dashboard.html) diretamente no navegador para explorar os gráficos interativos divididos em 4 abas (*Visão Executiva*, *Retenção & LTV*, *Crédito & Inadimplência* e *ROI de Marketing*).

Para reproduzir todo o projeto localmente do zero:

```bash
pip install -r requirements.txt
python run_all.py
```
