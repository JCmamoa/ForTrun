"""
Gera gráficos executivos em alta resolução (docs/images/*.png) para o README.md
e constrói o Dashboard Executivo Interativo em HTML/Plotly (dashboard/novapay_executive_dashboard.html).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
IMG_DIR = BASE_DIR / "docs" / "images"
DASH_DIR = BASE_DIR / "dashboard"
IMG_DIR.mkdir(parents=True, exist_ok=True)
DASH_DIR.mkdir(parents=True, exist_ok=True)

# Clean corporate palette
PALETTE = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#E11D48",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "text.parse_math": False,
    }
)


def fmt_brl(val: float, compact: bool = True) -> str:
    if compact:
        if abs(val) >= 1_000_000:
            return f"R$ {val/1_000_000:.2f}M"
        if abs(val) >= 1_000:
            return f"R$ {val/1_000:.1f}k"
    return f"R$ {val:,.0f}".replace(",", ".")


def load_data() -> dict:
    data = {
        "cohort_matrix": pd.read_csv(PROCESSED_DIR / "sql_cohort_retention_matrix.csv"),
        "cohort_leakage": pd.read_csv(PROCESSED_DIR / "sql_cohort_leakage_summary.csv"),
        "channel_ltv": pd.read_csv(PROCESSED_DIR / "sql_channel_ltv_churn.csv"),
        "credit_matrix": pd.read_csv(PROCESSED_DIR / "sql_credit_score_income_matrix.csv"),
        "credit_prod_ch": pd.read_csv(PROCESSED_DIR / "sql_credit_product_channel.csv"),
        "credit_sim": pd.read_csv(PROCESSED_DIR / "credit_policy_simulation.csv"),
        "credit_drivers": pd.read_csv(PROCESSED_DIR / "credit_model_drivers.csv"),
        "mkt_funnel": pd.read_csv(PROCESSED_DIR / "sql_marketing_funnel_roi.csv"),
        "mkt_payback": pd.read_csv(PROCESSED_DIR / "sql_marketing_payback_cohorts.csv"),
        "mkt_realloc": pd.read_csv(PROCESSED_DIR / "marketing_reallocation.csv"),
        "kpis": json.loads((PROCESSED_DIR / "executive_kpis.json").read_text(encoding="utf-8")),
    }
    return data


def make_chart_1_cohort_retention(data: dict) -> None:
    cm = data["cohort_matrix"].copy()
    cm = cm[cm["months_since_signup"] <= 12]
    piv = cm.pivot(index="cohort_month", columns="months_since_signup", values="retention_pct")

    leak = data["cohort_leakage"].copy()
    kpis = data["kpis"]["retention"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.14)

    # Panel 1: Heatmap
    sns.heatmap(
        piv,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        vmin=20,
        vmax=100,
        linewidths=0.5,
        linecolor="#F1F5F9",
        cbar_kws={"label": "Retenção (%)", "shrink": 0.85},
        annot_kws={"size": 8},
        ax=ax1,
    )
    ax1.set_title("Matriz de Retenção por Safra Mensal (M0–M12)", fontsize=12, fontweight="bold", color=PALETTE["navy"], pad=10)
    ax1.set_xlabel("Meses após Cadastro (M0 = Mês de Aquisição)", fontsize=10, color=PALETTE["slate"])
    ax1.set_ylabel("Safra (Coorte)", fontsize=10, color=PALETTE["slate"])

    # Highlight 2026-02 and 2026-03 rows
    cohort_list = list(piv.index)
    for target in ["2026-02", "2026-03"]:
        if target in cohort_list:
            idx = cohort_list.index(target)
            ax1.add_patch(plt.Rectangle((0, idx), piv.shape[1], 1, fill=False, edgecolor=PALETTE["rose"], lw=2.2))

    # Panel 2: M1 & M3 Retention Trend + Callout
    x = np.arange(len(leak))
    ax2.plot(x, leak["retencao_m1_pct"], marker="o", lw=2.4, color=PALETTE["blue"], label="Retenção M1 (%)")
    ax2.plot(x, leak["retencao_m3_pct"], marker="s", lw=2.4, color=PALETTE["teal"], label="Retenção M3 (%)")

    # Highlight critical cohorts
    crit_idx = leak.index[leak["cohort_month"].isin(["2026-02", "2026-03"])].tolist()
    if crit_idx:
        ax2.axvspan(min(crit_idx) - 0.4, max(crit_idx) + 0.4, color=PALETTE["rose"], alpha=0.10, label="Safra Crítica (Push Afiliados)")
        for ci in crit_idx:
            ax2.scatter(ci, leak.loc[ci, "retencao_m1_pct"], color=PALETTE["rose"], s=75, zorder=5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(leak["cohort_month"], rotation=45, ha="right", fontsize=8.5)
    ax2.set_ylim(25, 103)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("Queda Prematura na Safra Q1/2026 & Impacto da Ativação", fontsize=12, fontweight="bold", color=PALETTE["navy"], pad=10)
    ax2.set_ylabel("Taxa de Retenção (%)", fontsize=10, color=PALETTE["slate"])
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Annotation box
    cons_net = kpis["cenario_conservador"]["impacto_liquido_semestral_brl"]
    opt_net = kpis["cenario_otimista"]["impacto_liquido_semestral_brl"]
    note = (
        f"Diagnóstico de Vazamento:\n"
        f"• Safra 2026-02/03: M1 caiu para {kpis['safra_critica_ret_m1_pct']}% (vs {kpis['baseline_ret_m1_pct']}% baseline)\n"
        f"• Vazamento histórico (6m): {fmt_brl(kpis['vazamento_historico_safra_critica_brl'])}\n"
        f"• Ação D+14 (Onboarding + Cashback 2ª tx):\n"
        f"  Ganho líquido semestral: {fmt_brl(cons_net)} a {fmt_brl(opt_net)}"
    )
    ax2.text(
        0.03,
        0.96,
        note,
        transform=ax2.transAxes,
        va="top",
        fontsize=8.2,
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF1F2", edgecolor="#FECDD3", alpha=0.95),
    )

    fig.suptitle(
        "Pilar 1 — Onde Está o Vazamento de Receita: Retenção por Coorte e Churn Precoce",
        fontsize=14.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.95,
    )
    fig.savefig(IMG_DIR / "01_cohort_retention_and_leakage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_chart_2_credit_risk(data: dict) -> None:
    cm = data["credit_matrix"].copy()
    sim = data["credit_sim"].copy()

    score_order = [
        "Alto Risco (300–499)",
        "Médio-Alto (500–649)",
        "Médio-Baixo (650–749)",
        "Baixo Risco (750–950)",
    ]
    income_order = [
        "Até R$ 2.500",
        "R$ 2.501–5.000",
        "R$ 5.001–10.000",
        "Acima de R$ 10.000",
    ]

    piv_def = cm.pivot(index="score_band", columns="income_bracket", values="taxa_inadimplencia_90d_pct").reindex(index=score_order, columns=income_order)
    piv_prof = cm.pivot(index="score_band", columns="income_bracket", values="lucro_liquido_brl").reindex(index=score_order, columns=income_order)

    annot_labels = piv_def.copy().astype(str)
    for r in piv_def.index:
        for c in piv_def.columns:
            d = piv_def.loc[r, c]
            p = piv_prof.loc[r, c]
            annot_labels.loc[r, c] = f"{d:.1f}%\n({fmt_brl(p)})"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14)

    sns.heatmap(
        piv_def,
        annot=annot_labels,
        fmt="",
        cmap="RdYlGn_r",
        vmin=2,
        vmax=38,
        linewidths=0.8,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Inadimplência >= 90d (%)", "shrink": 0.85},
        annot_kws={"size": 8.2},
        ax=ax1,
    )
    ax1.set_title("Inadimplência 90d (%) e Lucro Líquido por Score x Renda", fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=10)
    ax1.set_xlabel("Faixa de Renda", fontsize=10, color=PALETTE["slate"])
    ax1.set_ylabel("Faixa de Score", fontsize=10, color=PALETTE["slate"])
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=18, ha="right", fontsize=8.5)

    # Panel 2: Scenario Tradeoff (Default Rate vs Net Profit, bubble = Profitable Clients Retained)
    colors = [PALETTE["muted"], PALETTE["amber"], PALETTE["teal"], PALETTE["blue"]]
    short_names = [
        "1. Atual\n(Baseline)",
        "2. Corte Linear\n(Score >= 650)",
        "3. Política\nSegmentada",
        "4. Modelo PD\n(EV > R$ 15)",
    ]
    x_def = sim["inadimplencia_90d_pct"].values
    y_prof = sim["lucro_liquido_carteira_brl"].values / 1_000_000.0
    retained = sim["clientes_lucrativos_preservados_pct"].values

    bars = ax2.bar(short_names, y_prof, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.6)
    ax2.set_ylabel("Lucro Líquido da Carteira (R$ Milhões)", fontsize=10, color=PALETTE["slate"])
    ax2.set_ylim(0, max(y_prof) * 1.32)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax2.spines[["top"]].set_visible(False)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(short_names, x_def, color=PALETTE["rose"], marker="D", lw=2.3, markersize=7, label="Inadimplência >= 90d (%)")
    ax2_twin.set_ylabel("Inadimplência >= 90d (%)", fontsize=10, color=PALETTE["rose"])
    ax2_twin.set_ylim(0, max(x_def) * 1.18)
    ax2_twin.spines[["top"]].set_visible(False)

    for idx, bar in enumerate(bars):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"R$ {y_prof[idx]:.2f}M\n({retained[idx]:.0f}% lucrativos)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        offset_y = -15 if idx == 0 else 9
        ax2_twin.annotate(
            f"{x_def[idx]:.1f}%",
            (idx, x_def[idx]),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["rose"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
        )

    ax2.set_title("Simulação de Políticas de Crédito: Lucro vs. Inadimplência", fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=10)

    auc = data["kpis"]["credit"]["roc_auc_test"]
    ks = data["kpis"]["credit"]["ks_test"]
    fig.suptitle(
        f"Pilar 2 — Risco de Crédito: Como Reduzir Inadimplência Sem Cortar Clientes Lucrativos (Modelo PD: AUC={auc:.3f} | KS={ks:.3f})",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.95,
    )
    fig.savefig(IMG_DIR / "02_credit_risk_and_policy_sim.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_chart_3_marketing_roi(data: dict) -> None:
    mkt = data["mkt_funnel"].copy().sort_values("ratio_ltv_cac", ascending=True)
    realloc = data["mkt_realloc"].copy()
    mkt_kpi = data["kpis"]["marketing"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.30, top=0.84, bottom=0.14)

    # Panel 1: CAC vs Transactional LTV vs Risk-Adjusted Net LTV
    y = np.arange(len(mkt))
    h = 0.26
    ax1.barh(y + h, mkt["cac_brl"], height=h, color=PALETTE["rose"], alpha=0.88, label="CAC (Custo de Aquisição)")
    ax1.barh(y, mkt["ltv_transacional_brl"], height=h, color=PALETTE["blue"], alpha=0.85, label="LTV Transacional")
    ax1.barh(y - h, mkt["ltv_ajustado_risco_brl"], height=h, color=PALETTE["emerald"], alpha=0.90, label="LTV Ajustado ao Risco de Crédito")

    for i, r in enumerate(mkt.itertuples(index=False)):
        ax1.text(
            max(r.cac_brl, r.ltv_ajustado_risco_brl, r.ltv_transacional_brl) + 18,
            i,
            f"LTV/CAC: {r.ratio_ltv_cac:.2f}x",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["navy"] if r.ratio_ltv_cac >= 1.5 else PALETTE["rose"],
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(mkt["acquisition_channel"], fontsize=9.5, color=PALETTE["navy"])
    ax1.set_xlim(0, max(mkt["ltv_ajustado_risco_brl"].max(), mkt["cac_brl"].max()) * 1.26)
    ax1.set_xlabel("Valor por Cliente (R$)", fontsize=10, color=PALETTE["slate"])
    ax1.grid(axis="x", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title("CAC vs. LTV Transacional vs. LTV Ajustado ao Risco", fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=10)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel 2: Budget Reallocation Impact (Current vs Proposed Net Profit by Channel)
    realloc = realloc.sort_values("lucro_liquido_proposto_brl", ascending=True)
    y2 = np.arange(len(realloc))
    h2 = 0.35
    ax2.barh(y2 - h2 / 2, realloc["lucro_liquido_atual_brl"] / 1000.0, height=h2, color=PALETTE["muted"], alpha=0.75, label="Lucro Líquido Atual (R$ mil)")
    ax2.barh(y2 + h2 / 2, realloc["lucro_liquido_proposto_brl"] / 1000.0, height=h2, color=PALETTE["teal"], alpha=0.92, label="Lucro Líquido Pós-Realocação (R$ mil)")
    ax2.axvline(0, color=PALETTE["navy"], lw=1.0)

    for i, r in enumerate(realloc.itertuples(index=False)):
        delta_tag = f"{r.delta_verba_pct:+.0f}% verba" if r.delta_verba_pct != 0 else "0% verba"
        pos_x = max(r.lucro_liquido_atual_brl, r.lucro_liquido_proposto_brl, 0) / 1000.0 + 35
        ax2.text(pos_x, i, delta_tag, va="center", fontsize=8.2, color=PALETTE["slate"])

    ax2.set_yticks(y2)
    ax2.set_yticklabels(realloc["acquisition_channel"], fontsize=9.5, color=PALETTE["navy"])
    ax2.set_ylim(-0.65, len(realloc) + 1.05)
    ax2.set_xlim(
        min(realloc["lucro_liquido_atual_brl"].min(), -200_000) / 1000.0 * 1.25,
        realloc["lucro_liquido_proposto_brl"].max() / 1000.0 * 1.28,
    )
    ax2.set_xlabel("Lucro Líquido Atribuído ao Canal (R$ Milhares)", fontsize=10, color=PALETTE["slate"])
    ax2.grid(axis="x", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("Simulação Orçamento-Neutra: Realocação de Verba", fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=10)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True)

    note = (
        f"Realocação de {fmt_brl(mkt_kpi['verba_realocada_brl'])} (Afiliados -45%, Meta -20%) → Search/Parceiros/MGM:\n"
        f"• Lucro Líquido Mkt: {fmt_brl(mkt_kpi['lucro_liquido_mkt_atual_brl'])} → {fmt_brl(mkt_kpi['lucro_liquido_mkt_proposto_brl'])} "
        f"(+{fmt_brl(mkt_kpi['ganho_liquido_incremental_brl'])})\n"
        f"• ROI Blended: {mkt_kpi['roi_blended_atual_pct']}% → {mkt_kpi['roi_blended_proposto_pct']}% (orçamento neutro)"
    )
    ax2.text(
        0.02,
        0.97,
        note,
        transform=ax2.transAxes,
        va="top",
        fontsize=8.0,
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#ECFDF5", edgecolor="#A7F3D0", alpha=0.96),
    )

    fig.suptitle(
        "Pilar 3 — ROI de Marketing & Atribuição: Verba Ligada a Margem Líquida e Risco",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.95,
    )
    fig.savefig(IMG_DIR / "03_marketing_roi_and_reallocation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_chart_4_executive_summary(data: dict) -> None:
    """Gera um card-resumo executivo visual 2x2 consolidando os 3 pilares."""
    kpis = data["kpis"]
    ret = kpis["retention"]
    cred_s = {s["cenario"]: s for s in kpis["credit"]["scenarios"]}
    base_c = cred_s["1. Política Atual (Baseline)"]
    seg_c = cred_s["3. Política Segmentada (Regras)"]
    pd_c = cred_s["4. Política Otimizada por Modelo PD (EV > R$ 15)"]
    mkt = kpis["marketing"]

    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.axis("off")

    cards = [
        {
            "x": 0.02, "y": 0.52, "w": 0.46, "h": 0.40,
            "color": "#FFF1F2", "edge": PALETTE["rose"],
            "title": "1. Vazamento de Receita & Retenção",
            "lines": [
                f"Safra crítica 2026-02/03 perdeu {ret['baseline_ret_m1_pct'] - ret['safra_critica_ret_m1_pct']:.1f} p.p. já no Mês 1",
                f"Vazamento histórico estimado (6m): {fmt_brl(ret['vazamento_historico_safra_critica_brl'])}",
                f"Ação: Onboarding Guiado + Gatilho D+14 (2ª transação)",
                f"Ganho líquido projetado/semestre: +{fmt_brl(ret['cenario_conservador']['impacto_liquido_semestral_brl'])} a +{fmt_brl(ret['cenario_otimista']['impacto_liquido_semestral_brl'])}",
            ],
        },
        {
            "x": 0.52, "y": 0.52, "w": 0.46, "h": 0.40,
            "color": "#EFF6FF", "edge": PALETTE["blue"],
            "title": "2. Crédito, Inadimplência & Risco",
            "lines": [
                f"Inadimplência >= 90d atual: {base_c['inadimplencia_90d_pct']}% | Perda LGD: {fmt_brl(base_c['perda_lgd_brl'])}",
                f"Corte linear (Score>=650) derrubaria aprovação para {cred_s['2. Corte Linear (Score >= 650)']['taxa_aprovacao_pct']}%",
                f"Política Modelo PD (AUC={kpis['credit']['roc_auc_test']:.3f}): reduz 90d para {pd_c['inadimplencia_90d_pct']}%",
                f"Lucro da carteira sobe de {fmt_brl(base_c['lucro_liquido_carteira_brl'])} → {fmt_brl(pd_c['lucro_liquido_carteira_brl'])}",
            ],
        },
        {
            "x": 0.02, "y": 0.05, "w": 0.46, "h": 0.40,
            "color": "#ECFDF5", "edge": PALETTE["teal"],
            "title": "3. ROI de Marketing & Atribuição",
            "lines": [
                "Afiliados & Meta têm CPL baixo, mas destroem margem pós-risco",
                f"Realocação orçamento-neutra de {fmt_brl(mkt['verba_realocada_brl'])} para Search/Parceiros/MGM",
                f"ROI blended sobe de {mkt['roi_blended_atual_pct']}% → {mkt['roi_blended_proposto_pct']}% sem gastar 1 real a mais",
                f"Ganho líquido incremental atribuído: +{fmt_brl(mkt['ganho_liquido_incremental_brl'])}",
            ],
        },
        {
            "x": 0.52, "y": 0.05, "w": 0.46, "h": 0.40,
            "color": "#F8FAFC", "edge": PALETTE["navy"],
            "title": "4. Impacto Executivo Combinado",
            "lines": [
                f"• +Retenção (12m anualizado): ~+{fmt_brl(ret['cenario_conservador']['impacto_liquido_semestral_brl'] * 2)}",
                f"• +Margem de Crédito (Modelo PD vs Atual): +{fmt_brl(pd_c['lucro_liquido_carteira_brl'] - base_c['lucro_liquido_carteira_brl'])}",
                f"• +Eficiência de Marketing (Realocação): +{fmt_brl(mkt['ganho_liquido_incremental_brl'])}",
                f"• Política Segmentada alternativa preserva {seg_c['clientes_lucrativos_preservados_pct']}% dos bons pagadores",
            ],
        },
    ]

    for c in cards:
        rect = plt.Rectangle((c["x"], c["y"]), c["w"], c["h"], facecolor=c["color"], edgecolor=c["edge"], lw=2.0, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(c["x"] + 0.02, c["y"] + c["h"] - 0.06, c["title"], transform=ax.transAxes, fontsize=12, fontweight="bold", color=PALETTE["navy"])
        for i, line in enumerate(c["lines"]):
            ax.text(c["x"] + 0.02, c["y"] + c["h"] - 0.14 - i * 0.065, line, transform=ax.transAxes, fontsize=9.6, color=PALETTE["slate"])

    ax.text(0.5, 0.97, "NovaPay Brasil — Sumário Executivo de Decisões & Impacto Financeiro", ha="center", va="top", transform=ax.transAxes, fontsize=15, fontweight="bold", color=PALETTE["navy"])
    fig.savefig(IMG_DIR / "04_executive_summary_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_interactive_html_dashboard(data: dict) -> None:
    """Constrói dashboard interativo HTML único com Plotly e abas para os 3 pilares."""
    kpis = data["kpis"]
    cm = data["cohort_matrix"]
    cm = cm[cm["months_since_signup"] <= 12]
    piv = cm.pivot(index="cohort_month", columns="months_since_signup", values="retention_pct")

    channel_ltv = data["channel_ltv"]
    credit_sim = data["credit_sim"]
    credit_prod_ch = data["credit_prod_ch"]
    mkt = data["mkt_funnel"]
    mkt_payback = data["mkt_payback"]
    realloc = data["mkt_realloc"]

    # 1. Cohort Heatmap Figure
    fig_cohort = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=[f"M{c}" for c in piv.columns],
            y=list(piv.index),
            colorscale="YlGnBu",
            text=np.round(piv.values, 1),
            texttemplate="%{text}%",
            hovertemplate="Safra: %{y}<br>Mês: %{x}<br>Retenção: %{z:.1f}%<extra></extra>",
        )
    )
    fig_cohort.update_layout(
        title="Matriz de Retenção Mensal por Coorte (%)",
        height=470,
        margin=dict(l=70, r=20, t=50, b=40),
        template="plotly_white",
    )

    # 2. Channel LTV vs Churn
    fig_ltv = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ltv.add_trace(
        go.Bar(
            x=channel_ltv["acquisition_channel"],
            y=channel_ltv["ltv_transacional_brl"],
            name="LTV Transacional (R$)",
            marker_color="#2563EB",
        ),
        secondary_y=False,
    )
    fig_ltv.add_trace(
        go.Bar(
            x=channel_ltv["acquisition_channel"],
            y=channel_ltv["ltv_ajustado_risco_brl"],
            name="LTV Ajustado ao Risco (R$)",
            marker_color="#10B981",
        ),
        secondary_y=False,
    )
    fig_ltv.add_trace(
        go.Scatter(
            x=channel_ltv["acquisition_channel"],
            y=channel_ltv["churn_rate_global_pct"],
            name="Churn Global (%)",
            mode="lines+markers",
            line=dict(color="#E11D48", width=3),
        ),
        secondary_y=True,
    )
    fig_ltv.update_layout(
        title="LTV Bruto vs. LTV Pós-Risco e Churn Rate por Canal",
        barmode="group",
        height=440,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.22),
    )

    # 3. Credit Policy Simulation
    fig_cred = make_subplots(specs=[[{"secondary_y": True}]])
    fig_cred.add_trace(
        go.Bar(
            x=credit_sim["cenario"],
            y=credit_sim["lucro_liquido_carteira_brl"],
            name="Lucro Líquido Carteira (R$)",
            marker_color=["#64748B", "#F59E0B", "#0D9488", "#2563EB"],
        ),
        secondary_y=False,
    )
    fig_cred.add_trace(
        go.Scatter(
            x=credit_sim["cenario"],
            y=credit_sim["inadimplencia_90d_pct"],
            name="Inadimplência >= 90d (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in credit_sim["inadimplencia_90d_pct"]],
            textposition="top center",
            line=dict(color="#E11D48", width=3),
        ),
        secondary_y=True,
    )
    fig_cred.update_layout(
        title="Simulação de Políticas de Crédito: Lucro Líquido vs. Inadimplência (>=90d)",
        height=440,
        template="plotly_white",
        legend=dict(orientation="h", y=-0.22),
    )

    # 4. Product x Channel Risk-Return Scatter
    fig_prod = go.Figure(
        data=go.Scatter(
            x=credit_prod_ch["inadimplencia_90d_pct"],
            y=credit_prod_ch["lucro_liquido_brl"],
            mode="markers+text",
            text=credit_prod_ch["product_type"] + " | " + credit_prod_ch["acquisition_channel"],
            textposition="top center",
            marker=dict(
                size=np.clip(credit_prod_ch["contratos"] / 35, 10, 48),
                color=credit_prod_ch["lucro_liquido_brl"],
                colorscale="RdYlGn",
                showscale=True,
                line=dict(width=1, color="#1E293B"),
            ),
            hovertemplate="%{text}<br>Inadimplência 90d: %{x:.1f}%<br>Lucro Líquido: R$ %{y:,.0f}<extra></extra>",
        )
    )
    fig_prod.add_hline(y=0, line_dash="dash", line_color="#E11D48")
    fig_prod.update_layout(
        title="Matriz Produto x Canal: Inadimplência vs. Lucro Líquido",
        xaxis_title="Inadimplência >= 90d (%)",
        yaxis_title="Lucro Líquido (R$)",
        height=470,
        template="plotly_white",
    )

    # 5. Marketing CAC vs LTV & Reallocation
    fig_mkt = go.Figure()
    fig_mkt.add_trace(go.Bar(x=mkt["acquisition_channel"], y=mkt["cac_brl"], name="CAC (R$)", marker_color="#E11D48"))
    fig_mkt.add_trace(go.Bar(x=mkt["acquisition_channel"], y=mkt["ltv_ajustado_risco_brl"], name="LTV Ajustado ao Risco (R$)", marker_color="#10B981"))
    fig_mkt.update_layout(
        title="CAC vs. LTV Ajustado ao Risco por Canal",
        barmode="group",
        height=430,
        template="plotly_white",
    )

    # 6. Cumulative Payback Curves
    fig_pay = go.Figure()
    for r in mkt_payback.itertuples(index=False):
        fig_pay.add_trace(
            go.Scatter(
                x=["M0", "M3", "M6", "M12"],
                y=[r.ltv_m0_brl, r.ltv_m3_brl, r.ltv_m6_brl, r.ltv_m12_brl],
                mode="lines+markers",
                name=f"{r.acquisition_channel} (CAC R$ {r.cac_brl:.0f})",
            )
        )
    fig_pay.update_layout(
        title="Curva de Retorno Acumulado por Cliente (Safras Maduras M0–M12)",
        yaxis_title="Margem Acumulada / Cliente (R$)",
        height=430,
        template="plotly_white",
    )

    # 7. Marketing Reallocation
    fig_realloc = go.Figure()
    fig_realloc.add_trace(go.Bar(x=realloc["acquisition_channel"], y=realloc["lucro_liquido_atual_brl"], name="Lucro Líquido Atual (R$)", marker_color="#94A3B8"))
    fig_realloc.add_trace(go.Bar(x=realloc["acquisition_channel"], y=realloc["lucro_liquido_proposto_brl"], name="Lucro Líquido Pós-Realocação (R$)", marker_color="#0D9488"))
    fig_realloc.update_layout(
        title="Impacto da Realocação Orçamento-Neutra no Lucro Líquido por Canal",
        barmode="group",
        height=430,
        template="plotly_white",
    )

    cred_base = kpis["credit"]["scenarios"][0]
    cred_pd = kpis["credit"]["scenarios"][3]
    ret = kpis["retention"]
    mkt_k = kpis["marketing"]

    html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NovaPay Brasil — Dashboard Executivo de Receita, Crédito & Marketing</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #F1F5F9; color: #0F172A; }}
    header {{ background: #0F172A; color: #FFFFFF; padding: 20px 32px; display: flex; justify-content: space-between; align-items: center; }}
    header h1 {{ margin: 0; font-size: 20px; }}
    header p {{ margin: 4px 0 0; color: #94A3B8; font-size: 13px; }}
    .tabs {{ display: flex; gap: 8px; padding: 14px 32px; background: #FFFFFF; border-bottom: 1px solid #E2E8F0; flex-wrap: wrap; }}
    .tab-btn {{ padding: 9px 18px; border: 1px solid #CBD5E1; border-radius: 8px; background: #F8FAFC; cursor: pointer; font-weight: 600; font-size: 13px; color: #334155; }}
    .tab-btn.active {{ background: #2563EB; color: #FFFFFF; border-color: #2563EB; }}
    .container {{ max-width: 1360px; margin: 24px auto; padding: 0 24px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .kpi-card {{ background: #FFFFFF; border-radius: 12px; padding: 18px 20px; border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }}
    .kpi-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 700; }}
    .kpi-value {{ font-size: 26px; font-weight: 800; margin: 6px 0; color: #0F172A; }}
    .kpi-sub {{ font-size: 12.5px; color: #475569; }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .chart-card {{ background: #FFFFFF; border-radius: 12px; padding: 18px; border: 1px solid #E2E8F0; margin-bottom: 20px; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
    @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    .insight-box {{ background: #EFF6FF; border-left: 4px solid #2563EB; padding: 14px 18px; border-radius: 8px; margin-bottom: 20px; font-size: 14px; line-height: 1.5; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>NovaPay Brasil — Painel Executivo Integrado</h1>
      <p>Vazamento de Receita (Coortes & LTV) • Risco de Crédito & Inadimplência • ROI & Atribuição de Marketing</p>
    </div>
    <div style="font-size:12px; color:#CBD5E1;">Base: 17.999 clientes • 18 meses (2025-07 a 2026-12)</div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('tab-exec', this)">Visão Executiva</button>
    <button class="tab-btn" onclick="showTab('tab-ret', this)">1. Retenção, Churn & LTV</button>
    <button class="tab-btn" onclick="showTab('tab-cred', this)">2. Crédito & Inadimplência</button>
    <button class="tab-btn" onclick="showTab('tab-mkt', this)">3. ROI de Marketing</button>
  </div>

  <div class="container">
    <div id="tab-exec" class="panel active">
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Vazamento Safra 2026-02/03</div>
          <div class="kpi-value" style="color:#E11D48;">{fmt_brl(ret['vazamento_historico_safra_critica_brl'])}</div>
          <div class="kpi-sub">M1 caiu para {ret['safra_critica_ret_m1_pct']}% (vs {ret['baseline_ret_m1_pct']}% baseline)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Ação Retenção D+14 (6m)</div>
          <div class="kpi-value" style="color:#0D9488;">+{fmt_brl(ret['cenario_conservador']['impacto_liquido_semestral_brl'])}</div>
          <div class="kpi-sub">Cenário conservador (ROI {ret['cenario_conservador']['roi_acao_pct']}%)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Inadimplência 90d (Modelo PD)</div>
          <div class="kpi-value" style="color:#2563EB;">{cred_base['inadimplencia_90d_pct']}% → {cred_pd['inadimplencia_90d_pct']}%</div>
          <div class="kpi-sub">Lucro carteira: +{fmt_brl(cred_pd['lucro_liquido_carteira_brl'] - cred_base['lucro_liquido_carteira_brl'])}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Realocação de Marketing</div>
          <div class="kpi-value" style="color:#10B981;">+{fmt_brl(mkt_k['ganho_liquido_incremental_brl'])}</div>
          <div class="kpi-sub">ROI blended: {mkt_k['roi_blended_atual_pct']}% → {mkt_k['roi_blended_proposto_pct']}% (orçamento neutro)</div>
        </div>
      </div>

      <div class="insight-box">
        <strong>Síntese Executiva:</strong> O crescimento de volume via <em>Afiliados & Influencers</em> e <em>Meta Ads</em> no Q1/2026 inflou o topo de funil com CPL baixo, mas gerou um triplo impacto negativo: (1) queda severa de retenção já no Mês 1, (2) concentração de inadimplência >= 90d em BNPL/Crédito Pessoal, e (3) ROI negativo após perdas de crédito. As três recomendações deste estudo geram impacto combinado de múltiplos milhões sem aumento de orçamento de mídia.
      </div>

      <div class="two-col">
        <div class="chart-card"><div id="exec_cred"></div></div>
        <div class="chart-card"><div id="exec_realloc"></div></div>
      </div>
    </div>

    <div id="tab-ret" class="panel">
      <div class="insight-box">
        <strong>Pergunta respondida:</strong> Qual safra cancela mais cedo e quanto recuperar? A safra <strong>2026-02/03</strong> perdeu quase 20 p.p. de retenção no M1 devido ao onboarding incompleto ({ret['margem_6m_onboarding_sim_brl']:.0f} vs {ret['margem_6m_onboarding_nao_brl']:.0f} de margem em 6m).
      </div>
      <div class="chart-card"><div id="chart_cohort"></div></div>
      <div class="chart-card"><div id="chart_ltv"></div></div>
    </div>

    <div id="tab-cred" class="panel">
      <div class="insight-box">
        <strong>Pergunta respondida:</strong> Como cortar inadimplência sem perder bons pagadores? Um corte linear (<code>Score >= 650</code>) elimina {100 - kpis['credit']['scenarios'][1]['clientes_lucrativos_preservados_pct']:.1f}% dos clientes lucrativos. O modelo de PD (AUC={kpis['credit']['roc_auc_test']:.3f}, KS={kpis['credit']['ks_test']:.3f}) maximiza o lucro da carteira.
      </div>
      <div class="chart-card"><div id="chart_cred_sim"></div></div>
      <div class="chart-card"><div id="chart_prod_scatter"></div></div>
    </div>

    <div id="tab-mkt" class="panel">
      <div class="insight-box">
        <strong>Pergunta respondida:</strong> Onde realocar a verba de mídia? Cortar 45% de Afiliados e 20% de Meta Ads e realocar em Google Ads, Parceiros e MGM eleva o ROI líquido de {mkt_k['roi_blended_atual_pct']}% para {mkt_k['roi_blended_proposto_pct']}% com o mesmo orçamento total.
      </div>
      <div class="two-col">
        <div class="chart-card"><div id="chart_mkt_cac"></div></div>
        <div class="chart-card"><div id="chart_mkt_payback"></div></div>
      </div>
      <div class="chart-card"><div id="chart_mkt_realloc"></div></div>
    </div>
  </div>

  <script>
    const figCohort = {fig_cohort.to_json()};
    const figLtv = {fig_ltv.to_json()};
    const figCred = {fig_cred.to_json()};
    const figProd = {fig_prod.to_json()};
    const figMkt = {fig_mkt.to_json()};
    const figPay = {fig_pay.to_json()};
    const figRealloc = {fig_realloc.to_json()};

    Plotly.newPlot('exec_cred', figCred.data, figCred.layout, {{responsive: true}});
    Plotly.newPlot('exec_realloc', figRealloc.data, figRealloc.layout, {{responsive: true}});
    Plotly.newPlot('chart_cohort', figCohort.data, figCohort.layout, {{responsive: true}});
    Plotly.newPlot('chart_ltv', figLtv.data, figLtv.layout, {{responsive: true}});
    Plotly.newPlot('chart_cred_sim', figCred.data, figCred.layout, {{responsive: true}});
    Plotly.newPlot('chart_prod_scatter', figProd.data, figProd.layout, {{responsive: true}});
    Plotly.newPlot('chart_mkt_cac', figMkt.data, figMkt.layout, {{responsive: true}});
    Plotly.newPlot('chart_mkt_payback', figPay.data, figPay.layout, {{responsive: true}});
    Plotly.newPlot('chart_mkt_realloc', figRealloc.data, figRealloc.layout, {{responsive: true}});

    function showTab(tabId, btn) {{
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(tabId).classList.add('active');
      btn.classList.add('active');
      window.dispatchEvent(new Event('resize'));
    }}
  </script>
</body>
</html>"""

    (DASH_DIR / "novapay_executive_dashboard.html").write_text(html_content, encoding="utf-8")


def main() -> None:
    print("[1/5] Carregando tabelas processadas...")
    data = load_data()

    print("[2/5] Gerando Gráfico 1 (Coortes & Vazamento de Receita)...")
    make_chart_1_cohort_retention(data)

    print("[3/5] Gerando Gráfico 2 (Risco de Crédito & Simulador de Políticas)...")
    make_chart_2_credit_risk(data)

    print("[4/5] Gerando Gráfico 3 (ROI de Marketing & Realocação)...")
    make_chart_3_marketing_roi(data)

    print("[5/5] Gerando Gráfico 4 (Sumário Executivo) e Dashboard HTML...")
    make_chart_4_executive_summary(data)
    build_interactive_html_dashboard(data)
    print("Gráficos salvos em docs/images/ e dashboard em dashboard/novapay_executive_dashboard.html")


if __name__ == "__main__":
    main()
