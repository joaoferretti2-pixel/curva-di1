"""
Dashboard Interativo e em Tempo Real da Curva de Juros DI1 (B3)
==============================================================
Desenvolvido com Streamlit e Plotly.
Inclui atualização automática, filtros de liquidez, 5 modelos de interpolação
(incluindo Nelson-Siegel-Svensson padrão ANBIMA), comparação histórica de curvas,
precificação implícita do COPOM, evolução intradia, e calculadora com PU/DV01/Forward.

Para executar:
    streamlit run app.py
"""

import datetime as dt
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyield as yd
import streamlit as st

from di_curve import DICurve, calculate_pu_and_dv01

# Configuração da página
st.set_page_config(
    page_title="Curva DI1 Futuros B3 | Monitor Quantitativo",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilização CSS complementar ao tema dark nativo (.streamlit/config.toml)
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 14px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.25);
    }
    .metric-card-secondary {
        background-color: #12171e;
        border: 1px solid #262c36;
        border-radius: 8px;
        padding: 10px 12px;
        text-align: center;
    }
    .metric-card .title, .metric-card-secondary .title {
        font-size: 0.78rem;
        color: #8b949e;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .metric-card .value {
        font-size: 1.5rem;
        color: #58a6ff;
        font-weight: 700;
        margin: 4px 0;
    }
    .metric-card-secondary .value {
        font-size: 1.2rem;
        color: #e6edf3;
        font-weight: 700;
        margin: 3px 0;
    }
    .metric-card .delta, .metric-card-secondary .delta {
        font-size: 0.8rem;
        font-weight: 600;
    }
    .delta-green { color: #3fb950; }
    .delta-red { color: #f85149; }
    .delta-neutral { color: #8b949e; }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 6px;
    }
    .pill-open {
        background-color: rgba(63, 185, 80, 0.15);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.4);
    }
    .pill-closed {
        background-color: rgba(210, 153, 34, 0.15);
        color: #d29922;
        border: 1px solid rgba(210, 153, 34, 0.4);
    }
    .pill-live {
        background-color: rgba(88, 166, 255, 0.15);
        color: #58a6ff;
        border: 1px solid rgba(88, 166, 255, 0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10, show_spinner=False)
def load_market_curve() -> DICurve:
    """Carrega os dados de mercado ao vivo (ou último ajuste oficial fora de pregão)."""
    return DICurve.fetch_market_data()


@st.cache_data(ttl=3600, show_spinner=False)
def load_historical_curve(target_date_iso: str) -> Optional[DICurve]:
    """Carrega curva histórica oficial B3 (cache de 1h para navegação instantânea)."""
    target_date = dt.date.fromisoformat(target_date_iso)
    return DICurve.fetch_historical_curve(target_date)


@st.cache_data(ttl=300, show_spinner=False)
def load_copom_pricing_cached(ref_date_iso: str, du_tuple: tuple, rate_tuple: tuple, selic_over: float) -> pd.DataFrame:
    """Wrapper com cache leve para cálculo da precificação implícita do COPOM."""
    ref_date = dt.date.fromisoformat(ref_date_iso)
    df_min = pd.DataFrame(
        {
            "ticker": ["DI Over"] + [f"V{i}" for i in range(1, len(du_tuple))],
            "vencimento": [ref_date] * len(du_tuple),
            "du": list(du_tuple),
            "taxa": list(rate_tuple),
            "preco_ajuste_anterior": [np.nan] * len(du_tuple),
        }
    )
    tmp_curve = DICurve(
        reference_date=ref_date,
        vertices=df_min,
        selic_over=selic_over,
        timestamp=dt.datetime.now(),
    )
    return tmp_curve.calculate_copom_pricing(max_meetings=8)


def _spread_color_class(spread_bps: float, rates_up_is_red: bool) -> str:
    if abs(spread_bps) < 0.05:
        return "delta-neutral"
    if spread_bps > 0:
        return "delta-red" if rates_up_is_red else "delta-green"
    return "delta-green" if rates_up_is_red else "delta-red"


def _spread_bar_color(spread_bps: float, rates_up_is_red: bool) -> str:
    if spread_bps >= 0:
        return "#f85149" if rates_up_is_red else "#3fb950"
    return "#3fb950" if rates_up_is_red else "#f85149"


def _record_intraday_snapshot(curve: DICurve) -> None:
    """Armazena histórico intradia na sessão atual para acompanhar a evolução de contratos."""
    if "intraday_history" not in st.session_state:
        st.session_state["intraday_history"] = []

    history = st.session_state["intraday_history"]
    ts_str = curve.timestamp.strftime("%H:%M:%S")
    if history and history[-1]["hora"] == ts_str:
        return

    snap = {"hora": ts_str, "timestamp": curve.timestamp}
    for _, row in curve.vertices.iterrows():
        snap[str(row["ticker"])] = float(row["taxa"])

    history.append(snap)
    if len(history) > 300:
        st.session_state["intraday_history"] = history[-300:]


# ==============================================================================
# Sidebar — Controles e Configurações
# ==============================================================================
st.sidebar.title("📈 Curva DI1 (B3)")

refresh_sec = st.sidebar.selectbox(
    "Intervalo de Auto-Refresh",
    options=[10, 15, 30, 60, 0],
    index=1,
    format_func=lambda x: f"{x} segundos" if x > 0 else "Pausado (Manual)",
)

if st.sidebar.button("🔄 Atualizar Cotações Agora", width="stretch"):
    load_market_curve.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Filtros de Liquidez")
only_traded_today = st.sidebar.checkbox("Apenas contratos com negócios hoje", value=False)
only_january = st.sidebar.checkbox("Apenas vencimentos de Janeiro (DI1F)", value=False)
min_volume = st.sidebar.number_input("Volume mínimo (contratos)", min_value=0, max_value=500000, value=0, step=100)

st.sidebar.markdown("---")
st.sidebar.subheader("Modelos de Interpolação")
show_flat_fwd = st.sidebar.checkbox("Flat-Forward (Oficial B3)", value=True)
show_nss = st.sidebar.checkbox("Nelson-Siegel-Svensson (ANBIMA)", value=True)
show_pchip = st.sidebar.checkbox("Monotone Spline (PCHIP)", value=False)
show_spline = st.sidebar.checkbox("Cubic Spline Natural", value=False)
show_nelson = st.sidebar.checkbox("Nelson-Siegel (NS)", value=False)
show_forward = st.sidebar.checkbox("Curva Forward 1M (21 DU)", value=False)
show_d1 = st.sidebar.checkbox("Ajuste Anterior (D-1)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Comparação Histórica")
hist_mode = st.sidebar.selectbox(
    "Sobrepor curva histórica:",
    options=[
        "Nenhuma",
        "1 Semana Atrás (5 DU)",
        "1 Mês Atrás (21 DU)",
        "3 Meses Atrás (63 DU)",
        "Data Personalizada",
    ],
    index=0,
)
custom_hist_date: Optional[dt.date] = None
if hist_mode == "Data Personalizada":
    custom_hist_date = st.sidebar.date_input(
        "Data histórica de comparação:",
        value=yd.du.deslocar(yd.du.ultimo_dia_util(), -21),
        max_value=yd.du.ultimo_dia_util(),
    )

spread_ref_mode = "D-1"
if hist_mode != "Nenhuma":
    spread_ref_mode = st.sidebar.radio(
        "Painel inferior de Δ Spread (bps):",
        options=["vs Ajuste Anterior (D-1)", "vs Curva Histórica"],
        index=0,
    )

st.sidebar.markdown("---")
st.sidebar.subheader("Visualização")
axis_choice = st.sidebar.radio(
    "Eixo Horizontal (Maturidade)",
    options=["Data de Vencimento (Anos)", "Dias Úteis (DU/252)"],
    index=0,
)

horizon_choice = st.sidebar.selectbox(
    "Foco da Curva (Zoom)",
    options=[
        "Toda a Curva",
        "Curto Prazo (até 2 anos | Copom)",
        "Médio Prazo (2 a 6 anos | Ciclo)",
        "Longo Prazo (6+ anos | Fiscal)",
    ],
    index=0,
)

rates_up_is_red = st.sidebar.toggle(
    "Alta de juros em vermelho (padrão RF)",
    value=True,
    help="Em renda fixa, abertura de curva (+bps) reduz o PU dos títulos prefixados.",
)

# ==============================================================================
# Fragmento Reativo Principal
# ==============================================================================
run_every_val = f"{refresh_sec}s" if refresh_sec > 0 else None


@st.fragment(run_every=run_every_val)
def render_live_dashboard():
    try:
        raw_curve = load_market_curve()
    except Exception as e:
        st.error(f"Erro ao buscar cotações da B3: {e}")
        return

    # Registra snapshot na curva bruta para evolução intradia
    _record_intraday_snapshot(raw_curve)

    # Aplica filtros de liquidez
    curve = raw_curve.filter_vertices(
        only_traded_today=only_traded_today,
        min_volume=int(min_volume),
        only_january=only_january,
    )

    df_v = curve.vertices
    df_grid = curve.generate_interpolated_grid(step=5)

    # Carrega curva histórica selecionada (se houver)
    hist_curve: Optional[DICurve] = None
    if hist_mode != "Nenhuma":
        if hist_mode.startswith("1 Semana"):
            t_date = yd.du.deslocar(curve.reference_date, -5)
        elif hist_mode.startswith("1 Mês"):
            t_date = yd.du.deslocar(curve.reference_date, -21)
        elif hist_mode.startswith("3 Meses"):
            t_date = yd.du.deslocar(curve.reference_date, -63)
        else:
            t_date = custom_hist_date or yd.du.deslocar(curve.reference_date, -21)
        hist_curve = load_historical_curve(t_date.isoformat())

    # ------------------------------------------------------------------
    # Cabeçalho e Badges de Status
    # ------------------------------------------------------------------
    col_t1, col_t2 = st.columns([3, 2])
    with col_t1:
        st.title("Curva de Juros DI1 (B3) em Tempo Real")
        selic_dt_str = f" (ref. {curve.selic_date.strftime('%d/%m')})" if curve.selic_date else ""
        st.caption(
            f"📅 Data Base: **{curve.reference_date.strftime('%d/%m/%Y')}** | "
            f"⏱️ Coleta (BRT): **{curve.timestamp.strftime('%H:%M:%S')}** | "
            f"📊 Vértices: **{len(df_v)}/{len(raw_curve.vertices)}** | "
            f"🏦 Selic Over: **{curve.selic_over * 100:.2f}%**{selic_dt_str}"
        )
    with col_t2:
        mkt_pill = (
            "<span class='status-pill pill-open'>● Pregão Aberto</span>"
            if curve.market_open
            else "<span class='status-pill pill-closed'>● Mercado Fechado</span>"
        )
        refresh_pill = (
            f"<span class='status-pill pill-live'>↻ Auto ({refresh_sec}s)</span>"
            if refresh_sec > 0
            else "<span class='status-pill pill-closed'>⏸ Manual</span>"
        )
        src_pill = f"<span class='status-pill pill-live'>{curve.source_mode}</span>"
        st.markdown(
            f"<div style='text-align: right; padding-top: 14px;'>{mkt_pill}{src_pill}{refresh_pill}</div>",
            unsafe_allow_html=True,
        )

    for warn in curve.warnings:
        st.warning(warn)

    # ------------------------------------------------------------------
    # Linha 1: Cards de Prazos Chave (com Δ bps interpolado exato!)
    # ------------------------------------------------------------------
    tenors = {
        "DI Over (CDI)": 1,
        "1 Ano (252 DU)": 252,
        "2 Anos (504 DU)": 504,
        "3 Anos (756 DU)": 756,
        "5 Anos (1260 DU)": 1260,
        "10 Anos (2520 DU)": 2520,
    }

    use_hist_delta = hist_curve is not None and spread_ref_mode == "vs Curva Histórica"
    delta_label_suffix = f"vs {hist_curve.reference_date.strftime('%d/%m')}" if use_hist_delta else "vs D-1"

    cols = st.columns(len(tenors))
    for col, (label, du_t) in zip(cols, tenors.items()):
        rate_interp = float(curve.interpolate_flat_forward(du_t))
        if use_hist_delta and hist_curve is not None:
            ref_rate = float(hist_curve.interpolate_flat_forward(du_t))
        else:
            ref_rate = float(curve.interpolate_d1_flat_forward(du_t))

        spread_bps = (rate_interp - ref_rate) * 100.0 if not np.isnan(ref_rate) else 0.0
        delta_class = _spread_color_class(spread_bps, rates_up_is_red)
        delta_sign = "+" if spread_bps > 0 else ""

        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="title">{label}</div>
                    <div class="value">{rate_interp:.2f}%</div>
                    <div class="delta {delta_class}">
                        Δ {delta_sign}{spread_bps:.1f} bps ({delta_label_suffix})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Linha 2: Inclinação (Steepness), Butterfly & Erro dos Modelos
    # ------------------------------------------------------------------
    spreads = curve.calculate_curve_spreads()
    ns_metrics = curve.get_nelson_siegel_metrics()
    nss_metrics = curve.get_nss_metrics()

    sec_cards = [
        (
            "Inclinação 2A × 10A",
            f"{spreads['2s10s']['bps']:+.0f} bps",
            f"Δ D-1: {spreads['2s10s']['delta_d1_bps']:+.1f} bps",
            _spread_color_class(spreads["2s10s"]["delta_d1_bps"], rates_up_is_red),
        ),
        (
            "Inclinação 1A × 5A",
            f"{spreads['1s5s']['bps']:+.0f} bps",
            f"Δ D-1: {spreads['1s5s']['delta_d1_bps']:+.1f} bps",
            _spread_color_class(spreads["1s5s"]["delta_d1_bps"], rates_up_is_red),
        ),
        (
            "Butterfly 2/5/10A",
            f"{spreads['butterfly_2_5_10']['bps']:+.0f} bps",
            f"Δ D-1: {spreads['butterfly_2_5_10']['delta_d1_bps']:+.1f} bps",
            _spread_color_class(spreads["butterfly_2_5_10"]["delta_d1_bps"], rates_up_is_red),
        ),
        (
            "Ajuste NSS (ANBIMA)",
            f"RMSE {nss_metrics['rmse_bps']:.1f} bps",
            f"Erro máx: {nss_metrics['max_err_bps']:.1f} bps",
            "delta-neutral",
        ),
        (
            "Ajuste Nelson-Siegel",
            f"RMSE {ns_metrics['rmse_bps']:.1f} bps",
            f"Erro máx: {ns_metrics['max_err_bps']:.1f} bps",
            "delta-neutral",
        ),
    ]

    sec_cols = st.columns(len(sec_cards))
    for col, (title, val, sub, cls_name) in zip(sec_cols, sec_cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card-secondary">
                    <div class="title">{title}</div>
                    <div class="value">{val}</div>
                    <div class="delta {cls_name}">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Gráfico Principal Plotly (2 Subplots)
    # ------------------------------------------------------------------
    is_du_axis = axis_choice.startswith("Dias")
    x_grid = df_grid["du"] if is_du_axis else df_grid["data_estimada"]
    x_v = df_v["du"] if is_du_axis else pd.to_datetime(df_v["vencimento"])

    subplot2_title = (
        f"Variação vs Curva Histórica de {hist_curve.reference_date.strftime('%d/%m/%Y')} (bps)"
        if use_hist_delta and hist_curve is not None
        else "Variação Diária vs Ajuste Anterior D-1 (bps)"
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Estrutura a Termo das Taxas de Juros DI1 (% a.a.)", subplot2_title),
        row_heights=[0.72, 0.28],
    )

    line_hover = (
        "<b>%{fullData.name}</b><br>Prazo: %{x} DU<br>Taxa: %{y:.3f}%<extra></extra>"
        if is_du_axis
        else "<b>%{fullData.name}</b><br>Data: %{x|%d/%m/%Y}<br>Taxa: %{y:.3f}%<extra></extra>"
    )

    if show_flat_fwd:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["flat_forward"],
                mode="lines",
                name="Flat-Forward (B3)",
                line=dict(color="#58a6ff", width=2.5),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_nss:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["nss"],
                mode="lines",
                name="Svensson NSS (ANBIMA)",
                line=dict(color="#f778ba", width=2.2, dash="dash"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_pchip:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["pchip"],
                mode="lines",
                name="Monotone Spline (PCHIP)",
                line=dict(color="#3fb950", width=2.0, dash="dash"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_spline:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["cubic_spline"],
                mode="lines",
                name="Cubic Spline Natural",
                line=dict(color="#bc8cff", width=1.6, dash="dot"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_nelson:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["nelson_siegel"],
                mode="lines",
                name="Nelson-Siegel (NS)",
                line=dict(color="#d29922", width=1.8, dash="dot"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_forward:
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=df_grid["forward_1m"],
                mode="lines",
                name="Forward 1M (21 DU)",
                line=dict(color="#f0883e", width=1.8),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if show_d1:
        df_d1 = df_v[df_v["preco_ajuste_anterior"].notna()]
        x_d1 = df_d1["du"] if is_du_axis else pd.to_datetime(df_d1["vencimento"])
        fig.add_trace(
            go.Scatter(
                x=x_d1,
                y=df_d1["preco_ajuste_anterior"],
                mode="lines",
                name="Ajuste Anterior (D-1)",
                line=dict(color="#8b949e", width=1.4, dash="dashdot"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    if hist_curve is not None:
        # Interpola a curva histórica nos mesmos DUs do grid atual para comparação direta por prazo constante
        hist_rates_on_grid = hist_curve.interpolate_flat_forward(df_grid["du"].to_numpy())
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=hist_rates_on_grid,
                mode="lines",
                name=f"Histórica ({hist_curve.reference_date.strftime('%d/%m/%Y')})",
                line=dict(color="#a5d6ff", width=2.0, dash="longdash"),
                hovertemplate=line_hover,
            ),
            row=1,
            col=1,
        )

    # Vértices de Mercado com rótulos dinâmicos (sem anos hardcoded)
    highlight_tickers = curve.get_highlight_tickers()
    hover_text = []
    for _, row in df_v.iterrows():
        venc = row["vencimento"]
        ano_str = venc.strftime("%Y") if row["ticker"] != "DI Over" else "Hoje"
        venc_str = venc.strftime("%d/%m/%Y")
        anos_dec = row["du"] / 252.0
        delta_bps = row["spread_bps"] if pd.notna(row["spread_bps"]) else 0.0
        d1_str = f"{row['preco_ajuste_anterior']:.3f}%" if pd.notna(row["preco_ajuste_anterior"]) else "N/D"
        txt = (
            f"<b>{row['ticker']} — {ano_str}</b><br>"
            f"📅 Vencimento: {venc_str}<br>"
            f"⏱️ Prazo: {row['du']} DU ({anos_dec:.2f} anos)<br>"
            f"📈 Taxa: <b>{row['taxa']:.3f}%</b><br>"
            f"📊 Ajuste D-1: {d1_str}<br>"
            f"⚖️ Δ D-1: {delta_bps:+.1f} bps<br>"
            f"💵 PU Teórico: R$ {row['pu_teorico']:,.2f} | DV01: R$ {row['dv01']:,.2f}<br>"
            f"💼 Volume: {row['volume_negociado']:,} ctr | Negócios: {row['numero_negocios']:,}<br>"
            f"📋 Abertos: {row['contratos_abertos']:,}<br>"
            f"🔍 Fonte: {row['fonte']}"
        )
        hover_text.append(txt)

    fig.add_trace(
        go.Scatter(
            x=x_v,
            y=df_v["taxa"],
            mode="markers+text",
            name="Vértices DI1 (Mercado)",
            marker=dict(size=8, color="#f85149", line=dict(color="#ffffff", width=1)),
            hoverinfo="text",
            text=[
                f"{row['ticker']}" if row["ticker"] in highlight_tickers else ""
                for _, row in df_v.iterrows()
            ],
            textposition="top center",
            textfont=dict(size=9, color="#f0f6fc"),
            hovertext=hover_text,
        ),
        row=1,
        col=1,
    )

    # Subplot Inferior: Barras de Δ Spread (bps)
    if use_hist_delta and hist_curve is not None:
        df_sp = df_v.copy()
        hist_v = hist_curve.interpolate_flat_forward(df_sp["du"].to_numpy())
        df_sp["plot_spread_bps"] = (df_sp["taxa"].to_numpy() - hist_v) * 100.0
    else:
        df_sp = df_v[df_v["spread_bps"].notna()].copy()
        df_sp["plot_spread_bps"] = df_sp["spread_bps"]

    x_sp = df_sp["du"] if is_du_axis else pd.to_datetime(df_sp["vencimento"])
    colors_bar = [_spread_bar_color(s, rates_up_is_red) for s in df_sp["plot_spread_bps"]]
    bar_hover = (
        "<b>%{x} DU</b><br>Δ Spread: %{y:+.1f} bps<extra></extra>"
        if is_du_axis
        else "<b>%{x|%d/%m/%Y}</b><br>Δ Spread: %{y:+.1f} bps<extra></extra>"
    )

    fig.add_trace(
        go.Bar(
            x=x_sp,
            y=df_sp["plot_spread_bps"],
            name="Δ Spread (bps)",
            marker=dict(color=colors_bar, line=dict(color="#30363d", width=0.5)),
            hovertemplate=bar_hover,
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_dash="solid", line_color="#8b949e", line_width=1, row=2, col=1)

    # Zoom dinâmico baseado na data de referência atual (sem anos hardcoded)
    ref_ts = pd.Timestamp(curve.reference_date)
    max_venc_ts = pd.to_datetime(df_v["vencimento"]).max() + pd.DateOffset(months=6)
    max_du_curve = int(df_v["du"].max())

    x_range = None
    if horizon_choice.startswith("Curto"):
        x_range = [1, 520] if is_du_axis else [ref_ts, ref_ts + pd.DateOffset(years=2, months=2)]
    elif horizon_choice.startswith("Médio"):
        x_range = [450, 1550] if is_du_axis else [ref_ts + pd.DateOffset(years=1, months=9), ref_ts + pd.DateOffset(years=6, months=2)]
    elif horizon_choice.startswith("Longo"):
        x_range = [1450, max_du_curve + 100] if is_du_axis else [ref_ts + pd.DateOffset(years=5, months=9), max_venc_ts]

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161b22",
        plot_bgcolor="#0e1117",
        font=dict(color="#c9d1d9", family="Arial, sans-serif"),
        height=690,
        margin=dict(l=60, r=40, t=55, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(22, 27, 34, 0.85)",
            bordercolor="#30363d",
            borderwidth=1,
        ),
        hovermode="x unified",
    )

    fig.update_yaxes(title_text="Taxa (% a.a.)", tickformat=".2f", row=1, col=1, gridcolor="#30363d")
    fig.update_yaxes(title_text="Δ Spread (bps)", tickformat="+.0f", row=2, col=1, gridcolor="#30363d")
    fig.update_xaxes(gridcolor="#30363d")

    if not is_du_axis:
        fig.update_xaxes(title_text="Ano de Vencimento do Contrato", dtick="M12", tickformat="%Y", range=x_range, row=2, col=1)
        fig.update_xaxes(dtick="M12", tickformat="%Y", range=x_range, row=1, col=1)
    else:
        fig.update_xaxes(title_text="Prazo em Dias Úteis (DU/252)", range=x_range, row=2, col=1)
        fig.update_xaxes(range=x_range, row=1, col=1)

    st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # Abas Analíticas Inferiores
    # ------------------------------------------------------------------
    tab_copom, tab_calc, tab_intraday, tab_table, tab_models = st.tabs(
        [
            "🏛️ Precificação COPOM",
            "🧮 Calculadora (PU / DV01 / Forward)",
            "📈 Evolução Intradia",
            "📋 Tabela de Vértices DI1",
            "📐 Modelos & Parâmetros",
        ]
    )

    # --- TAB 1: Precificação Implícita do COPOM ---
    with tab_copom:
        st.subheader("Precificação Implícita das Próximas Reuniões do COPOM")
        df_copom = load_copom_pricing_cached(
            curve.reference_date.isoformat(),
            tuple(curve.du_points.tolist()),
            tuple((curve.rate_points * 100.0).tolist()),
            curve.selic_over,
        )
        if len(df_copom) == 0:
            st.info(
                "Não foi possível carregar o calendário de reuniões futuras do COPOM no BCB neste momento. "
                "Tente atualizar em instantes."
            )
        else:
            c_left, c_right = st.columns([3, 2])
            with c_left:
                fig_copom = make_subplots(specs=[[{"secondary_y": True}]])
                bar_colors = [_spread_bar_color(v, rates_up_is_red) for v in df_copom["decisao_implicita_bps"]]
                fig_copom.add_trace(
                    go.Bar(
                        x=df_copom["reuniao"],
                        y=df_copom["decisao_implicita_bps"],
                        name="Decisão Implícita (bps)",
                        marker_color=bar_colors,
                        text=[f"{v:+.0f} bps" for v in df_copom["decisao_implicita_bps"]],
                        textposition="outside",
                    ),
                    secondary_y=False,
                )
                fig_copom.add_trace(
                    go.Scatter(
                        x=df_copom["reuniao"],
                        y=df_copom["taxa_implicita_pct"],
                        name="Selic Implícita Pós-Reunião (%)",
                        mode="lines+markers",
                        line=dict(color="#58a6ff", width=2.5),
                        marker=dict(size=8),
                    ),
                    secondary_y=True,
                )
                fig_copom.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161b22",
                    plot_bgcolor="#0e1117",
                    height=370,
                    margin=dict(l=40, r=40, t=35, b=35),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                )
                fig_copom.update_yaxes(title_text="Decisão Implícita (bps)", secondary_y=False, gridcolor="#30363d")
                fig_copom.update_yaxes(title_text="Taxa Implícita (% a.a.)", tickformat=".2f", secondary_y=True)
                st.plotly_chart(fig_copom, width="stretch")

            with c_right:
                df_c_disp = df_copom[
                    ["reuniao", "data_decisao", "du", "decisao_implicita_bps", "acumulado_bps", "taxa_implicita_pct"]
                ].copy()
                df_c_disp.columns = ["Reunião", "Decisão", "DU", "Implícito (bps)", "Acum. (bps)", "Taxa Pós (%)"]
                st.dataframe(
                    df_c_disp.style.format(
                        {
                            "Implícito (bps)": "{:+.1f}",
                            "Acum. (bps)": "{:+.1f}",
                            "Taxa Pós (%)": "{:.2f}%",
                        }
                    ),
                    width="stretch",
                    height=330,
                )
                st.caption(
                    "Modelo de escada (step-function) sobre a curva Flat-Forward oficial da B3 "
                    "e calendário oficial de reuniões do COPOM (BCB)."
                )

    # --- TAB 2: Calculadora Completa (Spot, PU, DV01, Duration & Forward) ---
    with tab_calc:
        calc_type = st.radio(
            "Modo de Cálculo:",
            options=["Taxa Spot, PU & DV01", "Taxa Forward entre Duas Datas/Prazos"],
            horizontal=True,
        )

        if calc_type == "Taxa Spot, PU & DV01":
            col_c1, col_c2, col_c3 = st.columns([1, 1, 2])
            with col_c1:
                input_mode = st.radio("Entrada por:", ["Dias Úteis (DU)", "Data Futura"])
                qtd_contratos = st.number_input("Quantidade de Contratos DI1:", min_value=1, max_value=100000, value=10, step=1)

            if input_mode == "Dias Úteis (DU)":
                with col_c2:
                    target_du = st.number_input("Dias Úteis Alvo:", min_value=1, max_value=5000, value=252, step=21)
                    est_date = yd.du.deslocar(curve.reference_date, int(target_du))
                    st.caption(f"Data útil correspondente: **{est_date.strftime('%d/%m/%Y')}**")
            else:
                with col_c2:
                    default_dt = yd.du.deslocar(curve.reference_date, 252)
                    target_date = st.date_input(
                        "Data de Vencimento Alvo:",
                        value=default_dt,
                        min_value=curve.reference_date + dt.timedelta(days=1),
                    )
                    target_du = yd.du.contar(curve.reference_date, target_date)
                    st.caption(f"Dias Úteis (calendário ANBIMA/B3): **{target_du} DU**")

            with col_c3:
                if target_du and target_du > 0:
                    ff_val = float(curve.interpolate_flat_forward(target_du))
                    nss_val = float(curve.interpolate_nss(target_du))
                    pchip_val = float(curve.interpolate_pchip(target_du))
                    ns_val = float(curve.interpolate_nelson_siegel(target_du))
                    risk = calculate_pu_and_dv01(target_du, ff_val)
                    dv01_total = risk["dv01"] * qtd_contratos
                    fin_total = risk["pu"] * qtd_contratos

                    st.markdown(
                        f"""
                        <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 15px;">
                            <h4 style="color: #58a6ff; margin-top: 0;">Resultado para DU = {target_du} ({target_du / 252.0:.2f} anos):</h4>
                            <ul style="list-style: none; padding-left: 0; line-height: 1.85; margin-bottom: 0;">
                                <li>🔹 <b>Flat-Forward (B3):</b> <span style="color:#58a6ff; font-weight:bold;">{ff_val:.4f}% a.a.</span></li>
                                <li>🔹 <b>Nelson-Siegel-Svensson (ANBIMA):</b> <span style="color:#f778ba; font-weight:bold;">{nss_val:.4f}% a.a.</span></li>
                                <li>🔹 <b>Monotone Spline (PCHIP):</b> <span style="color:#3fb950; font-weight:bold;">{pchip_val:.4f}% a.a.</span></li>
                                <li>🔹 <b>Nelson-Siegel (NS):</b> <span style="color:#d29922; font-weight:bold;">{ns_val:.4f}% a.a.</span></li>
                                <li><hr style="border-color: #30363d; margin: 8px 0;"></li>
                                <li>💰 <b>PU Teórico (1 contrato, base R$ 100k):</b> <b>R$ {risk['pu']:,.2f}</b></li>
                                <li>⚡ <b>DV01 (1 contrato / +1 bp):</b> <b>R$ {risk['dv01']:,.2f}</b> | <b>Duration Mod.:</b> <b>{risk['duration_modificada']:.2f} anos</b></li>
                                <li>📦 <b>Posição ({qtd_contratos:,} ctr):</b> Financeiro <b>R$ {fin_total:,.2f}</b> | DV01 Total <b>R$ {dv01_total:,.2f} / bp</b></li>
                            </ul>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
            with col_f1:
                fwd_mode = st.radio("Definir trecho por:", ["Dias Úteis (DU)", "Datas"], key="fwd_mode")
                fwd_method = st.selectbox(
                    "Modelo base:",
                    options=["flat_forward", "nss", "pchip", "nelson_siegel"],
                    format_func=lambda m: {
                        "flat_forward": "Flat-Forward (B3)",
                        "nss": "Svensson NSS (ANBIMA)",
                        "pchip": "PCHIP",
                        "nelson_siegel": "Nelson-Siegel",
                    }[m],
                )
            with col_f2:
                if fwd_mode == "Dias Úteis (DU)":
                    du_ini = int(st.number_input("DU Inicial (t1):", min_value=1, max_value=4500, value=252, step=21))
                    du_fim = int(st.number_input("DU Final (t2):", min_value=2, max_value=5000, value=504, step=21))
                else:
                    d_ini = st.date_input("Data Inicial (t1):", value=yd.du.deslocar(curve.reference_date, 252), min_value=curve.reference_date + dt.timedelta(days=1))
                    d_fim = st.date_input("Data Final (t2):", value=yd.du.deslocar(curve.reference_date, 504), min_value=curve.reference_date + dt.timedelta(days=2))
                    du_ini = int(yd.du.contar(curve.reference_date, d_ini) or 0)
                    du_fim = int(yd.du.contar(curve.reference_date, d_fim) or 0)
                    st.caption(f"Trecho: **{du_ini} DU → {du_fim} DU** ({max(0, du_fim - du_ini)} DU)")

            with col_f3:
                if du_fim <= du_ini or du_ini <= 0:
                    st.warning("Informe um prazo/data final estritamente maior que o inicial.")
                else:
                    r_ini = float(curve.interpolate(du_ini, method=fwd_method))
                    r_fim = float(curve.interpolate(du_fim, method=fwd_method))
                    r_fwd = curve.calculate_forward_between(du_ini, du_fim, method=fwd_method)
                    st.markdown(
                        f"""
                        <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 15px;">
                            <h4 style="color: #f0883e; margin-top: 0;">Taxa Forward Implícita ({du_ini} DU → {du_fim} DU):</h4>
                            <ul style="list-style: none; padding-left: 0; line-height: 1.9; margin-bottom: 0;">
                                <li>🔥 <b>Taxa Forward ({du_fim - du_ini} DU):</b> <span style="color:#f0883e; font-size:1.25rem; font-weight:bold;">{r_fwd:.4f}% a.a.</span></li>
                                <li>🔹 <b>Taxa Spot t1 ({du_ini} DU):</b> {r_ini:.4f}% a.a.</li>
                                <li>🔹 <b>Taxa Spot t2 ({du_fim} DU):</b> {r_fim:.4f}% a.a.</li>
                                <li>⚖️ <b>Spread Forward vs Spot t1:</b> {(r_fwd - r_ini) * 100.0:+.1f} bps</li>
                            </ul>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # --- TAB 3: Evolução Intradia na Sessão ---
    with tab_intraday:
        st.subheader("Evolução Intradia dos Contratos (Sessão Atual)")
        history = st.session_state.get("intraday_history", [])
        f_tickers = [t for t in df_v["ticker"].tolist() if str(t).startswith("DI1F")]
        all_tickers = [t for t in df_v["ticker"].tolist() if t != "DI Over"]
        default_sel = f_tickers[:3] if len(f_tickers) >= 3 else all_tickers[:3]

        sel_tickers = st.multiselect(
            "Contratos para acompanhar durante a sessão:",
            options=all_tickers,
            default=default_sel,
        )

        if len(history) < 2:
            st.info(
                f"Coletas registradas nesta sessão: **{len(history)}**. "
                "Mantenha o auto-refresh ativo para visualizar a trajetória das taxas em tempo real."
            )
        elif sel_tickers:
            df_hist_sess = pd.DataFrame(history)
            fig_intra = go.Figure()
            palette = ["#58a6ff", "#f778ba", "#3fb950", "#d29922", "#f0883e", "#bc8cff"]
            for idx, tk in enumerate(sel_tickers):
                if tk in df_hist_sess.columns:
                    fig_intra.add_trace(
                        go.Scatter(
                            x=df_hist_sess["hora"],
                            y=df_hist_sess[tk],
                            mode="lines+markers",
                            name=tk,
                            line=dict(color=palette[idx % len(palette)], width=2.2),
                        )
                    )
            fig_intra.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161b22",
                plot_bgcolor="#0e1117",
                height=380,
                xaxis_title="Horário (BRT)",
                yaxis_title="Taxa (% a.a.)",
                yaxis_tickformat=".3f",
                hovermode="x unified",
                margin=dict(l=50, r=30, t=30, b=40),
            )
            st.plotly_chart(fig_intra, width="stretch")

    # --- TAB 4: Tabela de Vértices e Exportação CSV ---
    with tab_table:
        st.subheader("Cotações, Liquidez e Risco (DV01) dos Contratos Futuros DI1")
        df_display = df_v[
            [
                "ticker",
                "vencimento",
                "du",
                "taxa",
                "preco_ajuste_anterior",
                "spread_bps",
                "pu_teorico",
                "dv01",
                "bid",
                "ask",
                "numero_negocios",
                "volume_negociado",
                "contratos_abertos",
                "fonte",
            ]
        ].copy()
        df_display.columns = [
            "Ticker",
            "Vencimento",
            "DU",
            "Taxa Atual (%)",
            "Ajuste D-1 (%)",
            "Δ bps",
            "PU Teórico (R$)",
            "DV01 (R$)",
            "Bid (%)",
            "Ask (%)",
            "Negócios",
            "Volume (ctr)",
            "Abertos (ctr)",
            "Fonte da Taxa",
        ]

        st.dataframe(
            df_display.style.format(
                {
                    "Taxa Atual (%)": "{:.3f}%",
                    "Ajuste D-1 (%)": "{:.3f}%",
                    "Δ bps": "{:+.1f}",
                    "PU Teórico (R$)": "R$ {:,.2f}",
                    "DV01 (R$)": "R$ {:,.2f}",
                    "Bid (%)": "{:.3f}%",
                    "Ask (%)": "{:.3f}%",
                    "Negócios": "{:,.0f}",
                    "Volume (ctr)": "{:,.0f}",
                    "Abertos (ctr)": "{:,.0f}",
                },
                na_rep="—",
            ),
            width="stretch",
            height=420,
        )

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_v = df_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Exportar Vértices DI1 (CSV)",
                data=csv_v,
                file_name=f"curva_di1_vertices_{curve.reference_date.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_dl2:
            csv_g = df_grid.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Exportar Curva Interpolada (CSV)",
                data=csv_g,
                file_name=f"curva_di1_interpolada_{curve.reference_date.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                width="stretch",
            )

    # --- TAB 5: Parâmetros Calibrados e Metodologia ---
    with tab_models:
        st.subheader("Parâmetros Calibrados — Nelson-Siegel vs. Nelson-Siegel-Svensson (ANBIMA)")
        params_df = pd.DataFrame(
            [
                {
                    "Modelo": "Nelson-Siegel (NS)",
                    "β0 Nível (%)": ns_metrics["beta0"],
                    "β1 Inclinação (%)": ns_metrics["beta1"],
                    "β2 Curvatura 1 (%)": ns_metrics["beta2"],
                    "β3 Curvatura 2 (%)": np.nan,
                    "τ1 (anos)": ns_metrics["tau"],
                    "τ2 (anos)": np.nan,
                    "RMSE (bps)": ns_metrics["rmse_bps"],
                    "Erro Máx. (bps)": ns_metrics["max_err_bps"],
                },
                {
                    "Modelo": "Svensson NSS (ANBIMA)",
                    "β0 Nível (%)": nss_metrics["beta0"],
                    "β1 Inclinação (%)": nss_metrics["beta1"],
                    "β2 Curvatura 1 (%)": nss_metrics["beta2"],
                    "β3 Curvatura 2 (%)": nss_metrics["beta3"],
                    "τ1 (anos)": nss_metrics["tau1"],
                    "τ2 (anos)": nss_metrics["tau2"],
                    "RMSE (bps)": nss_metrics["rmse_bps"],
                    "Erro Máx. (bps)": nss_metrics["max_err_bps"],
                },
            ]
        )
        st.dataframe(
            params_df.style.format(
                {
                    "β0 Nível (%)": "{:.3f}%",
                    "β1 Inclinação (%)": "{:+.3f}%",
                    "β2 Curvatura 1 (%)": "{:+.3f}%",
                    "β3 Curvatura 2 (%)": "{:+.3f}%",
                    "τ1 (anos)": "{:.3f}",
                    "τ2 (anos)": "{:.3f}",
                    "RMSE (bps)": "{:.2f}",
                    "Erro Máx. (bps)": "{:.2f}",
                },
                na_rep="—",
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            """
            ### Fundamentos Quantitativos da Curva DI1 (Mercado Brasileiro)

            1. **Convenção de Prazo (`DU / 252`):**
               - Dias úteis apurados pelo calendário oficial brasileiro (**ANBIMA / B3**).
               - Capitalização exponencial: $(1 + R)^{DU / 252}$, com $PU = \\frac{100.000}{(1 + R)^{DU/252}}$.

            2. **Flat-Forward (Padrão Oficial B3 / ANBIMA):**
               - Assume taxa a termo constante entre vértices adjacentes $(t_1, t_2)$, preservando ausência de arbitragem:
                 $$(1 + F_{1,2}) = \\left[ \\frac{(1 + R_2)^{t_2 / 252}}{(1 + R_1)^{t_1 / 252}} \\right]^{\\frac{252}{t_2 - t_1}}$$

            3. **Nelson-Siegel-Svensson (NSS — Padrão ANBIMA para ETTJ):**
               - Estende Nelson-Siegel com um segundo fator de curvatura $(\\beta_3, \\tau_2)$, capturando inflexões duplas entre vértices curtos (Copom) e longos (prêmio fiscal):
                 $$y(t) = \\beta_0 + \\beta_1 \\frac{1 - e^{-t/\\tau_1}}{t/\\tau_1} + \\beta_2 \\left(\\frac{1 - e^{-t/\\tau_1}}{t/\\tau_1} - e^{-t/\\tau_1}\\right) + \\beta_3 \\left(\\frac{1 - e^{-t/\\tau_2}}{t/\\tau_2} - e^{-t/\\tau_2}\\right)$$

            4. **Monotone Cubic Spline (PCHIP):**
               - Interpolação suave sobre $\\ln(1 + R)$ que preserva monotonicidade local e elimina oscilações artificiais (*overshooting*).
            """
        )


render_live_dashboard()
