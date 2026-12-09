"""
Módulo de Construção e Interpolação da Curva de Juros DI (DI1 Futuros B3)
========================================================================
Este módulo realiza a coleta de dados de mercado dos contratos futuros de DI1
da B3 e da taxa Selic/DI Over do Banco Central, calculando os prazos em dias
úteis (convenção DU/252) com calendário oficial brasileiro (ANBIMA/B3) e
aplicando diferentes métodos consagrados de interpolação:
  1. Flat-Forward (Convenção oficial da B3 / ANBIMA)
  2. Monotone Cubic Spline (PCHIP - Piecewise Cubic Hermite Interpolating Polynomial)
  3. Cubic Spline Natural
  4. Modelo Paramétrico de Nelson-Siegel (NS)
  5. Modelo Paramétrico de Nelson-Siegel-Svensson (NSS - Padrão ANBIMA)

Recursos quantitativos adicionais:
  - Curvas históricas da B3 para comparação temporal
  - Filtros de liquidez dos vértices (negociados hoje, volume mínimo, contratos F)
  - Precificação implícita das reuniões futuras do COPOM
  - Métricas de inclinação (2s10s, 1s5s), Butterfly (2s5s10s), PU, DV01 e Duration
  - Cálculo de taxa forward entre quaisquer dois prazos/datas
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
import pyield as yd
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import curve_fit, least_squares


def get_brasilia_now() -> dt.datetime:
    """Retorna a data/hora atual no fuso horário de Brasília (America/Sao_Paulo)."""
    try:
        return yd.relogio.agora()
    except Exception:
        return dt.datetime.now(dt.timezone(dt.timedelta(hours=-3)))


def is_b3_market_open(now: Optional[dt.datetime] = None) -> bool:
    """Verifica se a B3 está em horário regular de pregão de juros (09:00 às 18:30 BRT em dia útil)."""
    ref_dt = now or get_brasilia_now()
    try:
        if not yd.du.eh_dia_util(ref_dt.date()):
            return False
    except Exception:
        if ref_dt.weekday() >= 5:
            return False

    t = ref_dt.time()
    return dt.time(9, 0) <= t <= dt.time(18, 30)


def _fetch_latest_selic_over(target_date: Optional[dt.date] = None) -> Tuple[float, Optional[dt.date], bool]:
    """
    Busca a taxa Selic Over (decimal) mais recente (ou para uma data específica).
    Retorna: (taxa_decimal, data_da_taxa, usou_fallback)
    """
    try:
        if target_date is not None:
            taxa = yd.selic.over(target_date)
            if taxa is not None and not np.isnan(taxa) and taxa > 0:
                return float(taxa), target_date, False
            # Tenta janela dos últimos 10 dias corridos até target_date
            inicio = target_date - dt.timedelta(days=10)
            serie = yd.selic.over_serie(inicio=inicio, fim=target_date)
            if len(serie) > 0:
                serie = serie.sort("data")
                return float(serie["taxa"][-1]), serie["data"][-1], False
        else:
            serie = yd.selic.over_serie(ultimos=5)
            if len(serie) > 0:
                serie = serie.sort("data")
                return float(serie["taxa"][-1]), serie["data"][-1], False
    except Exception:
        pass

    # Tenta DI Over da CETIP como segundo fallback antes de valor fixo
    try:
        ref = target_date or yd.du.ultimo_dia_util()
        for lag in range(0, 5):
            d_try = yd.du.deslocar(ref, -lag)
            di_rate = yd.di_over(d_try)
            if di_rate is not None and not np.isnan(di_rate) and di_rate > 0:
                return float(di_rate), d_try, False
    except Exception:
        pass

    return 0.1415, None, True


def calculate_pu_and_dv01(du: float, rate_pct: float, notional: float = 100000.0) -> Dict[str, float]:
    """
    Calcula PU teórico, DV01 (em R$ por contrato para +1 bp), Duration de Macaulay
    e Duration Modificada para um contrato DI1 na convenção DU/252.
    """
    du_val = max(float(du), 0.0)
    r = float(rate_pct) / 100.0
    t_years = du_val / 252.0

    pu = notional / ((1.0 + r) ** t_years) if t_years > 0 else notional
    pu_up_1bp = notional / ((1.0 + r + 0.0001) ** t_years) if t_years > 0 else notional
    dv01 = abs(pu - pu_up_1bp)
    mod_duration = t_years / (1.0 + r) if (1.0 + r) > 0 else 0.0

    return {
        "pu": pu,
        "dv01": dv01,
        "duration_macaulay": t_years,
        "duration_modificada": mod_duration,
    }


def _enrich_vertices_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona colunas de PU teórico, DV01 e spread em bps vs ajuste anterior."""
    df = df.copy()
    du_arr = df["du"].to_numpy(dtype=float)
    r_arr = df["taxa"].to_numpy(dtype=float) / 100.0
    t_arr = du_arr / 252.0

    pu_arr = 100000.0 / np.power(1.0 + r_arr, t_arr)
    pu_up = 100000.0 / np.power(1.0 + r_arr + 0.0001, t_arr)

    df["pu_teorico"] = pu_arr
    df["dv01"] = np.abs(pu_arr - pu_up)
    df["spread_bps"] = np.where(
        df["preco_ajuste_anterior"].notna(),
        (df["taxa"] - df["preco_ajuste_anterior"]) * 100.0,
        np.nan,
    )
    return df


class DICurve:
    """Representa a estrutura a termo da taxa de juros DI brasileira."""

    def __init__(
        self,
        reference_date: dt.date,
        vertices: pd.DataFrame,
        selic_over: float,
        timestamp: dt.datetime,
        source_mode: str = "Intradia B3",
        market_open: Optional[bool] = None,
        selic_date: Optional[dt.date] = None,
        selic_is_fallback: bool = False,
        warnings: Optional[List[str]] = None,
    ):
        self.reference_date = reference_date
        self.vertices = _enrich_vertices_risk(vertices)
        self.selic_over = selic_over
        self.timestamp = timestamp
        self.source_mode = source_mode
        self.market_open = is_b3_market_open(timestamp) if market_open is None else market_open
        self.selic_date = selic_date
        self.selic_is_fallback = selic_is_fallback
        self.warnings: List[str] = list(warnings) if warnings else []

        # Arrays ordenados de DU e taxas (em decimal)
        self.du_points = self.vertices["du"].to_numpy(dtype=float)
        self.rate_points = (self.vertices["taxa"] / 100.0).to_numpy(dtype=float)

        # Arrays da curva D-1 (Ajuste Anterior) para interpolação exata de spread
        df_d1 = self.vertices[self.vertices["preco_ajuste_anterior"].notna() & (self.vertices["preco_ajuste_anterior"] > 0)]
        self.d1_du_points = df_d1["du"].to_numpy(dtype=float)
        self.d1_rate_points = (df_d1["preco_ajuste_anterior"] / 100.0).to_numpy(dtype=float)

        # Caches dos modelos paramétricos e splines
        self._ns_params: Optional[Tuple[float, float, float, float]] = None
        self._nss_params: Optional[Tuple[float, float, float, float, float, float]] = None
        self._pchip_interp: Optional[PchipInterpolator] = None
        self._cs_interp: Optional[CubicSpline] = None

    @classmethod
    def fetch_market_data(cls) -> "DICurve":
        """Busca dados de mercado ao vivo da B3 e do Banco Central do Brasil, com fallback histórico seguro."""
        agora = get_brasilia_now()
        market_open = is_b3_market_open(agora)
        ref_date = yd.du.ultimo_dia_util()
        warnings: List[str] = []

        # 1. Taxa Over do BCB para ancorar o vértice curto (DU=1)
        taxa_over, selic_date, selic_fallback = _fetch_latest_selic_over()
        if selic_fallback:
            warnings.append(
                f"Não foi possível consultar a Selic Over no BCB/CETIP. Usando valor de fallback ({taxa_over * 100:.2f}%)."
            )

        # 2. Cotações intradia de DI1 da B3
        df_fut = pl.DataFrame()
        try:
            df_raw = yd.b3.derivativos_intradia.derivativo_intradia("DI1")
            if len(df_raw) > 0 and "codigo_mercado" in df_raw.columns:
                df_fut = df_raw.filter(pl.col("codigo_mercado") == "FUT")
        except Exception as exc:
            warnings.append(f"Coleta intradia da B3 indisponível ({exc}). Tentando último ajuste histórico.")

        records: List[Dict[str, Any]] = [
            {
                "ticker": "DI Over",
                "vencimento": ref_date,
                "du": 1,
                "taxa": taxa_over * 100.0,
                "preco_ajuste_anterior": taxa_over * 100.0,
                "fonte": "BCB Over (Fallback)" if selic_fallback else "BCB Over (CDI)",
                "bid": taxa_over * 100.0,
                "ask": taxa_over * 100.0,
                "contratos_abertos": 0,
                "volume_negociado": 0,
                "numero_negocios": 0,
            }
        ]

        source_mode = "Intradia B3"

        for row in df_fut.iter_rows(named=True):
            venc = row.get("data_vencimento")
            if venc is None:
                continue

            du = yd.du.contar(ref_date, venc)
            if du is None or du <= 1:
                continue

            ult = row.get("preco_ultimo")
            bid = row.get("preco_oferta_compra")
            ask = row.get("preco_oferta_venda")
            ajuste_ant = row.get("preco_ajuste_anterior")

            # Prioridade de taxa: Último Negócio -> Mid Bid/Ask -> Ajuste Anterior
            taxa = None
            fonte = ""
            if ult is not None and not np.isnan(ult) and ult > 0:
                taxa = ult
                fonte = "Último Negócio"
            elif bid is not None and ask is not None and not (np.isnan(bid) or np.isnan(ask)) and bid > 0 and ask > 0:
                taxa = (bid + ask) / 2.0
                fonte = "Mid (Bid/Ask)"
            elif ajuste_ant is not None and not np.isnan(ajuste_ant) and ajuste_ant > 0:
                taxa = ajuste_ant
                fonte = "Ajuste Anterior"
            else:
                continue

            records.append(
                {
                    "ticker": row.get("codigo_negociacao"),
                    "vencimento": venc,
                    "du": int(du),
                    "taxa": float(taxa),
                    "preco_ajuste_anterior": float(ajuste_ant) if (ajuste_ant is not None and not np.isnan(ajuste_ant) and ajuste_ant > 0) else np.nan,
                    "fonte": fonte,
                    "bid": float(bid) if (bid is not None and not np.isnan(bid) and bid > 0) else np.nan,
                    "ask": float(ask) if (ask is not None and not np.isnan(ask) and ask > 0) else np.nan,
                    "contratos_abertos": int(row.get("contratos_abertos") or 0),
                    "volume_negociado": int(row.get("volume_negociado") or 0),
                    "numero_negocios": int(row.get("numero_negocios") or 0),
                }
            )

        # Fallback automático para histórico B3 se intradia vier vazio (fim de semana/feriado/manutenção)
        if len(records) <= 2:
            hist_curve = cls.fetch_historical_curve(ref_date)
            if hist_curve is not None:
                hist_curve.timestamp = agora
                hist_curve.market_open = market_open
                hist_curve.warnings.insert(
                    0,
                    "Cotações intradia indisponíveis no momento (fora de pregão ou manutenção B3). Exibindo último ajuste histórico oficial.",
                )
                return hist_curve
            raise RuntimeError("Não foi possível obter cotações DI1 da B3 (intradia e histórico indisponíveis).")

        df = pd.DataFrame(records)
        # Remove duplicatas de DU mantendo o contrato de maior volume
        df = df.sort_values(by=["du", "volume_negociado"], ascending=[True, False])
        df = df.drop_duplicates(subset=["du"], keep="first").reset_index(drop=True)

        return cls(
            reference_date=ref_date,
            vertices=df,
            selic_over=taxa_over,
            timestamp=agora,
            source_mode=source_mode,
            market_open=market_open,
            selic_date=selic_date,
            selic_is_fallback=selic_fallback,
            warnings=warnings,
        )

    @classmethod
    def fetch_historical_curve(cls, target_date: dt.date) -> Optional["DICurve"]:
        """
        Carrega a curva DI1 histórica (preço de ajuste oficial da B3) para uma data de referência.
        Se a data cair em fim de semana/feriado ou ainda não tiver ajuste publicado, recua até o último pregão disponível.
        """
        agora = get_brasilia_now()
        try:
            valid_date = yd.du.deslocar(target_date, 0, ajuste="anterior")
        except Exception:
            valid_date = target_date

        df_hist = pl.DataFrame()
        actual_date = valid_date
        for lag in range(0, 8):
            try:
                d_try = yd.du.deslocar(valid_date, -lag)
                df_try = yd.di1.dados(d_try)
                if len(df_try) > 0:
                    df_hist = df_try
                    actual_date = d_try
                    break
            except Exception:
                continue

        if len(df_hist) == 0:
            return None

        # Tenta carregar também o dia útil anterior (D-1) para compor o spread histórico
        prev_map: Dict[str, float] = {}
        try:
            d_prev = yd.du.deslocar(actual_date, -1)
            df_prev = yd.di1.dados(d_prev)
            if len(df_prev) > 0 and "taxa_ajuste" in df_prev.columns:
                for r_prev in df_prev.iter_rows(named=True):
                    t_aj = r_prev.get("taxa_ajuste")
                    if t_aj is not None and not np.isnan(t_aj) and t_aj > 0:
                        prev_map[r_prev["codigo_negociacao"]] = float(t_aj) * 100.0
        except Exception:
            pass

        taxa_over, selic_date, selic_fallback = _fetch_latest_selic_over(actual_date)
        warnings: List[str] = []
        if selic_fallback:
            warnings.append(
                f"Selic histórica indisponível para {actual_date.strftime('%d/%m/%Y')}; usando fallback ({taxa_over * 100:.2f}%)."
            )

        records: List[Dict[str, Any]] = [
            {
                "ticker": "DI Over",
                "vencimento": actual_date,
                "du": 1,
                "taxa": taxa_over * 100.0,
                "preco_ajuste_anterior": taxa_over * 100.0,
                "fonte": "BCB Over (Histórico)",
                "bid": np.nan,
                "ask": np.nan,
                "contratos_abertos": 0,
                "volume_negociado": 0,
                "numero_negocios": 0,
            }
        ]

        for row in df_hist.iter_rows(named=True):
            du = row.get("dias_uteis")
            venc = row.get("data_vencimento")
            taxa_dec = row.get("taxa_ajuste")
            if taxa_dec is None or np.isnan(taxa_dec) or taxa_dec <= 0:
                taxa_dec = row.get("taxa_fechamento")
            if du is None or du <= 1 or venc is None or taxa_dec is None or np.isnan(taxa_dec) or taxa_dec <= 0:
                continue

            ticker = row.get("codigo_negociacao")
            taxa_pct = float(taxa_dec) * 100.0
            bid = row.get("taxa_ultima_oferta_compra")
            ask = row.get("taxa_ultima_oferta_venda")

            records.append(
                {
                    "ticker": ticker,
                    "vencimento": venc,
                    "du": int(du),
                    "taxa": taxa_pct,
                    "preco_ajuste_anterior": prev_map.get(ticker, np.nan),
                    "fonte": "Ajuste Oficial B3",
                    "bid": float(bid) * 100.0 if (bid is not None and not np.isnan(bid) and bid > 0) else np.nan,
                    "ask": float(ask) * 100.0 if (ask is not None and not np.isnan(ask) and ask > 0) else np.nan,
                    "contratos_abertos": int(row.get("contratos_abertos") or 0),
                    "volume_negociado": int(row.get("volume_negociado") or 0),
                    "numero_negocios": int(row.get("numero_negocios") or 0),
                }
            )

        df = pd.DataFrame(records)
        df = df.sort_values(by=["du", "volume_negociado"], ascending=[True, False])
        df = df.drop_duplicates(subset=["du"], keep="first").reset_index(drop=True)

        return cls(
            reference_date=actual_date,
            vertices=df,
            selic_over=taxa_over,
            timestamp=agora,
            source_mode=f"Ajuste Histórico B3 ({actual_date.strftime('%d/%m/%Y')})",
            market_open=False,
            selic_date=selic_date,
            selic_is_fallback=selic_fallback,
            warnings=warnings,
        )

    def filter_vertices(
        self,
        only_traded_today: bool = False,
        min_volume: int = 0,
        only_january: bool = False,
    ) -> "DICurve":
        """
        Retorna uma nova instância de DICurve aplicando filtros de liquidez nos vértices.
        O vértice curto DI Over (DU=1) é sempre preservado como âncora.
        """
        df = self.vertices.copy()
        is_anchor = df["ticker"] == "DI Over"
        mask = pd.Series(True, index=df.index)

        if only_traded_today:
            mask &= (df["numero_negocios"] > 0) | (df["fonte"] == "Último Negócio")
        if min_volume > 0:
            mask &= df["volume_negociado"] >= min_volume
        if only_january:
            mask &= df["ticker"].astype(str).str.startswith("DI1F")

        df_filtered = df[is_anchor | mask].reset_index(drop=True)
        new_warnings = list(self.warnings)

        if len(df_filtered) < 4:
            new_warnings.append(
                "Os filtros de liquidez selecionados deixaram menos de 4 vértices disponíveis. Mantendo a curva completa."
            )
            df_filtered = self.vertices.copy()

        return DICurve(
            reference_date=self.reference_date,
            vertices=df_filtered,
            selic_over=self.selic_over,
            timestamp=self.timestamp,
            source_mode=self.source_mode,
            market_open=self.market_open,
            selic_date=self.selic_date,
            selic_is_fallback=self.selic_is_fallback,
            warnings=new_warnings,
        )

    # ------------------------------------------------------------------
    # Métodos de Interpolação
    # ------------------------------------------------------------------

    @staticmethod
    def _flat_forward_core(
        du_pts: np.ndarray,
        rate_pts: np.ndarray,
        target_dus: Union[int, float, np.ndarray, List[int]],
    ) -> np.ndarray:
        """
        Núcleo da interpolação Flat-Forward (B3/ANBIMA).
        Assume taxa a termo constante entre vértices adjacentes e extrapola a ponta
        longa mantendo constante a última taxa forward marginal (em vez de travar em 0%).
        """
        scalar_input = np.ndim(target_dus) == 0
        tgt = np.atleast_1d(np.asarray(target_dus, dtype=float))

        log_factors = (du_pts / 252.0) * np.log(1.0 + rate_pts)
        interp_log_factor = np.interp(tgt, du_pts, log_factors)

        # Extrapolação flat-forward na ponta longa (taxa forward constante após último vértice)
        if len(du_pts) >= 2:
            above = tgt > du_pts[-1]
            if np.any(above):
                last_slope = (log_factors[-1] - log_factors[-2]) / (du_pts[-1] - du_pts[-2])
                interp_log_factor[above] = log_factors[-1] + last_slope * (tgt[above] - du_pts[-1])

        rates = np.zeros_like(tgt, dtype=float)
        pos = tgt > 0
        rates[pos] = (np.exp(interp_log_factor[pos] * 252.0 / tgt[pos]) - 1.0) * 100.0
        rates[~pos] = rate_pts[0] * 100.0

        return float(rates[0]) if scalar_input else rates

    def interpolate_flat_forward(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """Interpolação Flat-Forward (Padrão oficial B3 / ANBIMA)."""
        return self._flat_forward_core(self.du_points, self.rate_points, target_dus)

    def interpolate_d1_flat_forward(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """Interpolação Flat-Forward sobre a curva do Ajuste Anterior (D-1)."""
        if len(self.d1_du_points) < 2:
            scalar_input = np.ndim(target_dus) == 0
            if scalar_input:
                return float("nan")
            return np.full_like(np.asarray(target_dus, dtype=float), np.nan)
        return self._flat_forward_core(self.d1_du_points, self.d1_rate_points, target_dus)

    def interpolate_pchip(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """
        Interpolação Spline Cúbica Monótona (PCHIP - Piecewise Cubic Hermite).
        Evita 'overshooting' e oscilações espúrias que ocorrem em splines tradicionais.
        """
        scalar_input = np.ndim(target_dus) == 0
        tgt = np.atleast_1d(np.asarray(target_dus, dtype=float))
        if self._pchip_interp is None:
            z_points = np.log(1.0 + self.rate_points)
            self._pchip_interp = PchipInterpolator(self.du_points, z_points)
        # Evita explosão cúbica fora do domínio
        tgt_clipped = np.clip(tgt, self.du_points[0], self.du_points[-1])
        z_interp = self._pchip_interp(tgt_clipped)
        rates = (np.exp(z_interp) - 1.0) * 100.0
        return float(rates[0]) if scalar_input else rates

    def interpolate_cubic_spline(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """Interpolação Spline Cúbica Natural clássica."""
        scalar_input = np.ndim(target_dus) == 0
        tgt = np.atleast_1d(np.asarray(target_dus, dtype=float))
        if self._cs_interp is None:
            z_points = np.log(1.0 + self.rate_points)
            self._cs_interp = CubicSpline(self.du_points, z_points, bc_type="natural")
        tgt_clipped = np.clip(tgt, self.du_points[0], self.du_points[-1])
        z_interp = self._cs_interp(tgt_clipped)
        rates = (np.exp(z_interp) - 1.0) * 100.0
        return float(rates[0]) if scalar_input else rates

    # ------------------------------------------------------------------
    # Nelson-Siegel (NS)
    # ------------------------------------------------------------------

    @staticmethod
    def _ns_formula(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
        t = np.maximum(t, 1e-5)
        ratio = t / tau
        term1 = (1.0 - np.exp(-ratio)) / ratio
        term2 = term1 - np.exp(-ratio)
        return beta0 + beta1 * term1 + beta2 * term2

    def fit_nelson_siegel(self) -> Tuple[float, float, float, float]:
        """Ajusta o modelo de Nelson-Siegel aos vértices de mercado com inicialização robusta."""
        if self._ns_params is not None:
            return self._ns_params

        t_pts = self.du_points / 252.0
        r_pts = self.rate_points

        # Busca inicial em grade de tau com OLS fechado para os betas
        best_cost = np.inf
        best_p0 = [float(r_pts[-1]), float(r_pts[0] - r_pts[-1]), 0.0, 1.5]
        for tau_try in [0.3, 0.7, 1.2, 2.0, 3.5, 5.5]:
            ratio = np.maximum(t_pts, 1e-5) / tau_try
            l1 = (1.0 - np.exp(-ratio)) / ratio
            l2 = l1 - np.exp(-ratio)
            X = np.column_stack([np.ones_like(t_pts), l1, l2])
            try:
                betas, _, _, _ = np.linalg.lstsq(X, r_pts, rcond=None)
                pred = X @ betas
                cost = float(np.sum((pred - r_pts) ** 2))
                if cost < best_cost and np.all(np.abs(betas) < 0.8):
                    best_cost = cost
                    best_p0 = [float(betas[0]), float(betas[1]), float(betas[2]), tau_try]
            except Exception:
                continue

        bounds = ([-0.8, -0.8, -0.8, 0.05], [0.8, 0.8, 0.8, 12.0])
        p0_clipped = [
            float(np.clip(best_p0[0], -0.75, 0.75)),
            float(np.clip(best_p0[1], -0.75, 0.75)),
            float(np.clip(best_p0[2], -0.75, 0.75)),
            float(np.clip(best_p0[3], 0.06, 11.5)),
        ]
        try:
            popt, _ = curve_fit(self._ns_formula, t_pts, r_pts, p0=p0_clipped, bounds=bounds, maxfev=8000)
            self._ns_params = tuple(float(x) for x in popt)
        except Exception:
            self._ns_params = tuple(p0_clipped)
        return self._ns_params

    def interpolate_nelson_siegel(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """Gera taxas estimadas pela curva paramétrica de Nelson-Siegel."""
        scalar_input = np.ndim(target_dus) == 0
        tgt = np.atleast_1d(np.asarray(target_dus, dtype=float))
        params = self.fit_nelson_siegel()
        r = self._ns_formula(tgt / 252.0, *params) * 100.0
        return float(r[0]) if scalar_input else r

    def get_nelson_siegel_metrics(self) -> Dict[str, float]:
        """Retorna parâmetros calibrados e erros de ajuste (RMSE e erro máximo em bps) do Nelson-Siegel."""
        b0, b1, b2, tau = self.fit_nelson_siegel()
        pred = self._ns_formula(self.du_points / 252.0, b0, b1, b2, tau)
        err_bps = (pred - self.rate_points) * 10000.0
        return {
            "beta0": b0 * 100.0,
            "beta1": b1 * 100.0,
            "beta2": b2 * 100.0,
            "tau": tau,
            "rmse_bps": float(np.sqrt(np.mean(err_bps ** 2))),
            "max_err_bps": float(np.max(np.abs(err_bps))),
        }

    # ------------------------------------------------------------------
    # Nelson-Siegel-Svensson (NSS - Padrão ANBIMA)
    # ------------------------------------------------------------------

    @staticmethod
    def _nss_formula(
        t: np.ndarray,
        beta0: float,
        beta1: float,
        beta2: float,
        beta3: float,
        tau1: float,
        tau2: float,
    ) -> np.ndarray:
        t = np.maximum(t, 1e-5)
        r1 = t / tau1
        r2 = t / tau2
        term1 = (1.0 - np.exp(-r1)) / r1
        term2 = term1 - np.exp(-r1)
        term3 = (1.0 - np.exp(-r2)) / r2 - np.exp(-r2)
        return beta0 + beta1 * term1 + beta2 * term2 + beta3 * term3

    def fit_nss(self) -> Tuple[float, float, float, float, float, float]:
        """
        Ajusta o modelo Nelson-Siegel-Svensson (padrão ANBIMA para ETTJ brasileira)
        usando busca em grade para (tau1, tau2) + OLS para betas + refinamento não-linear.
        """
        if self._nss_params is not None:
            return self._nss_params

        t_pts = self.du_points / 252.0
        r_pts = self.rate_points

        # Se houver poucos vértices (< 6), deriva de NS para evitar overfitting
        if len(t_pts) < 6:
            b0, b1, b2, tau1 = self.fit_nelson_siegel()
            self._nss_params = (b0, b1, b2, 0.0, tau1, max(tau1 * 2.0, 2.5))
            return self._nss_params

        # Busca em grade rápida para inicialização global robusta
        tau1_grid = [0.25, 0.6, 1.1, 1.8, 2.8]
        tau2_grid = [0.8, 1.6, 3.0, 5.0, 8.0]
        best_cost = np.inf
        best_p0 = [float(r_pts[-1]), float(r_pts[0] - r_pts[-1]), 0.0, 0.0, 0.8, 3.0]

        t_safe = np.maximum(t_pts, 1e-5)
        for tau1 in tau1_grid:
            for tau2 in tau2_grid:
                if abs(tau1 - tau2) < 0.35:
                    continue
                r1 = t_safe / tau1
                r2 = t_safe / tau2
                l1 = (1.0 - np.exp(-r1)) / r1
                l2 = l1 - np.exp(-r1)
                l3 = (1.0 - np.exp(-r2)) / r2 - np.exp(-r2)
                X = np.column_stack([np.ones_like(t_safe), l1, l2, l3])
                try:
                    # Pequena regularização ridge para estabilidade numérica na inicialização
                    reg = np.diag([0.0, 1e-7, 1e-7, 1e-7])
                    betas = np.linalg.solve(X.T @ X + reg, X.T @ r_pts)
                    pred = X @ betas
                    cost = float(np.sum((pred - r_pts) ** 2))
                    if cost < best_cost and np.all(np.abs(betas) < 1.0):
                        best_cost = cost
                        best_p0 = [
                            float(betas[0]),
                            float(betas[1]),
                            float(betas[2]),
                            float(betas[3]),
                            tau1,
                            tau2,
                        ]
                except Exception:
                    continue

        lower = np.array([-1.0, -1.0, -1.0, -1.0, 0.05, 0.15])
        upper = np.array([1.0, 1.0, 1.0, 1.0, 10.0, 15.0])
        p0_arr = np.clip(np.array(best_p0, dtype=float), lower + 1e-4, upper - 1e-4)

        def residuals(params: np.ndarray) -> np.ndarray:
            return self._nss_formula(t_pts, *params) - r_pts

        try:
            res = least_squares(residuals, p0_arr, bounds=(lower, upper), max_nfev=8000)
            self._nss_params = tuple(float(x) for x in res.x)
        except Exception:
            self._nss_params = tuple(float(x) for x in p0_arr)

        return self._nss_params

    def interpolate_nss(self, target_dus: Union[int, float, np.ndarray, List[int]]) -> Union[float, np.ndarray]:
        """Gera taxas estimadas pelo modelo Nelson-Siegel-Svensson (ANBIMA)."""
        scalar_input = np.ndim(target_dus) == 0
        tgt = np.atleast_1d(np.asarray(target_dus, dtype=float))
        params = self.fit_nss()
        r = self._nss_formula(tgt / 252.0, *params) * 100.0
        return float(r[0]) if scalar_input else r

    def get_nss_metrics(self) -> Dict[str, float]:
        """Retorna parâmetros calibrados e erros de ajuste (RMSE e erro máximo em bps) do NSS."""
        b0, b1, b2, b3, tau1, tau2 = self.fit_nss()
        pred = self._nss_formula(self.du_points / 252.0, b0, b1, b2, b3, tau1, tau2)
        err_bps = (pred - self.rate_points) * 10000.0
        return {
            "beta0": b0 * 100.0,
            "beta1": b1 * 100.0,
            "beta2": b2 * 100.0,
            "beta3": b3 * 100.0,
            "tau1": tau1,
            "tau2": tau2,
            "rmse_bps": float(np.sqrt(np.mean(err_bps ** 2))),
            "max_err_bps": float(np.max(np.abs(err_bps))),
        }

    def interpolate(self, target_dus: Union[int, float, np.ndarray, List[int]], method: str = "flat_forward") -> Union[float, np.ndarray]:
        """Despacha a interpolação para o método escolhido."""
        m = method.lower()
        if m == "flat_forward":
            return self.interpolate_flat_forward(target_dus)
        if m == "pchip":
            return self.interpolate_pchip(target_dus)
        if m == "cubic_spline":
            return self.interpolate_cubic_spline(target_dus)
        if m in {"ns", "nelson_siegel"}:
            return self.interpolate_nelson_siegel(target_dus)
        if m in {"nss", "svensson", "nelson_siegel_svensson"}:
            return self.interpolate_nss(target_dus)
        raise ValueError(f"Método de interpolação desconhecido: {method}")

    # ------------------------------------------------------------------
    # Taxas a Termo (Forward Rates) & Precificação Implícita do COPOM
    # ------------------------------------------------------------------

    def calculate_forward_between(self, du_start: int, du_end: int, method: str = "flat_forward") -> float:
        """
        Calcula a taxa a termo anualizada (% a.a.) entre dois prazos (du_start < du_end).
        F(t1, t2) = [ (1 + R(t2))^(t2/252) / (1 + R(t1))^(t1/252) ]^(252 / (t2 - t1)) - 1
        """
        if du_end <= du_start:
            raise ValueError("O prazo final deve ser estritamente maior que o prazo inicial.")
        r1 = float(self.interpolate(du_start, method=method)) / 100.0
        r2 = float(self.interpolate(du_end, method=method)) / 100.0

        f1 = (1.0 + r1) ** (du_start / 252.0)
        f2 = (1.0 + r2) ** (du_end / 252.0)
        fwd = (f2 / f1) ** (252.0 / (du_end - du_start)) - 1.0
        return float(fwd * 100.0)

    def calculate_forward_curve(
        self,
        grid_dus: np.ndarray,
        step_dus: int = 21,
        method: str = "flat_forward",
    ) -> np.ndarray:
        """
        Calcula a curva de taxas forward 1M (ex: 21 dias úteis à frente).
        Pontos cuja ponta futura ultrapassa o último vértice observado ficam como NaN
        para evitar distorções artificiais na cauda longa.
        """
        grid_arr = np.asarray(grid_dus, dtype=float)
        grid_plus = grid_arr + step_dus

        r_now = np.asarray(self.interpolate(grid_arr, method=method), dtype=float) / 100.0
        r_plus = np.asarray(self.interpolate(grid_plus, method=method), dtype=float) / 100.0

        factors = np.power(1.0 + r_now, grid_arr / 252.0)
        factors_plus = np.power(1.0 + r_plus, grid_plus / 252.0)

        fwd_rates = (np.power(factors_plus / factors, 252.0 / step_dus) - 1.0) * 100.0
        fwd_rates[grid_plus > self.du_points[-1]] = np.nan
        return fwd_rates

    def calculate_copom_pricing(self, max_meetings: int = 8) -> pd.DataFrame:
        """
        Calcula a precificação implícita do mercado DI1 para as próximas reuniões do COPOM.

        Metodologia (escada de juros / step-function entre reuniões):
          - Entre a data de referência e a data de efetividade da 1ª reunião (dia útil seguinte à decisão),
            vigora a taxa Over atual.
          - Entre a efetividade da reunião k e da reunião k+1, a taxa implícita é a taxa forward
            extraída da curva Flat-Forward oficial da B3.
          - A decisão implícita na reunião k é a diferença (em bps) entre a taxa implícita pós-reunião k
            e a taxa vigente imediatamente antes dela.
        """
        try:
            cal = yd.copom.calendario(inicio=self.reference_date)
        except Exception:
            return pd.DataFrame()

        if cal is None or len(cal) == 0:
            return pd.DataFrame()

        # Mantém reuniões futuras cuja efetividade está dentro do horizonte da curva
        meetings: List[Dict[str, Any]] = []
        max_du = int(self.du_points[-1])

        for row in cal.iter_rows(named=True):
            d_dec = row.get("data_decisao")
            d_ef = row.get("data_efetividade")
            if d_dec is None or d_ef is None or d_ef <= self.reference_date:
                continue
            du_ef = yd.du.contar(self.reference_date, d_ef)
            if du_ef is None or du_ef <= 0 or du_ef >= max_du:
                continue
            meetings.append(
                {
                    "data_decisao": d_dec,
                    "data_efetividade": d_ef,
                    "du_efetividade": int(du_ef),
                }
            )
            if len(meetings) >= max_meetings + 1:
                break

        if len(meetings) == 0:
            return pd.DataFrame()

        # Para calcular a taxa implícita após a última reunião da tabela, precisamos de um ponto final
        # (próxima reunião ou +31 DU ~ 45 dias corridos após a última reunião)
        end_dus: List[int] = []
        n_rows = min(len(meetings), max_meetings)
        for i in range(n_rows):
            if i + 1 < len(meetings):
                end_dus.append(meetings[i + 1]["du_efetividade"])
            else:
                end_dus.append(min(meetings[i]["du_efetividade"] + 31, max_du))

        selic_atual_pct = self.selic_over * 100.0
        prev_rate_pct = selic_atual_pct
        out_rows: List[Dict[str, Any]] = []

        for i in range(n_rows):
            m = meetings[i]
            du_ini = m["du_efetividade"]
            du_fim = end_dus[i]
            if du_fim <= du_ini:
                continue

            implied_post_pct = self.calculate_forward_between(du_ini, du_fim, method="flat_forward")
            delta_bps = (implied_post_pct - prev_rate_pct) * 100.0
            acum_bps = (implied_post_pct - selic_atual_pct) * 100.0

            out_rows.append(
                {
                    "reuniao": f"COPOM {m['data_decisao'].strftime('%b/%y')}",
                    "data_decisao": m["data_decisao"],
                    "data_efetividade": m["data_efetividade"],
                    "du": du_ini,
                    "taxa_implicita_pct": implied_post_pct,
                    "decisao_implicita_bps": delta_bps,
                    "acumulado_bps": acum_bps,
                }
            )
            prev_rate_pct = implied_post_pct

        return pd.DataFrame(out_rows)

    # ------------------------------------------------------------------
    # Indicadores de Inclinação, Butterfly & Vértices de Destaque
    # ------------------------------------------------------------------

    def calculate_curve_spreads(self) -> Dict[str, Dict[str, float]]:
        """Calcula inclinações clássicas (2s10s, 1s5s, 1s3s) e Butterfly 2s5s10s em bps (+ variação vs D-1)."""
        r1 = float(self.interpolate_flat_forward(252))
        r2 = float(self.interpolate_flat_forward(504))
        r3 = float(self.interpolate_flat_forward(756))
        r5 = float(self.interpolate_flat_forward(1260))
        r10 = float(self.interpolate_flat_forward(2520))

        d1_1 = float(self.interpolate_d1_flat_forward(252))
        d1_2 = float(self.interpolate_d1_flat_forward(504))
        d1_3 = float(self.interpolate_d1_flat_forward(756))
        d1_5 = float(self.interpolate_d1_flat_forward(1260))
        d1_10 = float(self.interpolate_d1_flat_forward(2520))

        def _pack(val_pct: float, d1_pct: float) -> Dict[str, float]:
            val_bps = val_pct * 100.0
            delta = (val_pct - d1_pct) * 100.0 if not np.isnan(d1_pct) else 0.0
            return {"bps": val_bps, "delta_d1_bps": delta}

        return {
            "2s10s": _pack(r10 - r2, d1_10 - d1_2),
            "1s5s": _pack(r5 - r1, d1_5 - d1_1),
            "1s3s": _pack(r3 - r1, d1_3 - d1_1),
            "butterfly_2_5_10": _pack(2.0 * r5 - r2 - r10, 2.0 * d1_5 - d1_2 - d1_10),
        }

    def get_highlight_tickers(self) -> set[str]:
        """Seleciona dinamicamente contratos de referência (DI Over + principais DI1F) sem anos hardcoded."""
        highlights = {"DI Over"}
        f_df = self.vertices[self.vertices["ticker"].astype(str).str.startswith("DI1F")].sort_values("du")
        if len(f_df) == 0:
            return highlights

        ref_year = self.reference_date.year
        picked_years: List[int] = []
        for _, row in f_df.iterrows():
            yr = row["vencimento"].year
            dist = yr - ref_year
            if dist <= 5:
                highlights.add(row["ticker"])
                picked_years.append(yr)
            elif not picked_years or (yr - picked_years[-1]) >= 2:
                highlights.add(row["ticker"])
                picked_years.append(yr)

        # Sempre inclui o último contrato F da curva
        highlights.add(f_df.iloc[-1]["ticker"])
        return highlights

    def _du_to_brazil_dates(self, dus: np.ndarray) -> List[dt.date]:
        """Converte um array de dias úteis em datas reais usando o calendário oficial brasileiro (ANBIMA/B3)."""
        try:
            shifted = yd.du.deslocar(self.reference_date, [int(d) for d in dus])
            dates = shifted.to_list() if hasattr(shifted, "to_list") else list(shifted)
            if len(dates) == len(dus) and all(d is not None for d in dates):
                return dates
        except Exception:
            pass

        # Fallback usando lista de feriados do pyield no CustomBusinessDay
        ref_ts = pd.Timestamp(self.reference_date)
        try:
            holidays = yd.du.feriados_br.ATUAIS
        except Exception:
            holidays = []
        cbd = pd.offsets.CustomBusinessDay(holidays=holidays)
        return [(ref_ts + int(d) * cbd).date() for d in dus]

    def generate_interpolated_grid(self, max_du: Optional[int] = None, step: int = 5) -> pd.DataFrame:
        """Gera um grid contínuo de dias úteis com todos os métodos de interpolação e datas reais brasileiras."""
        if max_du is None:
            max_du = int(self.du_points[-1])

        grid = np.arange(1, max_du + 1, step, dtype=int)
        if grid[-1] != max_du:
            grid = np.append(grid, max_du)

        ff = self.interpolate_flat_forward(grid)
        pchip = self.interpolate_pchip(grid)
        cs = self.interpolate_cubic_spline(grid)
        ns = self.interpolate_nelson_siegel(grid)
        nss = self.interpolate_nss(grid)
        fwd_1m = self.calculate_forward_curve(grid, step_dus=21, method="flat_forward")
        b_dates = self._du_to_brazil_dates(grid)

        return pd.DataFrame(
            {
                "du": grid,
                "data_estimada": pd.to_datetime(b_dates),
                "flat_forward": ff,
                "pchip": pchip,
                "cubic_spline": cs,
                "nelson_siegel": ns,
                "nss": nss,
                "forward_1m": fwd_1m,
            }
        )
