"""
Gráfico Interativo de Atualização Automática da Curva de Juros DI (DI1 Futuros B3)
================================================================================
Executa uma janela gráfica nativa (Matplotlib) com coleta em thread em segundo
plano (sem travar a interface) e atualização periódica automática.

Inclui:
  - Flat-Forward (Padrão B3), Nelson-Siegel-Svensson (ANBIMA) e PCHIP
  - Rótulos e intervalo de anos 100% dinâmicos (sem anos fixos no código)
  - Filtros de liquidez opcionais por linha de comando
  - Indicação de pregão aberto/fechado e horário de Brasília (BRT)

Execução:
    python live_chart.py
    python live_chart.py --intervalo 30
    python live_chart.py --eixo du
    python live_chart.py --apenas-negociados --volume-minimo 100
"""

import argparse
import queue
import threading
import time
from typing import Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

from di_curve import DICurve, get_brasilia_now


def parse_args():
    parser = argparse.ArgumentParser(description="Curva DI1 B3 com Atualização Automática")
    parser.add_argument(
        "--intervalo",
        type=int,
        default=15,
        help="Intervalo de atualização em segundos (padrão: 15s)",
    )
    parser.add_argument(
        "--eixo",
        type=str,
        default="data",
        choices=["data", "du"],
        help="Tipo de eixo principal: 'data' (anos de vencimento) ou 'du' (dias úteis)",
    )
    parser.add_argument(
        "--apenas-negociados",
        action="store_true",
        help="Mantém apenas contratos que tiveram negócios no pregão atual",
    )
    parser.add_argument(
        "--apenas-janeiro",
        action="store_true",
        help="Mantém apenas contratos de vencimento em Janeiro (DI1F)",
    )
    parser.add_argument(
        "--volume-minimo",
        type=int,
        default=0,
        help="Volume mínimo negociado em contratos para exibir o vértice",
    )
    return parser.parse_args()


class LiveDICurvePlot:
    def __init__(
        self,
        interval_seconds: int = 15,
        axis_mode: str = "data",
        only_traded_today: bool = False,
        only_january: bool = False,
        min_volume: int = 0,
    ):
        self.interval_seconds = max(5, int(interval_seconds))
        self.axis_mode = axis_mode
        self.only_traded_today = only_traded_today
        self.only_january = only_january
        self.min_volume = max(0, int(min_volume))

        self.curve: Optional[DICurve] = None
        self.grid: Optional[pd.DataFrame] = None

        # Fila e controle de thread para busca assíncrona (não congela a janela)
        self._data_queue: queue.Queue[Tuple[DICurve, pd.DataFrame]] = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Estilo visual dark moderno
        plt.style.use("dark_background")
        self.fig, (self.ax_curve, self.ax_spread) = plt.subplots(
            2,
            1,
            figsize=(13.5, 8.2),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
        )
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("Curva DI1 Futuros B3 — Monitor Quantitativo")

        self.fig.patch.set_facecolor("#0e1117")
        self.ax_curve.set_facecolor("#161b22")
        self.ax_spread.set_facecolor("#161b22")
        self.ax_top = None

        # Encerra a thread corretamente ao fechar a janela
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _on_close(self, _event):
        self._stop_event.set()

    def _fetch_once(self) -> Optional[Tuple[DICurve, pd.DataFrame]]:
        now_str = get_brasilia_now().strftime("%H:%M:%S")
        print(f"[{now_str} BRT] Buscando cotações de DI1 B3...", end=" ", flush=True)
        try:
            raw_curve = DICurve.fetch_market_data()
            curve = raw_curve.filter_vertices(
                only_traded_today=self.only_traded_today,
                min_volume=self.min_volume,
                only_january=self.only_january,
            )
            grid = curve.generate_interpolated_grid(step=5)
            print(f"OK ({len(curve.vertices)} vértices | {curve.source_mode}).")
            return curve, grid
        except Exception as exc:
            print(f"Erro na coleta: {exc}")
            return None

    def _background_fetcher(self):
        """Worker thread que busca dados periodicamente sem bloquear o loop gráfico do Matplotlib."""
        while not self._stop_event.is_set():
            result = self._fetch_once()
            if result is not None:
                # Descarta snapshot antigo se a UI ainda não consumiu
                while not self._data_queue.empty():
                    try:
                        self._data_queue.get_nowait()
                    except queue.Empty:
                        break
                self._data_queue.put(result)

            # Aguarda o intervalo checando o evento de parada para saída imediata
            self._stop_event.wait(self.interval_seconds)

    def _setup_axes(self):
        self.ax_curve.set_ylabel("Taxa (% a.a.)", fontsize=11, color="#c9d1d9", fontweight="bold")
        self.ax_curve.grid(True, linestyle="--", alpha=0.25, color="#8b949e")

        if self.axis_mode == "data":
            self.ax_spread.set_xlabel("Ano de Vencimento do Contrato", fontsize=11, color="#c9d1d9", fontweight="bold")
        else:
            self.ax_spread.set_xlabel("Prazo em Dias Úteis (DU/252)", fontsize=11, color="#c9d1d9", fontweight="bold")

        self.ax_spread.set_ylabel("Δ Spread (bps)", fontsize=10, color="#c9d1d9", fontweight="bold")
        self.ax_spread.grid(True, linestyle="--", alpha=0.25, color="#8b949e")
        self.ax_spread.axhline(0, color="#8b949e", linestyle="-", linewidth=0.8, alpha=0.7)

    def _redraw(self, curve: DICurve, grid: pd.DataFrame):
        self.ax_curve.clear()
        self.ax_spread.clear()
        if self.ax_top is not None:
            self.ax_top.remove()
            self.ax_top = None

        self._setup_axes()

        df_v = curve.vertices.copy()
        df_v["data_dt"] = pd.to_datetime(df_v["vencimento"])

        df_grid = grid.copy()
        df_grid["data_dt"] = pd.to_datetime(df_grid["data_estimada"])

        x_grid = df_grid["data_dt"] if self.axis_mode == "data" else df_grid["du"]
        x_v = df_v["data_dt"] if self.axis_mode == "data" else df_v["du"]

        # 1. Curvas interpoladas
        self.ax_curve.plot(
            x_grid,
            df_grid["flat_forward"],
            label="Flat-Forward (Padrão B3)",
            color="#58a6ff",
            linewidth=2.4,
            zorder=3,
        )
        self.ax_curve.plot(
            x_grid,
            df_grid["nss"],
            label="Svensson NSS (ANBIMA)",
            color="#f778ba",
            linewidth=2.0,
            linestyle="--",
            alpha=0.92,
            zorder=3,
        )
        self.ax_curve.plot(
            x_grid,
            df_grid["pchip"],
            label="Monotone Spline (PCHIP)",
            color="#3fb950",
            linewidth=1.6,
            linestyle=":",
            alpha=0.85,
            zorder=2,
        )

        # 2. Ajuste Anterior (D-1)
        valid_ant = df_v[df_v["preco_ajuste_anterior"].notna()]
        if len(valid_ant) > 1:
            x_ant = valid_ant["data_dt"] if self.axis_mode == "data" else valid_ant["du"]
            self.ax_curve.plot(
                x_ant,
                valid_ant["preco_ajuste_anterior"],
                label="Ajuste Anterior (D-1)",
                color="#8b949e",
                linewidth=1.3,
                linestyle="-.",
                alpha=0.7,
                zorder=2,
            )

        # 3. Vértices DI1 de mercado
        self.ax_curve.scatter(
            x_v,
            df_v["taxa"],
            color="#f85149",
            edgecolors="#ffffff",
            s=46,
            zorder=5,
            label="Vértices DI1 Futuros",
        )

        # 4. Destaques dinâmicos dos principais contratos de Janeiro (sem anos fixos)
        highlight_tickers = curve.get_highlight_tickers()
        for _, row in df_v.iterrows():
            if row["ticker"] in highlight_tickers:
                x_pt = row["data_dt"] if self.axis_mode == "data" else row["du"]
                self.ax_curve.axvline(x_pt, color="#30363d", linestyle="--", linewidth=0.8, zorder=1)
                self.ax_spread.axvline(x_pt, color="#30363d", linestyle="--", linewidth=0.8, zorder=1)

                ano_str = row["vencimento"].strftime("%Y") if row["ticker"] != "DI Over" else "Hoje"
                label_txt = f"{row['ticker']}\n({ano_str})\n{row['taxa']:.2f}%"

                self.ax_curve.annotate(
                    label_txt,
                    xy=(x_pt, row["taxa"]),
                    xytext=(0, 14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.4,
                    color="#f0f6fc",
                    weight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="#21262d",
                        edgecolor="#58a6ff",
                        alpha=0.85,
                        linewidth=0.8,
                    ),
                    zorder=6,
                )

        # Formatação do eixo X
        if self.axis_mode == "data":
            self.ax_curve.xaxis.set_major_locator(mdates.YearLocator(base=1))
            self.ax_curve.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            self.ax_curve.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 7]))

            self.ax_top = self.ax_curve.twiny()
            self.ax_top.set_xlim(self.ax_curve.get_xlim())
            key_f = df_v[df_v["ticker"].isin(highlight_tickers)].iloc[::2]
            if len(key_f) > 0:
                self.ax_top.set_xticks(key_f["data_dt"])
                self.ax_top.set_xticklabels([f"{row['du']} DU" for _, row in key_f.iterrows()], fontsize=8, color="#8b949e")
            self.ax_top.set_xlabel("Prazo em Dias Úteis (DU/252)", fontsize=9, color="#8b949e", labelpad=6)

        # Título dinâmico (ano mínimo e máximo reais, status de pregão e métricas de inclinação)
        min_yr = curve.reference_date.year
        max_yr = int(df_v["data_dt"].dt.year.max())
        mkt_status = "Pregão Aberto" if curve.market_open else "Mercado Fechado"
        spreads = curve.calculate_curve_spreads()
        s_2s10s = spreads["2s10s"]["bps"]
        nss_rmse = curve.get_nss_metrics()["rmse_bps"]

        title_text = (
            f"Curva de Juros DI1 B3 ({min_yr}–{max_yr}) | {mkt_status} | "
            f"Ref: {curve.reference_date.strftime('%d/%m/%Y')} | BRT {curve.timestamp.strftime('%H:%M:%S')}\n"
            f"DI Over: {curve.selic_over * 100:.2f}% | 2A×10A: {s_2s10s:+.0f} bps | "
            f"RMSE NSS: {nss_rmse:.1f} bps | Vértices: {len(df_v)} | Refresh: {self.interval_seconds}s"
        )
        self.ax_curve.set_title(title_text, fontsize=11.5, color="#f0f6fc", pad=14, weight="bold")
        self.ax_curve.legend(loc="upper right", framealpha=0.45, fontsize=9)
        self.ax_curve.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}%"))

        # 5. Painel Inferior: Spread em bps vs D-1 (padrão renda fixa: alta de taxa = vermelho)
        df_spread = df_v[df_v["spread_bps"].notna()].copy()
        if len(df_spread) > 0:
            colors = ["#f85149" if s >= 0 else "#3fb950" for s in df_spread["spread_bps"]]
            x_sp = df_spread["data_dt"] if self.axis_mode == "data" else df_spread["du"]
            bar_w = pd.Timedelta(days=35) if self.axis_mode == "data" else np.maximum(15, df_spread["du"] * 0.03)

            self.ax_spread.bar(
                x_sp,
                df_spread["spread_bps"],
                width=bar_w,
                color=colors,
                alpha=0.78,
                edgecolor="#ffffff",
                linewidth=0.4,
            )
            max_s = max(5.0, abs(float(df_spread["spread_bps"].max())), abs(float(df_spread["spread_bps"].min())))
            self.ax_spread.set_ylim(-max_s * 1.3, max_s * 1.3)
            self.ax_spread.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.0f}"))

        self.fig.tight_layout()

    def _poll_queue(self, _frame):
        """Chamado periodicamente pelo FuncAnimation; só redesenha quando há novo snapshot pronto."""
        try:
            curve, grid = self._data_queue.get_nowait()
        except queue.Empty:
            return
        self.curve = curve
        self.grid = grid
        self._redraw(curve, grid)

    def run(self):
        # Primeira carga síncrona rápida para abrir a janela já preenchida
        initial = self._fetch_once()
        if initial is not None:
            self.curve, self.grid = initial
            self._redraw(self.curve, self.grid)

        # Inicia thread em segundo plano para as próximas coletas
        self._worker_thread = threading.Thread(target=self._background_fetcher, daemon=True)
        self._worker_thread.start()

        # Polling leve a cada 500ms para manter a janela 100% responsiva (zoom/pan sem travar)
        _ = FuncAnimation(self.fig, self._poll_queue, interval=500, cache_frame_data=False)
        try:
            plt.show()
        finally:
            self._stop_event.set()
            if self._worker_thread is not None and self._worker_thread.is_alive():
                time.sleep(0.05)


if __name__ == "__main__":
    args = parse_args()
    print("=" * 74)
    print(" MONITOR EM TEMPO REAL DA CURVA DE JUROS DI1 (B3) — MULTI-THREAD ")
    print(f" Modo do Eixo: {args.eixo.upper()} | Intervalo: {args.intervalo}s")
    print(f" Filtros: negociados={args.apenas_negociados}, janeiro={args.apenas_janeiro}, vol_min={args.volume_minimo}")
    print(" Feche a janela gráfica para encerrar.")
    print("=" * 74)

    plotter = LiveDICurvePlot(
        interval_seconds=args.intervalo,
        axis_mode=args.eixo,
        only_traded_today=args.apenas_negociados,
        only_january=args.apenas_janeiro,
        min_volume=args.volume_minimo,
    )
    plotter.run()
