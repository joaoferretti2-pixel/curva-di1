# Monitor Quantitativo e Interpolação da Curva de Juros DI1 (B3)

[![Abrir Dashboard Online](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://curva-di1.streamlit.app/)

🔗 **Acesso direto ao dashboard online:** https://curva-di1.streamlit.app/

Aplicação em Python para coleta de dados de mercado da **B3** e **Banco Central**, contagem oficial de dias úteis (**DU/252** com calendário ANBIMA/B3), interpolação avançada da Estrutura a Termo das Taxas de Juros (**Curva Pré**), precificação implícita do **COPOM** e comparação histórica de curvas em tempo real.

---

## 🚀 Como Executar

### 1. Dashboard Interativo Web (Streamlit + Plotly)
Ideal para análise completa, filtros de liquidez, comparação histórica, precificação do COPOM, calculadora com PU/DV01/Forward e exportação em CSV:

```bash
streamlit run app.py
```
Ou dê um duplo clique em `iniciar_dashboard.bat` (abre em `http://localhost:8501`).

**Recursos do Dashboard:**
- 🔄 **Auto-Refresh reativo** (10s, 15s, 30s, 60s ou manual) com status de pregão (**Aberto / Fechado**) e horário de Brasília (**BRT**), incluindo fallback automático para o último ajuste oficial B3 em fins de semana/feriados.
- 💧 **Filtros de Liquidez:** filtre por contratos com negócios hoje, volume mínimo ou apenas vencimentos de Janeiro (`DI1F`).
- 📊 **5 Modelos de Interpolação:** Flat-Forward (oficial B3), **Nelson-Siegel-Svensson (padrão ANBIMA)**, Monotone Spline (PCHIP), Cubic Spline Natural, Nelson-Siegel (NS) e Curva Forward 1M (21 DU).
- 🕰️ **Comparação Histórica:** sobreponha a curva de 1 semana atrás, 1 mês atrás, 3 meses atrás ou qualquer data histórica oficial da B3.
- 🏛️ **Precificação Implícita do COPOM:** calcula quantos bps de corte/alta o mercado precifica em cada reunião futura usando o calendário oficial do BCB.
- 📐 **Indicadores de Mesa:** inclinações (`2A × 10A`, `1A × 5A`), `Butterfly (2/5/10A)` e erro de calibração (`RMSE` em bps) dos modelos paramétricos.
- 🧮 **Calculadora Completa:** taxa spot (por DU ou Data Futura), **PU teórico (base R$ 100k)**, **DV01 por contrato e por posição**, Duration Modificada e **Taxa Forward entre quaisquer duas datas/prazos**.
- 📈 **Evolução Intradia:** acompanha a trajetória de contratos escolhidos durante a sessão aberta.
- 📋 **Tabela & Exportação:** vértices DI1 com `DV01`, `PU`, liquidez e download em CSV (tanto dos vértices quanto da curva interpolada).

---

### 2. Publicar Online pelo GitHub (Streamlit Community Cloud)
1. Envie os arquivos do projeto (`app.py`, `di_curve.py`, `requirements.txt` e `.streamlit/config.toml`) para o seu repositório no GitHub.
2. Acesse [share.streamlit.io](https://share.streamlit.io) e conecte sua conta GitHub.
3. Clique em **Create app**, selecione o repositório, a branch (`main`) e informe `app.py` em **Main file path**.
4. Clique em **Deploy** para gerar seu link público ou privado.

---

### 3. Janela Desktop Nativa (Matplotlib Multi-Thread)
Monitor desktop leve com coleta em thread em segundo plano (sem travar a interface):

```bash
python live_chart.py
```
Opções disponíveis:
```bash
python live_chart.py --intervalo 30
python live_chart.py --eixo du
python live_chart.py --apenas-negociados --volume-minimo 100
python live_chart.py --apenas-janeiro
```
Ou dê um duplo clique em `iniciar_grafico_live.bat`.

---

## 📐 Metodologias e Convenções de Mercado

1. **Convenção de Dias Úteis (DU/252):**
   - Calendário oficial brasileiro de feriados nacionais (ANBIMA / B3) via `pyield`.
   - Capitalização exponencial: $(1 + R)^{DU / 252}$ e $PU = \frac{100.000}{(1 + R)^{DU/252}}$.

2. **Flat-Forward (Convenção Oficial B3 / ANBIMA):**
   - Interpolação linear em $\ln\left[(1 + R)^{DU/252}\right]$, garantindo taxa a termo constante entre vértices adjacentes e ausência de arbitragem.

3. **Nelson-Siegel-Svensson (NSS — Padrão ANBIMA):**
   - Modelo paramétrico com 6 parâmetros ($\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2$) que captura nível, inclinação e dupla curvatura na ETTJ brasileira.

4. **Precificação Implícita do COPOM:**
   - Extração das taxas *forward* entre as datas de efetividade das reuniões oficiais do COPOM divulgadas pelo Banco Central.

---

## 📁 Estrutura dos Arquivos

| Arquivo | Descrição |
| :--- | :--- |
| `di_curve.py` | Motor quantitativo (`DICurve`), coleta B3/BCB, histórico, filtros de liquidez, 5 interpoladores, COPOM e risco (PU/DV01). |
| `app.py` | Dashboard interativo completo em Streamlit + Plotly. |
| `live_chart.py` | Monitor gráfico desktop em Matplotlib com coleta assíncrona multi-thread. |
| `.streamlit/config.toml` | Configuração nativa de tema dark do Streamlit. |
| `requirements.txt` | Dependências Python para execução local e deploy no Streamlit Cloud. |
