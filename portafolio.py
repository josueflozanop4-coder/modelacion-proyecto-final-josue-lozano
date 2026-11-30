# -*- coding: utf-8 -*-
"""
Aplicación Streamlit - Modelación y Optimización de Portafolio Mexicano (70/30)
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. CONFIGURACIÓN DE PÁGINA Y ESTILOS
# ==========================================
st.set_page_config(
    page_title="Modelación Portafolio Mexicano (70/30)",
    page_icon="📈",
    layout="wide"
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

st.title("📈 Modelación de Portafolio Mexicano: 70% Acciones + 30% CETES")
st.markdown(
    "Análisis histórico, macro-simulación de **Sharpe Ratio** y Línea de Mercado de Capitales (**CML**) "
    "para periodos de 1, 2 y 3 años."
)

# ==========================================
# 2. PARÁMETROS GENERALES (SIDEBAR)
# ==========================================
st.sidebar.header("⚙️ Parámetros Generales")

empresas_default = ["AMXB.MX", "BIMBOA.MX", "CEMEXCPO.MX", "KIMBERA.MX", "WALMEX.MX"]
empresas = st.sidebar.multiselect(
    "Empresas (BMV)",
    options=empresas_default,
    default=empresas_default
)

if len(empresas) < 2:
    st.warning("Selecciona al menos **2 empresas** para calcular covarianzas y portafolios.")
    st.stop()

fecha_fin = pd.to_datetime(
    st.sidebar.date_input("Fecha final de análisis", value=pd.to_datetime("2026-09-18"))
)

semilla_aleatoria = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)

st.sidebar.subheader("Ponderación Combinada")
ponderacion_acciones = st.sidebar.slider("Peso Acciones (%)", min_value=10, max_value=95, value=70, step=5) / 100.0
ponderacion_cetes = round(1.0 - ponderacion_acciones, 4)
st.sidebar.caption(f"Peso CETES asignado automáticamente: **{ponderacion_cetes * 100:.0f}%**")

st.sidebar.subheader("Macro-Simulación Monte Carlo")
num_bloques = st.sidebar.number_input("Número de bloques", min_value=50, max_value=2000, value=1000, step=50)
sims_por_bloque = st.sidebar.number_input("Simulaciones por bloque", min_value=500, max_value=10000, value=5000, step=500)
n_puntos_nube = st.sidebar.number_input("Puntos en nube interactiva (Plotly)", min_value=500, max_value=8000, value=3000, step=500)

periodos = {
    "1 Año": fecha_fin - pd.DateOffset(years=1),
    "2 Años": fecha_fin - pd.DateOffset(years=2),
    "3 Años": fecha_fin - pd.DateOffset(years=3),
}

# Rangos históricos de CETES (%) para la distribución triangular
tasas_cetes_triangular = {
    "1 Año":  {"min": 6.13, "moda": 6.81, "max": 7.47},
    "2 Años": {"min": 6.13, "moda": 6.81, "max": 10.40},
    "3 Años": {"min": 6.13, "moda": 11.00, "max": 11.30},
}


# ==========================================
# FUNCIONES CACHEADAS DE DATOS Y SIMULACIÓN
# ==========================================
@st.cache_data(show_spinner=False)
def descargar_precios(tickers: tuple, inicio_str: str, fin_str: str) -> pd.DataFrame:
    data = yf.download(list(tickers), start=inicio_str, end=fin_str, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"]
    else:
        closes = data[["Close"]] if "Close" in data else data
    return closes.dropna(how="all").ffill().dropna()


@st.cache_data(show_spinner=False)
def ejecutar_macro_simulacion(
    tickers: tuple,
    fecha_fin_str: str,
    ponderacion_acc: float,
    ponderacion_cet: float,
    n_bloques: int,
    n_sims_bloque: int,
    seed: int,
):
    np.random.seed(seed)
    f_fin = pd.to_datetime(fecha_fin_str)
    periodos_local = {
        "1 Año": f_fin - pd.DateOffset(years=1),
        "2 Años": f_fin - pd.DateOffset(years=2),
        "3 Años": f_fin - pd.DateOffset(years=3),
    }

    df_pesos = pd.DataFrame({"Empresa / Activo": list(tickers)})
    resumen_periodos = {}
    num_activos = len(tickers)

    for periodo, f_inicio in periodos_local.items():
        datos_p = descargar_precios(tickers, f_inicio.strftime("%Y-%m-%d"), f_fin.strftime("%Y-%m-%d"))
        r_log = np.log(datos_p / datos_p.shift(1)).dropna()
        cov_anual = r_log.cov() * 252
        rend_anual = r_log.mean() * 252

        c_min = tasas_cetes_triangular[periodo]["min"] / 100.0
        c_moda = tasas_cetes_triangular[periodo]["moda"] / 100.0
        c_max = tasas_cetes_triangular[periodo]["max"] / 100.0

        maximos_locales_sharpe = np.zeros(n_bloques)
        mejores_pesos_por_bloque = np.zeros((n_bloques, num_activos))
        mejores_rf_por_bloque = np.zeros(n_bloques)
        mejores_rend_por_bloque = np.zeros(n_bloques)
        mejores_vol_por_bloque = np.zeros(n_bloques)

        for b in range(n_bloques):
            rf_simuladas = np.random.triangular(left=c_min, mode=c_moda, right=c_max, size=n_sims_bloque)

            pesos_sim = np.random.random((n_sims_bloque, num_activos))
            pesos_sim /= pesos_sim.sum(axis=1, keepdims=True)

            rend_acciones_sim = np.dot(pesos_sim, rend_anual.values)
            var_acciones_sim = np.einsum("ij,jk,ik->i", pesos_sim, cov_anual.values, pesos_sim)
            vol_acciones_sim = np.sqrt(np.maximum(var_acciones_sim, 1e-12))

            rend_comb_sim = (ponderacion_acc * rend_acciones_sim) + (ponderacion_cet * rf_simuladas)
            vol_comb_sim = ponderacion_acc * vol_acciones_sim

            sharpe_comb_sim = (rend_comb_sim - rf_simuladas) / vol_comb_sim

            idx_max_local = int(np.argmax(sharpe_comb_sim))
            maximos_locales_sharpe[b] = sharpe_comb_sim[idx_max_local]
            mejores_pesos_por_bloque[b, :] = pesos_sim[idx_max_local, :]
            mejores_rf_por_bloque[b] = rf_simuladas[idx_max_local]
            mejores_rend_por_bloque[b] = rend_comb_sim[idx_max_local]
            mejores_vol_por_bloque[b] = vol_comb_sim[idx_max_local]

        idx_max_global = int(np.argmax(maximos_locales_sharpe))
        pesos_optimos_raw = mejores_pesos_por_bloque[idx_max_global, :]

        pesos_decimales = np.round(pesos_optimos_raw * 100, 2)
        dif = round(100.0 - float(pesos_decimales.sum()), 2)
        if dif != 0.0:
            pesos_decimales[int(np.argmax(pesos_decimales))] = round(
                pesos_decimales[int(np.argmax(pesos_decimales))] + dif, 2
            )

        pesos_finales_comb = (pesos_decimales / 100.0) * ponderacion_acc * 100.0
        df_pesos[f"Peso {periodo} (%)"] = np.round(pesos_finales_comb, 2)

        resumen_periodos[periodo] = {
            "Max_Sharpe_Global": float(maximos_locales_sharpe[idx_max_global]),
            "Tasa_CETES_Optima (%)": float(mejores_rf_por_bloque[idx_max_global] * 100.0),
            "Rendimiento_Comb (%)": float(mejores_rend_por_bloque[idx_max_global] * 100.0),
            "Volatilidad_Comb (%)": float(mejores_vol_por_bloque[idx_max_global] * 100.0),
            "Vector_1000_Maximos": maximos_locales_sharpe,
            "Volatilidad_Bloques": mejores_vol_por_bloque,
            "Rendimiento_Bloques": mejores_rend_por_bloque,
            "Rf_Bloques": mejores_rf_por_bloque,
            "Pesos_Decimales_100": pesos_decimales,
        }

    fila_cetes = {"Empresa / Activo": "CETES (28 días)"}
    for periodo in ["1 Año", "2 Años", "3 Años"]:
        fila_cetes[f"Peso {periodo} (%)"] = round(ponderacion_cet * 100.0, 2)

    df_pesos = pd.concat([df_pesos, pd.DataFrame([fila_cetes])], ignore_index=True)

    df_metricas = pd.DataFrame({
        "Periodo Histórico": list(resumen_periodos.keys()),
        "Máximo Sharpe Total": [v["Max_Sharpe_Global"] for v in resumen_periodos.values()],
        "Tasa CETES Usada (%)": [v["Tasa_CETES_Optima (%)"] for v in resumen_periodos.values()],
        "Rend. Esperado Comb. (%)": [v["Rendimiento_Comb (%)"] for v in resumen_periodos.values()],
        "Volatilidad Comb. (%)": [v["Volatilidad_Comb (%)"] for v in resumen_periodos.values()],
    })

    return df_pesos, df_metricas, resumen_periodos


# ==========================================
# PESTAÑAS PRINCIPALES
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "📊 1. Análisis Histórico por Periodo",
    "🚀 2. Macro-Simulación Sharpe (70/30)",
    "🎞️ 3. Animación Interactiva CML (Plotly)",
])

# ------------------------------------------
# TAB 1: ANÁLISIS HISTÓRICO
# ------------------------------------------
with tab1:
    st.header("Análisis Histórico y Matriz de Covarianza")
    periodo_sel = st.selectbox("Selecciona el periodo histórico a inspeccionar:", list(periodos.keys()), key="tab1_periodo")
    f_inicio_sel = periodos[periodo_sel]

    st.caption(f"Rango: **{f_inicio_sel.strftime('%Y-%m-%d')}** a **{fecha_fin.strftime('%Y-%m-%d')}**")

    with st.spinner(f"Descargando datos para {periodo_sel}..."):
        datos_hist = descargar_precios(tuple(empresas), f_inicio_sel.strftime("%Y-%m-%d"), fecha_fin.strftime("%Y-%m-%d"))

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Primeras filas de precios de cierre")
        st.dataframe(datos_hist.head(), use_container_width=True)
    with col_b:
        st.subheader("Resumen estadístico de precios")
        st.dataframe(datos_hist.describe(), use_container_width=True)

    # Gráfico 1: Precios reescalados Base 100
    st.subheader("Rendimiento Relativo (Base 100)")
    fig_base100, ax_b = plt.subplots(figsize=(12, 5))
    for col in datos_hist.columns:
        serie_limpia = datos_hist[col].dropna()
        if not serie_limpia.empty:
            serie_norm = (datos_hist[col] / serie_limpia.iloc[0]) * 100.0
            ax_b.plot(datos_hist.index, serie_norm, label=col, linewidth=1.6)

    ax_b.set_title(f"Rendimiento Relativo (Base 100) - {periodo_sel}", fontsize=14, fontweight="bold")
    ax_b.set_xlabel("Fecha", fontsize=11)
    ax_b.set_ylabel("Valor Normalizado (Base 100)", fontsize=11)
    ax_b.legend(title="Empresas", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax_b.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_base100)
    plt.close(fig_base100)

    # Matriz de covarianza anualizada
    rend_log_hist = np.log(datos_hist / datos_hist.shift(1)).dropna()
    cov_anualizada_hist = rend_log_hist.cov() * 252

    st.subheader("Matriz de Covarianza Anualizada")
    col_cov1, col_cov2 = st.columns([1, 1.2])
    with col_cov1:
        st.dataframe(cov_anualizada_hist.style.format("{:.6f}"), use_container_width=True)
    with col_cov2:
        fig_hm, ax_hm = plt.subplots(figsize=(7, 5))
        sns.heatmap(cov_anualizada_hist, annot=True, cmap="YlGnBu", fmt=".4f", ax=ax_hm)
        ax_hm.set_title(f"Matriz de Covarianza Anualizada ({periodo_sel})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

# ------------------------------------------
# TAB 2: MACRO-SIMULACIÓN
# ------------------------------------------
with tab2:
    st.header(f"Macro-Simulación Sharpe Ratio ({ponderacion_acciones*100:.0f}% Acciones / {ponderacion_cetes*100:.0f}% CETES)")

    with st.spinner("Ejecutando macro-simulación Monte Carlo..."):
        df_pesos_macro, df_metricas_macro, resumen_macro_periodos = ejecutar_macro_simulacion(
            tuple(empresas),
            fecha_fin.strftime("%Y-%m-%d"),
            ponderacion_acciones,
            ponderacion_cetes,
            int(num_bloques),
            int(sims_por_bloque),
            int(semilla_aleatoria),
        )

    st.subheader("Resumen de Métricas del Máximo Global Absoluto")
    st.dataframe(df_metricas_macro, use_container_width=True)

    st.subheader("Distribución Final de Pesos Combinados")
    st.dataframe(df_pesos_macro, use_container_width=True)

    # Gráfico comparativo de rendimientos esperados
    st.subheader("Comparativa de Rendimientos Esperados por Periodo")
    fig_rend, ax_r = plt.subplots(figsize=(10, 5.5))
    col_rend = df_metricas_macro.columns[3]
    bar_r = sns.barplot(
        x="Periodo Histórico",
        y=col_rend,
        data=df_metricas_macro,
        palette="viridis",
        hue="Periodo Histórico",
        legend=False,
        ax=ax_r,
    )
    ax_r.set_title("Comparativa de Rendimientos Esperados por Periodo", fontsize=13, fontweight="bold")
    ax_r.set_xlabel("Periodo Histórico", fontsize=11)
    ax_r.set_ylabel("Rendimiento Esperado Anual (%)", fontsize=11)
    max_y = float(df_metricas_macro[col_rend].max())
    ax_r.set_ylim(0, max_y + 5 if max_y > 0 else 10)

    for p in bar_r.patches:
        h = p.get_height()
        ax_r.annotate(
            f"{h:.2f}%",
            (p.get_x() + p.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )
    plt.tight_layout()
    st.pyplot(fig_rend)
    plt.close(fig_rend)

    # Gráfico de barras agrupadas de asignación de activos
    st.subheader("Comparativa de Asignación de Activos (Pesos %)")
    df_melted = pd.melt(
        df_pesos_macro,
        id_vars=["Empresa / Activo"],
        value_vars=["Peso 1 Año (%)", "Peso 2 Años (%)", "Peso 3 Años (%)"],
        var_name="Periodo",
        value_name="Ponderación (%)",
    )
    df_melted["Periodo"] = df_melted["Periodo"].str.replace("Peso ", "", regex=False).str.replace(" (%)", "", regex=False)

    fig_pesos, ax_p = plt.subplots(figsize=(12, 6.5))
    bar_p = sns.barplot(
        x="Empresa / Activo",
        y="Ponderación (%)",
        hue="Periodo",
        data=df_melted,
        palette="Set2",
        ax=ax_p,
    )
    ax_p.set_title("Comparativa de Asignación de Activos (Pesos %) - Portafolios MSR", fontsize=13, fontweight="bold", pad=12)
    ax_p.set_xlabel("Activo / Empresa", fontsize=11, labelpad=8)
    ax_p.set_ylabel("Ponderación en el Portafolio (%)", fontsize=11, labelpad=8)
    ax_p.set_ylim(0, float(df_melted["Ponderación (%)"].max()) + 8)

    for p in bar_p.patches:
        h = p.get_height()
        if h > 0:
            ax_p.annotate(
                f"{h:.1f}%",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#444444",
                xytext=(0, 3),
                textcoords="offset points",
            )
    ax_p.legend(title="Periodo Histórico", loc="upper right")
    plt.tight_layout()
    st.pyplot(fig_pesos)
    plt.close(fig_pesos)

    # Gráficos de pastel para los 3 periodos
    st.subheader(f"Distribución del Portafolio Combinado ({ponderacion_acciones*100:.0f}% / {ponderacion_cetes*100:.0f}%)")
    fig_pie, axs = plt.subplots(1, 3, figsize=(18, 6))
    periodos_lista = ["1 Año", "2 Años", "3 Años"]
    colores = ["#ff9999", "#66b3ff", "#99ff99", "#ffcc99", "#c2c2f0", "#ffb3e6", "#ffd699"]

    for idx, per in enumerate(periodos_lista):
        col_name = f"Peso {per} (%)"
        datos_pastel = df_pesos_macro[df_pesos_macro[col_name] > 0]
        axs[idx].pie(
            datos_pastel[col_name],
            labels=datos_pastel["Empresa / Activo"],
            autopct="%1.1f%%",
            startangle=140,
            colors=colores[: len(datos_pastel)],
            textprops={"fontsize": 10, "weight": "bold"},
            wedgeprops={"edgecolor": "w", "linewidth": 1.5},
        )
        axs[idx].set_title(f"Asignación MSR - {per}", fontsize=13, fontweight="bold", pad=10)

    plt.tight_layout()
    st.pyplot(fig_pie)
    plt.close(fig_pie)

# ------------------------------------------
# TAB 3: ANIMACIÓN INTERACTIVA CML (PLOTLY)
# ------------------------------------------
with tab3:
    st.header("Animación Interactiva CML y Portafolio Tangente (MSR)")

    _, _, resumen_macro_periodos = ejecutar_macro_simulacion(
        tuple(empresas),
        fecha_fin.strftime("%Y-%m-%d"),
        ponderacion_acciones,
        ponderacion_cetes,
        int(num_bloques),
        int(sims_por_bloque),
        int(semilla_aleatoria),
    )

    periodo_anim = st.selectbox("Selecciona el periodo para la gráfica interactiva:", ["1 Año", "2 Años", "3 Años"], key="tab3_periodo")

    datos_periodo_macro = resumen_macro_periodos[periodo_anim]
    sharpe_max_real = datos_periodo_macro["Max_Sharpe_Global"]
    rf_optima = datos_periodo_macro["Tasa_CETES_Optima (%)"] / 100.0
    rend_optimo_real = datos_periodo_macro["Rendimiento_Comb (%)"] / 100.0
    vol_optimo_real = datos_periodo_macro["Volatilidad_Comb (%)"] / 100.0

    fecha_inicio_anim = periodos[periodo_anim]
    datos_p_anim = descargar_precios(tuple(empresas), fecha_inicio_anim.strftime("%Y-%m-%d"), fecha_fin.strftime("%Y-%m-%d"))
    r_log_anim = np.log(datos_p_anim / datos_p_anim.shift(1)).dropna()
    cov_anual_anim = r_log_anim.cov() * 252
    rend_anual_anim = r_log_anim.mean() * 252
    num_activos_anim = len(empresas)

    rng = np.random.default_rng(int(semilla_aleatoria))
    pesos_nube = rng.random((int(n_puntos_nube), num_activos_anim))
    pesos_nube /= pesos_nube.sum(axis=1, keepdims=True)

    rend_acc_nube = np.dot(pesos_nube, rend_anual_anim.values)
    var_acc_nube = np.einsum("ij,jk,ik->i", pesos_nube, cov_anual_anim.values, pesos_nube)
    vol_acc_nube = np.sqrt(np.maximum(var_acc_nube, 1e-12))

    vol_comb_nube = ponderacion_acciones * vol_acc_nube
    rend_comb_nube = (ponderacion_acciones * rend_acc_nube) + (ponderacion_cetes * rf_optima)
    sharpe_nube = (rend_comb_nube - rf_optima) / vol_comb_nube

    x_init = vol_comb_nube
    y_init = rend_comb_nube
    s_init = sharpe_nube

    x_cml_init = [0.0, vol_optimo_real, vol_optimo_real * 1.3]
    y_cml_init = [rf_optima, rend_optimo_real, rf_optima + (sharpe_max_real * vol_optimo_real * 1.3)]

    tasas_animadas = np.linspace(rf_optima * 1.5, rf_optima, 5)

    fig_plotly = go.Figure(
        data=[
            go.Scatter(
                x=x_init * 100,
                y=y_init * 100,
                mode="markers",
                marker=dict(
                    size=4,
                    color=s_init,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Sharpe Ratio"),
                ),
                text=[
                    f"Rendimiento: {r*100:.2f}%<br>Volatilidad: {v*100:.2f}%<br>Sharpe: {s:.4f}"
                    for r, v, s in zip(y_init, x_init, s_init)
                ],
                hoverinfo="text",
                name=f"Portafolios Posibles ({ponderacion_acciones*100:.0f}/{ponderacion_cetes*100:.0f})",
            ),
            go.Scatter(
                x=[0.0],
                y=[rf_optima * 100],
                mode="markers+text",
                marker=dict(size=11, color="green", symbol="square"),
                text=[f"CETES óptimo: {rf_optima*100:.2f}%"],
                textposition="top right",
                hoverinfo="text",
                name="R_f (CETES)",
            ),
            go.Scatter(
                x=[vol_optimo_real * 100],
                y=[rend_optimo_real * 100],
                mode="markers",
                marker=dict(size=15, color="red", symbol="star", line=dict(color="black", width=1.5)),
                text=[
                    f"<b>MSR MACRO-OPTIMAL</b><br>Rendimiento: {rend_optimo_real*100:.2f}%<br>"
                    f"Volatilidad: {vol_optimo_real*100:.2f}%<br>Sharpe Max: {sharpe_max_real:.4f}"
                ],
                hoverinfo="text",
                name="MSR Real (Consistente)",
            ),
            go.Scatter(
                x=[val * 100 for val in x_cml_init],
                y=[val * 100 for val in y_cml_init],
                mode="lines",
                line=dict(color="red", width=2.5, dash="dash"),
                text=[f"CML Tangente Perfecta (Sharpe: {sharpe_max_real:.4f})"] * 3,
                hoverinfo="text",
                name="Línea de Mercado de Capitales",
            ),
        ],
        layout=go.Layout(
            title=f"<b>CML y Portafolio Tangente MSR Real ({periodo_anim})</b>",
            xaxis=dict(title="Volatilidad del Portafolio Combinado (%)", range=[-0.5, float(np.max(x_init * 100)) + 2.0]),
            yaxis=dict(
                title="Rendimiento Esperado Combinado (%)",
                range=[(rf_optima * 100) - 2.0, float(np.max(y_init * 100)) + 3.0],
            ),
            template="plotly_white",
            height=600,
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    x=0.1,
                    y=1.15,
                    buttons=[
                        dict(
                            label="▶ Reproducir Animación",
                            method="animate",
                            args=[None, dict(frame=dict(duration=250, redraw=True), fromcurrent=True)],
                        ),
                        dict(
                            label="⏸ Pausar",
                            method="animate",
                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                        ),
                    ],
                )
            ],
        ),
    )

    frames = []
    for rf_temp in tasas_animadas:
        rend_comb_temp = (ponderacion_acciones * rend_acc_nube) + (ponderacion_cetes * rf_temp)
        sharpe_temp = (rend_comb_temp - rf_temp) / vol_comb_nube

        rend_optimo_temp = (rend_optimo_real - rf_optima) * (rf_temp / rf_optima) + rf_temp
        sharpe_temp_real = (rend_optimo_temp - rf_temp) / vol_optimo_real

        x_cml_temp = [0.0, vol_optimo_real, vol_optimo_real * 1.3]
        y_cml_temp = [rf_temp, rend_optimo_temp, rf_temp + (sharpe_temp_real * vol_optimo_real * 1.3)]

        hover_nube = [
            f"Rendimiento: {r*100:.2f}%<br>Volatilidad: {v*100:.2f}%<br>Sharpe: {s:.4f}"
            for r, v, s in zip(rend_comb_temp, vol_comb_nube, sharpe_temp)
        ]

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=vol_comb_nube * 100,
                        y=rend_comb_temp * 100,
                        marker=dict(color=sharpe_temp),
                        text=hover_nube,
                    ),
                    go.Scatter(
                        x=[0.0],
                        y=[rf_temp * 100],
                        text=[f"CETES sim: {rf_temp*100:.2f}%"],
                    ),
                    go.Scatter(
                        x=[vol_optimo_real * 100],
                        y=[rend_optimo_temp * 100],
                        text=[
                            f"<b>MSR Temp</b><br>Rendimiento: {rend_optimo_temp*100:.2f}%<br>"
                            f"Volatilidad: {vol_optimo_real*100:.2f}%<br>Sharpe: {sharpe_temp_real:.4f}"
                        ],
                    ),
                    go.Scatter(
                        x=[val * 100 for val in x_cml_temp],
                        y=[val * 100 for val in y_cml_temp],
                        text=[f"CML Temp (Sharpe: {sharpe_temp_real:.4f})"] * 3,
                    ),
                ]
            )
        )

    fig_plotly.frames = frames
    st.plotly_chart(fig_plotly, use_container_width=True)
