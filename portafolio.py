# -*- coding: utf-8 -*-
"""
Aplicación Streamlit - Portafolio Mexicano, Americano y Portafolio General (GMV)
"""

from datetime import timedelta
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

# ==========================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================
st.set_page_config(
    page_title="Portafolios Mexicano, Americano y General",
    page_icon="📈",
    layout="wide",
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

CONFIG_PORTAFOLIOS = {
    "mx": {
        "titulo_pestana": "🇲🇽 Portafolio Mexicano",
        "encabezado": "Portafolio Mexicano (Acciones BMV + CETES)",
        "empresas": ["AMXB.MX", "BIMBOA.MX", "CEMEXCPO.MX", "KIMBERA.MX", "WALMEX.MX"],
        "activo_rf": "CETES (28 días)",
        "etiqueta_rf": "CETES",
        "clave_tasa": "Tasa_CETES_Optima (%)",
        "tasas_triangulares": {
            "1 Año": {"min": 6.13, "moda": 6.81, "max": 7.47},
            "2 Años": {"min": 6.13, "moda": 6.81, "max": 10.40},
            "3 Años": {"min": 6.13, "moda": 11.00, "max": 11.30},
        },
    },
    "us": {
        "titulo_pestana": "🇺🇸 Portafolio Americano",
        "encabezado": "Portafolio Americano (Acciones EE. UU. + T-BILLS)",
        "empresas": ["AAPL", "AMZN", "MSFT", "NVDA", "TSLA"],
        "activo_rf": "T-BILLS (28 días)",
        "etiqueta_rf": "T-BILLS",
        "clave_tasa": "Tasa_T-BILLS_Optima (%)",
        "tasas_triangulares": {
            "1 Año": {"min": 3.52, "moda": 3.60, "max": 3.99},
            "2 Años": {"min": 3.52, "moda": 3.60, "max": 4.65},
            "3 Años": {"min": 3.52, "moda": 5.25, "max": 5.36},
        },
    },
}

TASAS_RF_GLOBAL_PROMEDIO = {
    "1 Año": {"cetes": 6.81 / 100.0, "tbills": 3.60 / 100.0},
    "2 Años": {"cetes": 6.81 / 100.0, "tbills": 3.60 / 100.0},
    "3 Años": {"cetes": 11.00 / 100.0, "tbills": 5.25 / 100.0},
}

PRECIOS_PREDETERMINADOS = {
    "AMXB.MX": 16.50,
    "BIMBOA.MX": 72.00,
    "CEMEXCPO.MX": 11.50,
    "KIMBERA.MX": 33.00,
    "WALMEX.MX": 58.00,
    "AAPL": 225.00,
    "AMZN": 200.00,
    "MSFT": 420.00,
    "NVDA": 135.00,
    "TSLA": 340.00,
    "CETES (28 días)": 10.00,
    "T-BILLS (28 días)": 100.00,
}

# ==========================================
# 2. PARÁMETROS COMPARTIDOS (SIDEBAR)
# ==========================================
st.sidebar.header("⚙️ Parámetros Generales")

fecha_fin = pd.to_datetime(
    st.sidebar.date_input("Fecha final de análisis", value=pd.to_datetime("2026-09-18"))
)
semilla_aleatoria = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)

st.sidebar.subheader("Ponderación Combinada")
ponderacion_acciones = (
    st.sidebar.slider("Peso Acciones (%)", min_value=10, max_value=95, value=70, step=5) / 100.0
)
ponderacion_rf = round(1.0 - ponderacion_acciones, 4)
st.sidebar.caption(f"Peso Renta Fija / Activo Libre de Riesgo: **{ponderacion_rf * 100:.0f}%**")

st.sidebar.subheader("Macro-Simulación Monte Carlo")
num_bloques = st.sidebar.number_input("Número de bloques", min_value=50, max_value=2000, value=1000, step=50)
sims_por_bloque = st.sidebar.number_input(
    "Simulaciones por bloque", min_value=500, max_value=10000, value=5000, step=500
)
n_puntos_nube = st.sidebar.number_input(
    "Puntos en nube interactiva (Plotly)", min_value=500, max_value=8000, value=3000, step=500
)

st.sidebar.subheader("Portafolio General (GMV)")
inversion_total = st.sidebar.number_input(
    "Capital total global ($ MXN)", min_value=10000.0, value=1000000.0, step=50000.0, format="%.2f"
)

periodos = {
    "1 Año": fecha_fin - pd.DateOffset(years=1),
    "2 Años": fecha_fin - pd.DateOffset(years=2),
    "3 Años": fecha_fin - pd.DateOffset(years=3),
}


# ==========================================
# 3. FUNCIONES CACHEADAS
# ==========================================
@st.cache_data(show_spinner=False, ttl=3600)
def descargar_precios(tickers: tuple, inicio_str: str, fin_str: str) -> pd.DataFrame:
    try:
        data = yf.download(
            list(tickers),
            start=inicio_str,
            end=fin_str,
            progress=False,
            threads=False,
        )
        if data is None or data.empty:
            return pd.DataFrame()
        if isinstance(data.columns, pd.MultiIndex):
            if "Close" in data.columns.get_level_values(0):
                closes = data["Close"]
            else:
                closes = data.xs("Close", axis=1, level=1, drop_level=True)
        else:
            closes = data[["Close"]] if "Close" in data.columns else data
        closes = closes.reindex(columns=list(tickers))
        return closes.dropna(how="all").ffill().dropna()
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def obtener_precios_cierre_fecha(tickers: tuple, fecha_str: str) -> dict:
    precios = dict(PRECIOS_PREDETERMINADOS)
    try:
        fecha_dt = pd.to_datetime(fecha_str)
        fecha_sig_str = (fecha_dt + timedelta(days=5)).strftime("%Y-%m-%d")
        data = yf.download(
            list(tickers),
            start=fecha_dt.strftime("%Y-%m-%d"),
            end=fecha_sig_str,
            progress=False,
            threads=False,
        )
        if data is None or data.empty:
            return precios
        if isinstance(data.columns, pd.MultiIndex):
            closes = data["Close"] if "Close" in data.columns.get_level_values(0) else data.xs("Close", axis=1, level=1, drop_level=True)
        else:
            closes = data[["Close"]] if "Close" in data.columns else data
        closes = closes.ffill().dropna(how="all")
        if not closes.empty:
            primer_registro = closes.iloc[0]
            for tk in tickers:
                if tk in primer_registro and pd.notna(primer_registro[tk]) and float(primer_registro[tk]) > 0:
                    precios[tk] = float(primer_registro[tk])
    except Exception:
        pass
    return precios


@st.cache_data(show_spinner=False)
def ejecutar_macro_simulacion(
    clave_mercado: str,
    fecha_fin_str: str,
    ponderacion_acc: float,
    ponderacion_cet: float,
    n_bloques: int,
    n_sims_bloque: int,
    seed: int,
):
    np.random.seed(seed)
    cfg = CONFIG_PORTAFOLIOS[clave_mercado]
    tickers = tuple(cfg["empresas"])
    tasas_tri = cfg["tasas_triangulares"]
    clave_tasa = cfg["clave_tasa"]
    nombre_rf = cfg["activo_rf"]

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
        if datos_p.empty or len(datos_p) < 2:
            return pd.DataFrame(), pd.DataFrame(), {}, ""

        r_log = np.log(datos_p / datos_p.shift(1)).dropna()
        cov_anual = r_log.cov() * 252
        rend_anual = r_log.mean() * 252

        c_min = tasas_tri[periodo]["min"] / 100.0
        c_moda = tasas_tri[periodo]["moda"] / 100.0
        c_max = tasas_tri[periodo]["max"] / 100.0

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
            clave_tasa: float(mejores_rf_por_bloque[idx_max_global] * 100.0),
            "Rendimiento_Comb (%)": float(mejores_rend_por_bloque[idx_max_global] * 100.0),
            "Volatilidad_Comb (%)": float(mejores_vol_por_bloque[idx_max_global] * 100.0),
            "Vector_1000_Maximos": maximos_locales_sharpe,
            "Volatilidad_Bloques": mejores_vol_por_bloque,
            "Rendimiento_Bloques": mejores_rend_por_bloque,
            "Rf_Bloques": mejores_rf_por_bloque,
            "Pesos_Decimales_100": pesos_decimales,
        }

    fila_rf = {"Empresa / Activo": nombre_rf}
    for periodo in ["1 Año", "2 Años", "3 Años"]:
        fila_rf[f"Peso {periodo} (%)"] = round(ponderacion_cet * 100.0, 2)

    df_pesos = pd.concat([df_pesos, pd.DataFrame([fila_rf])], ignore_index=True)

    col_tasa_resumen = f"Tasa {cfg['etiqueta_rf']} Usada (%)"
    col_rend_resumen = f"Rend. Esperado {ponderacion_acc*100:.0f}/{ponderacion_cet*100:.0f} (%)"
    col_vol_resumen = f"Volatilidad {ponderacion_acc*100:.0f}/{ponderacion_cet*100:.0f} (%)"

    df_metricas = pd.DataFrame({
        "Periodo Histórico": list(resumen_periodos.keys()),
        "Máximo Sharpe Total": [v["Max_Sharpe_Global"] for v in resumen_periodos.values()],
        col_tasa_resumen: [v[clave_tasa] for v in resumen_periodos.values()],
        col_rend_resumen: [v["Rendimiento_Comb (%)"] for v in resumen_periodos.values()],
        col_vol_resumen: [v["Volatilidad_Comb (%)"] for v in resumen_periodos.values()],
    })

    return df_pesos, df_metricas, resumen_periodos, col_rend_resumen


def _volatilidad_portafolio(pesos: np.ndarray, cov_matriz: np.ndarray) -> float:
    return float(np.sqrt(np.maximum(np.dot(pesos.T, np.dot(cov_matriz, pesos)), 1e-16)))


@st.cache_data(show_spinner=False)
def ejecutar_optimizacion_global(
    fecha_fin_str: str,
    ponderacion_acc: float,
    ponderacion_rf_tot: float,
    capital_total: float,
):
    activos_mx = CONFIG_PORTAFOLIOS["mx"]["empresas"]
    activos_us = CONFIG_PORTAFOLIOS["us"]["empresas"]
    todos_activos = tuple(activos_mx + activos_us)

    ponderacion_cetes = ponderacion_rf_tot * 0.5
    ponderacion_tbills = ponderacion_rf_tot * 0.5

    f_fin = pd.to_datetime(fecha_fin_str)
    periodos_global = {
        "1 Año": f_fin - pd.DateOffset(years=1),
        "2 Años": f_fin - pd.DateOffset(years=2),
        "3 Años": f_fin - pd.DateOffset(years=3),
    }

    pesos_globales_periodos = {}
    metricas_globales_periodos = {}

    for periodo_nombre, f_inicio in periodos_global.items():
        datos = descargar_precios(todos_activos, f_inicio.strftime("%Y-%m-%d"), f_fin.strftime("%Y-%m-%d"))
        if datos.empty or len(datos) < 2:
            return {}, {}, pd.DataFrame(), pd.DataFrame(), []

        rend_log = np.log(datos / datos.shift(1)).dropna()
        cov_anualizada = (rend_log.cov() * 252).reindex(index=list(todos_activos), columns=list(todos_activos))
        rend_anualizado = (rend_log.mean() * 252).reindex(list(todos_activos))

        num_activos = len(todos_activos)
        restricciones = ({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},)
        limites = tuple((0.0, 1.0) for _ in range(num_activos))
        pesos_iniciales = np.array([1.0 / num_activos] * num_activos)

        resultado = minimize(
            _volatilidad_portafolio,
            pesos_iniciales,
            args=(cov_anualizada.values,),
            method="SLSQP",
            bounds=limites,
            constraints=restricciones,
        )

        pesos_rv_optimos = np.round(resultado.x, 4)
        pesos_rv_optimos /= pesos_rv_optimos.sum()

        pesos_totales_portafolio = pesos_rv_optimos * ponderacion_acc
        pesos_globales_periodos[periodo_nombre] = pesos_totales_portafolio

        r_cetes = TASAS_RF_GLOBAL_PROMEDIO[periodo_nombre]["cetes"]
        r_tbills = TASAS_RF_GLOBAL_PROMEDIO[periodo_nombre]["tbills"]

        rend_acciones = float(np.dot(pesos_rv_optimos, rend_anualizado.values))
        vol_acciones = _volatilidad_portafolio(pesos_rv_optimos, cov_anualizada.values)

        rend_global_esperado = (
            (ponderacion_acc * rend_acciones)
            + (ponderacion_cetes * r_cetes)
            + (ponderacion_tbills * r_tbills)
        )
        vol_global_esperada = ponderacion_acc * vol_acciones

        tasa_libre_riesgo_ponderada = (
            (ponderacion_cetes * r_cetes + ponderacion_tbills * r_tbills) / ponderacion_rf_tot
            if ponderacion_rf_tot > 0
            else 0.0
        )

        metricas_globales_periodos[periodo_nombre] = {
            "Rendimiento Anual (%)": rend_global_esperado * 100.0,
            "Volatilidad Anual (%)": vol_global_esperada * 100.0,
            "Sharpe Ratio": (
                (rend_global_esperado - tasa_libre_riesgo_ponderada) / vol_global_esperada
                if vol_global_esperada > 0
                else 0.0
            ),
        }

    activos_completos = list(todos_activos) + ["CETES (28 días)", "T-BILLS (28 días)"]
    df_pesos_global = pd.DataFrame({"Activo": activos_completos})

    for periodo in ["1 Año", "2 Años", "3 Años"]:
        pesos_rv = pesos_globales_periodos[periodo]
        pesos_totales = np.append(pesos_rv, [ponderacion_cetes, ponderacion_tbills])
        df_pesos_global[f"Peso {periodo} (%)"] = np.round(pesos_totales * 100.0, 2)
        df_pesos_global[f"Monto {periodo} ($)"] = np.round(pesos_totales * capital_total, 2)

    df_metricas_global = pd.DataFrame(metricas_globales_periodos).T
    df_metricas_global.index.name = "Periodo"
    df_metricas_global = np.round(df_metricas_global, 4)

    return pesos_globales_periodos, metricas_globales_periodos, df_pesos_global, df_metricas_global, activos_completos


# ==========================================
# 4. RENDERIZADO DE CADA PORTAFOLIO
# ==========================================
def renderizar_portafolio(clave_mercado: str):
    cfg = CONFIG_PORTAFOLIOS[clave_mercado]
    empresas = cfg["empresas"]

    st.header(cfg["encabezado"])
    st.caption(f"Activos de renta variable: **{', '.join(empresas)}** | Activo libre de riesgo: **{cfg['activo_rf']}**")

    st.subheader("1. Análisis Histórico y Matriz de Covarianza por Periodo")
    periodo_hist = st.selectbox(
        "Selecciona el periodo histórico:",
        options=["1 Año", "2 Años", "3 Años"],
        key=f"hist_periodo_{clave_mercado}",
    )
    f_inicio = periodos[periodo_hist]

    with st.spinner(f"Descargando precios ({clave_mercado.upper()}) - {periodo_hist}..."):
        datos = descargar_precios(tuple(empresas), f_inicio.strftime("%Y-%m-%d"), fecha_fin.strftime("%Y-%m-%d"))

    if datos.empty:
        st.warning("No se obtuvieron datos de precios para el rango o tickers seleccionados.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Primeras filas de precios de cierre ({periodo_hist})**")
        st.dataframe(datos.head(), use_container_width=True)
    with c2:
        st.markdown(f"**Resumen estadístico de precios ({periodo_hist})**")
        st.dataframe(datos.describe(), use_container_width=True)

    fig_base100, ax_b = plt.subplots(figsize=(12, 5))
    for columna in datos.columns:
        serie_limpia = datos[columna].dropna()
        if not serie_limpia.empty:
            serie_normalizada = (datos[columna] / serie_limpia.iloc[0]) * 100.0
            ax_b.plot(datos.index, serie_normalizada, label=columna, linewidth=1.5)

    ax_b.set_title(f"Rendimiento Relativo (Base 100) - {periodo_hist}", fontsize=14, fontweight="bold")
    ax_b.set_xlabel("Fecha", fontsize=12)
    ax_b.set_ylabel("Valor Normalizado (Base 100)", fontsize=12)
    ax_b.legend(title="Empresas", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax_b.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_base100)
    plt.close(fig_base100)

    rendimientos_log = np.log(datos / datos.shift(1)).dropna()
    cov_anualizada = rendimientos_log.cov() * 252

    st.markdown(f"**Matriz de Covarianza Anualizada ({periodo_hist})**")
    col_cov_t, col_cov_g = st.columns([1, 1.2])
    with col_cov_t:
        st.dataframe(cov_anualizada.style.format("{:.6f}"), use_container_width=True)
    with col_cov_g:
        fig_hm, ax_hm = plt.subplots(figsize=(7, 5))
        sns.heatmap(cov_anualizada, annot=True, cmap="YlGnBu", fmt=".4f", ax=ax_hm)
        ax_hm.set_title(f"Matriz de Covarianza Anualizada ({periodo_hist})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    st.divider()

    st.subheader(
        f"2. Macro-Simulación Sharpe Ratio ({ponderacion_acciones*100:.0f}% Acciones + "
        f"{ponderacion_rf*100:.0f}% {cfg['etiqueta_rf']})"
    )

    with st.spinner(f"Ejecutando {int(num_bloques):,} bloques de {int(sims_por_bloque):,} simulaciones..."):
        df_pesos_macro, df_metricas_macro, resumen_macro_periodos, col_rend_resumen = ejecutar_macro_simulacion(
            clave_mercado,
            fecha_fin.strftime("%Y-%m-%d"),
            ponderacion_acciones,
            ponderacion_rf,
            int(num_bloques),
            int(sims_por_bloque),
            int(semilla_aleatoria),
        )

    if df_pesos_macro.empty or not resumen_macro_periodos:
        st.info("No se pudieron completar las simulaciones por falta de datos históricos.")
        return

    st.markdown("**Distribución Final de Pesos Combinados**")
    st.dataframe(df_pesos_macro, use_container_width=True)

    st.markdown("**Resumen de Métricas del Máximo Global Absoluto**")
    st.dataframe(df_metricas_macro, use_container_width=True)

    fig_rend, ax_r = plt.subplots(figsize=(10, 6))
    bar_r = sns.barplot(
        x="Periodo Histórico",
        y=col_rend_resumen,
        data=df_metricas_macro,
        palette="viridis",
        hue="Periodo Histórico",
        legend=False,
        ax=ax_r,
    )
    ax_r.set_title(
        f"Comparativa de Rendimientos Esperados ({ponderacion_acciones*100:.0f}/{ponderacion_rf*100:.0f}) por Periodo",
        fontsize=14,
        fontweight="bold",
    )
    ax_r.set_xlabel("Periodo Histórico", fontsize=12)
    ax_r.set_ylabel("Rendimiento Esperado Anual (%)", fontsize=12)
    max_y = float(df_metricas_macro[col_rend_resumen].max())
    ax_r.set_ylim(0, max_y + 5 if max_y > 0 else 10)

    for p in bar_r.patches:
        height = p.get_height()
        ax_r.annotate(
            f"{height:.2f}%",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            xytext=(0, 5),
            textcoords="offset points",
        )
    plt.tight_layout()
    st.pyplot(fig_rend)
    plt.close(fig_rend)

    df_melted = pd.melt(
        df_pesos_macro,
        id_vars=["Empresa / Activo"],
        value_vars=["Peso 1 Año (%)", "Peso 2 Años (%)", "Peso 3 Años (%)"],
        var_name="Periodo",
        value_name="Ponderación (%)",
    )
    df_melted["Periodo"] = df_melted["Periodo"].str.replace("Peso ", "", regex=False).str.replace(" (%)", "", regex=False)

    fig_pesos, ax_p = plt.subplots(figsize=(12, 7))
    bar_p = sns.barplot(
        x="Empresa / Activo",
        y="Ponderación (%)",
        hue="Periodo",
        data=df_melted,
        palette="Set2",
        ax=ax_p,
    )
    ax_p.set_title(
        "Comparativa de Asignación de Activos (Pesos %) - Portafolios MSR por Periodo",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax_p.set_xlabel("Activo / Empresa", fontsize=12, labelpad=10)
    ax_p.set_ylabel("Ponderación en el Portafolio (%)", fontsize=12, labelpad=10)
    ax_p.set_ylim(0, float(df_melted["Ponderación (%)"].max()) + 8)

    for p in bar_p.patches:
        height = p.get_height()
        if height > 0:
            ax_p.annotate(
                f"{height:.1f}%",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#444444",
                xytext=(0, 3),
                textcoords="offset points",
            )
    ax_p.legend(title="Periodo Histórico", fontsize=11, title_fontsize=12, loc="upper right")
    plt.tight_layout()
    st.pyplot(fig_pesos)
    plt.close(fig_pesos)

    fig_pie, axs = plt.subplots(1, 3, figsize=(18, 6))
    periodos_lista = ["1 Año", "2 Años", "3 Años"]
    colores = ["#ff9999", "#66b3ff", "#99ff99", "#ffcc99", "#c2c2f0", "#ffb3e6"]

    for idx, per in enumerate(periodos_lista):
        col_name = f"Peso {per} (%)"
        datos_pastel = df_pesos_macro[df_pesos_macro[col_name] > 0]
        axs[idx].pie(
            datos_pastel[col_name],
            labels=datos_pastel["Empresa / Activo"],
            autopct="%1.1f%%",
            startangle=140,
            colors=colores[: len(datos_pastel)],
            textprops={"fontsize": 11, "weight": "bold"},
            wedgeprops={"edgecolor": "w", "linewidth": 1.5},
        )
        axs[idx].set_title(f"Asignación MSR - {per}", fontsize=14, fontweight="bold", pad=10)

    plt.suptitle(
        f"Distribución del Portafolio Combinado {ponderacion_acciones*100:.0f}% Renta Variable / "
        f"{ponderacion_rf*100:.0f}% {cfg['etiqueta_rf']}",
        fontsize=16,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout()
    st.pyplot(fig_pie)
    plt.close(fig_pie)

    st.divider()

    st.subheader("3. Animación Interactiva CML y Portafolio Tangente (MSR)")
    periodo_anim = st.selectbox(
        "Selecciona el periodo para la animación CML:",
        options=["1 Año", "2 Años", "3 Años"],
        key=f"anim_periodo_{clave_mercado}",
    )

    datos_periodo_macro = resumen_macro_periodos[periodo_anim]
    sharpe_max_real = datos_periodo_macro["Max_Sharpe_Global"]
    rf_optima = datos_periodo_macro[cfg["clave_tasa"]] / 100.0
    rend_optimo_real = datos_periodo_macro["Rendimiento_Comb (%)"] / 100.0
    vol_optimo_real = datos_periodo_macro["Volatilidad_Comb (%)"] / 100.0

    fecha_inicio_anim = periodos[periodo_anim]
    datos_p_anim = descargar_precios(
        tuple(empresas), fecha_inicio_anim.strftime("%Y-%m-%d"), fecha_fin.strftime("%Y-%m-%d")
    )
    if datos_p_anim.empty:
        return

    r_log_anim = np.log(datos_p_anim / datos_p_anim.shift(1)).dropna()
    cov_anual_anim = r_log_anim.cov() * 252
    rend_anual_anim = r_log_anim.mean() * 252
    num_activos_anim = len(empresas)

    np.random.seed(42)
    pesos_nube = np.random.random((int(n_puntos_nube), num_activos_anim))
    pesos_nube /= pesos_nube.sum(axis=1, keepdims=True)

    rend_acc_nube = np.dot(pesos_nube, rend_anual_anim.values)
    var_acc_nube = np.einsum("ij,jk,ik->i", pesos_nube, cov_anual_anim.values, pesos_nube)
    vol_acc_nube = np.sqrt(np.maximum(var_acc_nube, 1e-12))

    vol_comb_nube = ponderacion_acciones * vol_acc_nube
    rend_comb_nube = (ponderacion_acciones * rend_acc_nube) + (ponderacion_rf * rf_optima)
    sharpe_nube = (rend_comb_nube - rf_optima) / vol_comb_nube

    x_init = vol_comb_nube
    y_init = rend_comb_nube
    s_init = sharpe_nube

    x_cml_init = [0.0, vol_optimo_real, vol_optimo_real * 1.3]
    y_cml_init = [rf_optima, rend_optimo_real, rf_optima + (sharpe_max_real * vol_optimo_real * 1.3)]

    tasas_animadas = np.linspace(rf_optima * 1.5, rf_optima, 5)

    fig = go.Figure(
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
                name=f"Portafolios Posibles ({ponderacion_acciones*100:.0f}/{ponderacion_rf*100:.0f})",
            ),
            go.Scatter(
                x=[0.0],
                y=[rf_optima * 100],
                mode="markers+text",
                marker=dict(size=11, color="green", symbol="square"),
                text=[f"{cfg['etiqueta_rf']} óptimo: {rf_optima*100:.2f}%"],
                textposition="top right",
                hoverinfo="text",
                name=f"R_f ({cfg['etiqueta_rf']})",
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
            title=(
                f"<b>CML y Portafolio Tangente MSR Real ({periodo_anim})</b><br>"
                f"<sup>Sincronizado al 100% con los resultados de la macro-simulación</sup>"
            ),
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
                            args=[None, dict(frame=dict(duration=200, redraw=True), fromcurrent=True)],
                        ),
                        dict(
                            label="⌑ Pausar",
                            method="animate",
                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                        ),
                    ],
                )
            ],
        ),
    )

    frames = []
    for idx, rf_temp in enumerate(tasas_animadas):
        rend_comb_temp = (ponderacion_acciones * rend_acc_nube) + (ponderacion_rf * rf_temp)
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
                        text=[f"{cfg['etiqueta_rf']}: {rf_temp*100:.2f}%"],
                    ),
                    go.Scatter(
                        x=[vol_optimo_real * 100],
                        y=[rend_optimo_temp * 100],
                        text=[
                            f"<b>MSR EN CONVERGENCIA</b><br>Rendimiento: {rend_optimo_temp*100:.2f}%<br>"
                            f"Volatilidad: {vol_optimo_real*100:.2f}%<br>Sharpe Max: {sharpe_temp_real:.4f}"
                        ],
                    ),
                    go.Scatter(
                        x=[val * 100 for val in x_cml_temp],
                        y=[val * 100 for val in y_cml_temp],
                    ),
                ],
                name=f"frame_{clave_mercado}_{periodo_anim}_{idx}",
            )
        )

    fig.frames = frames
    st.plotly_chart(fig, use_container_width=True)


def renderizar_portafolio_general():
    st.header("Optimización del Portafolio General (Mínima Varianza Global - GMV)")
    st.markdown(
        f"Unificación de los **10 activos** (5 del portafolio mexicano y 5 del americano) optimizados "
        f"bajo el criterio de **Mínima Varianza Global (GMV)** para una inversión de "
        f"**${inversion_total:,.2f} MXN**."
    )

    ponderacion_cetes = ponderacion_rf * 0.5
    ponderacion_tbills = ponderacion_rf * 0.5

    with st.spinner("Optimizando Portafolio Global de Mínima Varianza..."):
        pesos_globales_periodos, metricas_globales_periodos, df_pesos_global, df_metricas_global, activos_completos = (
            ejecutar_optimizacion_global(
                fecha_fin.strftime("%Y-%m-%d"),
                ponderacion_acciones,
                ponderacion_rf,
                float(inversion_total),
            )
        )

    if df_pesos_global.empty or not metricas_globales_periodos:
        st.warning("No se pudieron obtener datos de precios para calcular el Portafolio General.")
        return

    st.subheader("1. Ponderación y Asignación Detallada del Portafolio Global")
    st.dataframe(df_pesos_global, use_container_width=True)

    st.subheader("2. Resumen Estadístico y de Desempeño por Periodo")
    st.dataframe(df_metricas_global, use_container_width=True)

    cols_m = st.columns(3)
    for idx, per in enumerate(["1 Año", "2 Años", "3 Años"]):
        m = metricas_globales_periodos[per]
        with cols_m[idx]:
            st.metric(
                label=f"Horizonte {per} — Rendimiento Anual",
                value=f"{m['Rendimiento Anual (%)']:.2f}%",
                delta=f"Sharpe: {m['Sharpe Ratio']:.4f}",
            )
            st.caption(f"Volatilidad anualizada: **{m['Volatilidad Anual (%)']:.2f}%**")

    st.divider()

    st.subheader("3. Visualización de la Distribución de Inversión (GMV)")
    fig_pie_g, axs_g = plt.subplots(1, 3, figsize=(22, 8))
    colores_global = [
        "#2ca02c", "#3ff07f", "#4ca02c", "#8ca02c", "#1ca02c",
        "#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b",
        "#ffcc99", "#c2c2f0",
    ]

    for idx, periodo in enumerate(["1 Año", "2 Años", "3 Años"]):
        pesos_rv = pesos_globales_periodos[periodo]
        pesos_totales = np.append(pesos_rv, [ponderacion_cetes, ponderacion_tbills])

        filtro = pesos_totales > 0.005
        activos_filtrados = np.array(activos_completos)[filtro]
        pesos_filtrados = pesos_totales[filtro]

        axs_g[idx].pie(
            pesos_filtrados,
            labels=activos_filtrados,
            autopct="%1.1f%%",
            startangle=140,
            colors=colores_global[: len(activos_filtrados)],
            textprops={"fontsize": 10, "weight": "bold"},
            wedgeprops={"edgecolor": "w", "linewidth": 1.2},
        )
        axs_g[idx].set_title(
            f"Distribución Global - {periodo}",
({ponderacion_acciones*100:.0f}% RV + {ponderacion_rf*100:.0f}% Renta Fija)",
            fontsize=13,
            fontweight="bold",
        )

    plt.suptitle(
        f"Asignación del Portafolio Global de Mínima Varianza ({ponderacion_acciones*100:.0f}/{ponderacion_rf*100:.0f}) - ${inversion_total:,.2f} MXN",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    st.pyplot(fig_pie_g)
    plt.close(fig_pie_g)

    st.divider()

    st.subheader("4. Desglose por Sub-Portafolio (Mexicano vs. Americano) e Horizonte")
    horizontes = ["1 Año", "2 Años", "3 Años"]
    activos_mx_individual = CONFIG_PORTAFOLIOS["mx"]["empresas"]
    activos_us_individual = CONFIG_PORTAFOLIOS["us"]["empresas"]

    for hz in horizontes:
        st.markdown(f"### Horizonte de Inversión: {hz} (Capital Global: ${inversion_total:,.2f} MXN)")

        pesos_rv_global = pesos_globales_periodos[hz]
        pesos_rv_mx_global = pesos_rv_global[: len(activos_mx_individual)]
        pesos_rv_us_global = pesos_rv_global[len(activos_mx_individual) :]

        suma_rv_mx_global = float(pesos_rv_mx_global.sum())
        suma_rv_us_global = float(pesos_rv_us_global.sum())

        capital_mx = (suma_rv_mx_global + ponderacion_cetes) * inversion_total
        capital_us = (suma_rv_us_global + ponderacion_tbills) * inversion_total

        pesos_rv_mx_interno = (
            (pesos_rv_mx_global / suma_rv_mx_global) * ponderacion_acciones
            if suma_rv_mx_global > 0
            else pesos_rv_mx_global
        )
        pesos_mx_totales = np.append(pesos_rv_mx_interno, ponderacion_rf)
        activos_mx_con_rf = activos_mx_individual + ["CETES (28 días)"]

        df_mx = pd.DataFrame({
            "Activo / Instrumento (MX)": activos_mx_con_rf,
            "Ponderación Interna (%)": np.round(pesos_mx_totales * 100.0, 2),
            "Monto Asignado ($ MXN)": np.round(pesos_mx_totales * capital_mx, 2),
        })

        pesos_rv_us_interno = (
            (pesos_rv_us_global / suma_rv_us_global) * ponderacion_acciones
            if suma_rv_us_global > 0
            else pesos_rv_us_global
        )
        pesos_us_totales = np.append(pesos_rv_us_interno, ponderacion_rf)
        activos_us_con_rf = activos_us_individual + ["T-BILLS (28 días)"]

        df_us = pd.DataFrame({
            "Activo / Instrumento (US)": activos_us_con_rf,
            "Ponderación Interna (%)": np.round(pesos_us_totales * 100.0, 2),
            "Monto Asignado ($ MXN)": np.round(pesos_us_totales * capital_us, 2),
        })

        rend_esperado = df_metricas_global.loc[hz, "Rendimiento Anual (%)"]
        vol_esperada = df_metricas_global.loc[hz, "Volatilidad Anual (%)"]
        sharpe_ref = df_metricas_global.loc[hz, "Sharpe Ratio"]

        col_mx_sub, col_us_sub = st.columns(2)
        with col_mx_sub:
            st.markdown(f"**Sub-Portafolio Mexicano — Estructura Interna ({ponderacion_acciones*100:.0f}/{ponderacion_rf*100:.0f})**")
            st.dataframe(df_mx, use_container_width=True)
            st.caption(
                f"Capital MX: **${df_mx['Monto Asignado ($ MXN)'].sum():,.2f} MXN** | "
                f"Rend. Ref: **{rend_esperado:.2f}%** | Vol. Ref: **{vol_esperada:.2f}%** | Sharpe Ref: **{sharpe_ref:.4f}**"
            )
        with col_us_sub:
            st.markdown(f"**Sub-Portafolio Americano — Estructura Interna ({ponderacion_acciones*100:.0f}/{ponderacion_rf*100:.0f})**")
            st.dataframe(df_us, use_container_width=True)
            st.caption(
                f"Capital US: **${df_us['Monto Asignado ($ MXN)'].sum():,.2f} MXN** | "
                f"Rend. Ref: **{rend_esperado:.2f}%** | Vol. Ref: **{vol_esperada:.2f}%** | Sharpe Ref: **{sharpe_ref:.4f}**"
            )

    st.divider()

    st.subheader("5. Simulador de Compra de Títulos por Sub-Portafolio")
    col_sim_1, col_sim_2, col_sim_3 = st.columns([1.2, 1.2, 1.2])
    with col_sim_1:
        horizonte_sim = st.selectbox(
            "Horizonte de inversión:",
            options=["1 Año", "2 Años", "3 Años"],
            key="sim_horizonte_general",
        )
    with col_sim_2:
        fecha_precio_sim = st.date_input(
            "Fecha de referencia para precio de cierre:",
            value=pd.to_datetime("2026-09-18"),
            key="sim_fecha_general",
        )
    with col_sim_3:
        st.write("")
        st.write("")
        descargar_click = st.button("Descargar Precios de Cierre (yfinance)", key="btn_descargar_sim")

    todos_rv = tuple(activos_mx_individual + activos_us_individual)
    if "precios_simulador" not in st.session_state:
        st.session_state["precios_simulador"] = dict(PRECIOS_PREDETERMINADOS)

    if descargar_click:
        with st.spinner("Consultando precios de cierre en Yahoo Finance..."):
            st.session_state["precios_simulador"] = obtener_precios_cierre_fecha(
                todos_rv, fecha_precio_sim.strftime("%Y-%m-%d")
            )

    precios_actuales = st.session_state["precios_simulador"]

    pesos_rv_g = pesos_globales_periodos[horizonte_sim]
    pesos_rv_mx_g = pesos_rv_g[: len(activos_mx_individual)]
    pesos_rv_us_g = pesos_rv_g[len(activos_mx_individual) :]

    suma_rv_mx_g = float(pesos_rv_mx_g.sum())
    suma_rv_us_g = float(pesos_rv_us_g.sum())

    cap_mx_sim = (suma_rv_mx_g + ponderacion_cetes) * inversion_total
    cap_us_sim = (suma_rv_us_g + ponderacion_tbills) * inversion_total

    pesos_rv_mx_int = (
        (pesos_rv_mx_g / suma_rv_mx_g) * ponderacion_acciones if suma_rv_mx_g > 0 else pesos_rv_mx_g
    )
    pesos_mx_tot = np.append(pesos_rv_mx_int, ponderacion_rf)
    activos_mx_rf = activos_mx_individual + ["CETES (28 días)"]
    montos_mx_sim = pesos_mx_tot * cap_mx_sim
    precios_mx_sim = [precios_actuales.get(act, 100.0) for act in activos_mx_rf]
    titulos_mx_sim = [int(np.floor(m / p)) if p > 0 else 0 for m, p in zip(montos_mx_sim, precios_mx_sim)]

    df_mx_sim = pd.DataFrame({
        "Activo / Instrumento (MX)": activos_mx_rf,
        "Ponderación (%)": np.round(pesos_mx_tot * 100.0, 2),
        "Monto Asignado ($ MXN)": np.round(montos_mx_sim, 2),
        "Precio de Cierre ($)": np.round(precios_mx_sim, 2),
        "Títulos Comprados": titulos_mx_sim,
    })

    pesos_rv_us_int = (
        (pesos_rv_us_g / suma_rv_us_g) * ponderacion_acciones if suma_rv_us_g > 0 else pesos_rv_us_g
    )
    pesos_us_tot = np.append(pesos_rv_us_int, ponderacion_rf)
    activos_us_rf = activos_us_individual + ["T-BILLS (28 días)"]
    montos_us_sim = pesos_us_tot * cap_us_sim
    precios_us_sim = [precios_actuales.get(act, 100.0) for act in activos_us_rf]
    titulos_us_sim = [int(np.floor(m / p)) if p > 0 else 0 for m, p in zip(montos_us_sim, precios_us_sim)]

    df_us_sim = pd.DataFrame({
        "Activo / Instrumento (US)": activos_us_rf,
        "Ponderación (%)": np.round(pesos_us_tot * 100.0, 2),
        "Monto Asignado ($ MXN)": np.round(montos_us_sim, 2),
        "Precio de Cierre ($)": np.round(precios_us_sim, 2),
        "Títulos Comprados": titulos_us_sim,
    })

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown(f"**Sub-Portafolio Mexicano — Capital: ${cap_mx_sim:,.2f} MXN**")
        st.dataframe(df_mx_sim, use_container_width=True)
    with col_t2:
        st.markdown(f"**Sub-Portafolio Americano — Capital: ${cap_us_sim:,.2f} MXN**")
        st.dataframe(df_us_sim, use_container_width=True)

    st.divider()

    st.subheader("6. Análisis Integral Bootstrap + Stop-Loss (-10% -> Refugio RF) + Tipo de Cambio")

    # ==============================================================================
    # TABLAS DETALLADAS DE SIMULACIÓN BOOTSTRAP CON STOP-LOSS (-10% -> REFUGIO RF)
    # Y EFECTO CAMBIARIO (USD/MXN) POR HORIZONTE (1 AÑO, 2 AÑOS, 3 AÑOS)
    # ==============================================================================
    activos_mx = CONFIG_PORTAFOLIOS["mx"]["empresas"]
    activos_us = CONFIG_PORTAFOLIOS["us"]["empresas"]
    todos_activos = activos_mx + activos_us
    ponderacion_rf_total = ponderacion_rf

    periodos_global = {
        "1 Año": fecha_fin - pd.DateOffset(years=1),
        "2 Años": fecha_fin - pd.DateOffset(years=2),
        "3 Años": fecha_fin - pd.DateOffset(years=3),
    }

    # Tasas libres de riesgo triangulares para simular diariamente el refugio y la renta fija
    tasas_cetes_refugio = {
        "1 Año":  {"min": 0.0613, "moda": 0.0681, "max": 0.0747},
        "2 Años": {
            "min": 0.0613,
            "moda": 0.0681,
            "max": 0.1040
        },
        "3 Años": {
            "min": 0.0613,
            "moda": 0.1100,
            "max": 0.1130
        }
    }

    tasas_tbills_refugio = {
        "1 Año":  {"min": 0.0352, "moda": 0.0360, "max": 0.0399},
        "2 Años": {
            "min": 0.0352,
            "moda": 0.0360,
            "max": 0.0465
        },
        "3 Años": {
            "min": 0.0352,
            "moda": 0.0525,
            "max": 0.0536
        }
    }

    num_sim_tablas = 10000
    dias_sim_tablas = 252
    stop_loss_umbral = -0.10

    tablas_distribucion_dinamica = {}
    tablas_resultados_porcentajes = {}
    tablas_resultados_nominales = {}
    tablas_ranking_stoploss = {}

    np.random.seed(42)

    with st.spinner("Ejecutando Análisis Integral Bootstrap + Stop-Loss + Tipo de Cambio..."):
        for periodo_nombre in ['1 Año', '2 Años', '3 Años']:
            st.markdown("---")
            st.markdown(f"### ANÁLISIS INTEGRAL BOOTSTRAP + STOP-LOSS (-10% -> REFUGIO RF) + TIPO DE CAMBIO | {periodo_nombre.upper()}")

            fecha_inicio_p = periodos_global[periodo_nombre].strftime('%Y-%m-%d')
            fecha_fin_p = fecha_fin.strftime('%Y-%m-%d')

            # Descargar precios de acciones y tipo de cambio USD/MXN
            datos_activos = descargar_precios(tuple(todos_activos), fecha_inicio_p, fecha_fin_p)
            datos_fx = descargar_precios(('MXN=X',), fecha_inicio_p, fecha_fin_p)
            if isinstance(datos_fx, pd.DataFrame) and not datos_fx.empty:
                datos_fx = datos_fx.iloc[:, 0]

            rend_diarios_act = datos_activos.pct_change().dropna()
            rend_diarios_fx = datos_fx.pct_change().dropna().values if len(datos_fx) > 1 else np.array([])
            if len(rend_diarios_fx) == 0:
                rend_diarios_fx = np.zeros(len(rend_diarios_act))

            tc_spot = float(datos_fx.iloc[-1]) if len(datos_fx) > 0 else 20.00

            # Pesos de Renta Variable del Portafolio Global (suman 0.70)
            pesos_rv = pesos_globales_periodos[periodo_nombre]
            pesos_rv_mx = pesos_rv[:5]
            pesos_rv_us = pesos_rv[5:]

            w_rv_mx = float(np.sum(pesos_rv_mx))
            w_rv_us = float(np.sum(pesos_rv_us))

            # Distribución dinámica de Renta Fija proporcional (30/70 respecto a cada mercado)
            w_rf_mx = w_rv_mx * (ponderacion_rf_total / ponderacion_acciones)
            w_rf_us = w_rv_us * (ponderacion_rf_total / ponderacion_acciones)

            inv_rv_mx = w_rv_mx * inversion_total
            inv_rf_mx = w_rf_mx * inversion_total
            inv_rv_us_mxn = w_rv_us * inversion_total
            inv_rf_us_mxn = w_rf_us * inversion_total

            inv_rv_us_usd = inv_rv_us_mxn / tc_spot
            inv_rf_us_usd = inv_rf_us_mxn / tc_spot

            # --------------------------------------------------------------------------
            # TABLA 1: Distribución Dinámica del Capital Total
            # --------------------------------------------------------------------------
            df_dist_dinamica = pd.DataFrame({
                'Componente / Mercado': [
                    'Acciones México (Optimizado W)',
                    'Deuda México (CETES)',
                    'Acciones EE. UU. (Optimizado W en USD)',
                    'Deuda EE. UU. (T-Bills en USD)'
                ],
                'Peso Dinámico (Mín. Varianza)': [
                    f"{w_rv_mx * 100:.2f}%",
                    f"{w_rf_mx * 100:.2f}%",
                    f"{w_rv_us * 100:.2f}%",
                    f"{w_rf_us * 100:.2f}%"
                ],
                'Inversión Asignada (MXN)': [
                    f"${inv_rv_mx:,.2f}",
                    f"${inv_rf_mx:,.2f}",
                    f"${inv_rv_us_mxn:,.2f}",
                    f"${inv_rf_us_mxn:,.2f}"
                ],
                'Tipo de Instrumento': [
                    'Renta Variable MX',
                    'Renta Fija MX',
                    'Renta Variable USA',
                    'Renta Fija USA'
                ]
            })
            tablas_distribucion_dinamica[periodo_nombre] = df_dist_dinamica

            # Simular tasas diarias de CETES y T-Bills (distribución triangular anual -> tasa diaria)
            c_params = tasas_cetes_refugio[periodo_nombre]
            t_params = tasas_tbills_refugio[periodo_nombre]

            tasas_anuales_cetes = np.random.triangular(
                c_params['min'], c_params['moda'], c_params['max'],
                size=(dias_sim_tablas, num_sim_tablas)
            )
            tasas_anuales_tbills = np.random.triangular(
                t_params['min'], t_params['moda'], t_params['max'],
                size=(dias_sim_tablas, num_sim_tablas)
            )

            rend_diario_cetes = (1.0 + tasas_anuales_cetes) ** (1.0 / 252.0) - 1.0
            rend_diario_tbills = (1.0 + tasas_anuales_tbills) ** (1.0 / 252.0) - 1.0

            # Factor acumulado de refugio desde el día d hasta el día 252
            factor_cetes_acum = np.cumprod(1.0 + rend_diario_cetes, axis=0)
            factor_tbills_acum = np.cumprod(1.0 + rend_diario_tbills, axis=0)

            factor_total_cetes = factor_cetes_acum[-1, :]
            factor_total_tbills = factor_tbills_acum[-1, :]

            # Simular trayectorias Bootstrap del Tipo de Cambio USD/MXN
            idx_fx = np.random.choice(len(rend_diarios_fx), size=(dias_sim_tablas, num_sim_tablas), replace=True)
            rend_sim_fx = rend_diarios_fx[idx_fx]
            factor_fx = np.prod(1.0 + rend_sim_fx, axis=0)  # TC_final / TC_inicial

            # Simular cada acción con Stop-Loss individual (-10% -> refugio en CETES o T-Bills)
            factores_finales_activos = np.zeros((len(todos_activos), num_sim_tablas))
            conteo_salidas_sl = []
            for i, activo in enumerate(todos_activos):
                rend_act = rend_diarios_act[activo].values
                idx_act = np.random.choice(len(rend_act), size=(dias_sim_tablas, num_sim_tablas), replace=True)
                rend_sim_act = rend_act[idx_act]

                trayectorias = np.cumprod(1.0 + rend_sim_act, axis=0) - 1.0
                es_mx = activo in activos_mx
                factor_rf_acum = factor_cetes_acum if es_mx else factor_tbills_acum
                factor_rf_total = factor_total_cetes if es_mx else factor_total_tbills

                quiebres = trayectorias <= stop_loss_umbral
                hubo_salida = np.any(quiebres, axis=0)
                primer_dia_salida = np.argmax(quiebres, axis=0)

                # Si no toca Stop-Loss, conserva el factor final de la acción
                factor_activo = 1.0 + trayectorias[-1, :]

                # Si toca Stop-Loss en el día d, sale con (1 + stop_loss_umbral) y se refugia en RF el resto del año
                cols_salida = np.where(hubo_salida)[0]
                if len(cols_salida) > 0:
                    dias_salida = primer_dia_salida[cols_salida]
                    crecimiento_rf_restante = factor_rf_total[cols_salida] / factor_rf_acum[dias_salida, cols_salida]
                    factor_activo[cols_salida] = (1.0 + stop_loss_umbral) * crecimiento_rf_restante

                factores_finales_activos[i, :] = factor_activo

                # Registrar en Ranking de Salidas por Stop-Loss (solo activos con peso > 0)
                if pesos_rv[i] > 0:
                    veces_salio = int(np.sum(hubo_salida))
                    conteo_salidas_sl.append({
                        'Mercado': 'MX México' if es_mx else 'US EE. UU.',
                        'Acción': activo.replace('.MX', ''),
                        'Veces que Salió (-10%)': veces_salio,
                        '_pct': (veces_salio / num_sim_tablas) * 100.0
                    })

            # --------------------------------------------------------------------------
            # TABLA 4: Ranking de Salidas por Stop-Loss
            # --------------------------------------------------------------------------
            df_ranking = pd.DataFrame(conteo_salidas_sl).sort_values(
                by='Veces que Salió (-10%)', ascending=False
            ).reset_index(drop=True)
            df_ranking['% de Simulaciones'] = df_ranking['_pct'].map(lambda x: f"{x:.2f}%")
            df_ranking['Veces que Salió (-10%)'] = df_ranking['Veces que Salió (-10%)'].map(lambda x: f"{x:,}")
            df_ranking = df_ranking.drop(columns=['_pct'])
            tablas_ranking_stoploss[periodo_nombre] = df_ranking

            # --------------------------------------------------------------------------
            # CÁLCULO DE SERIES DE VALOR FINAL Y RENDIMIENTOS POR COMPONENTE (10,000 SIMS)
            # --------------------------------------------------------------------------
            # 1) Renta Variable México (MXN)
            if inv_rv_mx > 0:
                montos_ini_rv_mx = pesos_rv_mx * inversion_total
                val_fin_rv_mx = np.dot(montos_ini_rv_mx, factores_finales_activos[:5, :])
                ret_rv_mx = (val_fin_rv_mx / inv_rv_mx) - 1.0
            else:
                val_fin_rv_mx = np.zeros(num_sim_tablas)
                ret_rv_mx = np.zeros(num_sim_tablas)

            # 2) Renta Variable EE. UU. (USD y MXN)
            if inv_rv_us_mxn > 0:
                montos_ini_rv_us_usd = (pesos_rv_us * inversion_total) / tc_spot
                val_fin_rv_us_usd = np.dot(montos_ini_rv_us_usd, factores_finales_activos[5:, :])
                ret_rv_us_usd = (val_fin_rv_us_usd / inv_rv_us_usd) - 1.0
                val_fin_rv_us_mxn = val_fin_rv_us_usd * (tc_spot * factor_fx)
                ret_rv_us_mxn = (val_fin_rv_us_mxn / inv_rv_us_mxn) - 1.0
            else:
                val_fin_rv_us_usd = np.zeros(num_sim_tablas)
                ret_rv_us_usd = np.zeros(num_sim_tablas)
                val_fin_rv_us_mxn = np.zeros(num_sim_tablas)
                ret_rv_us_mxn = np.zeros(num_sim_tablas)

            # 3) Renta Fija CETES (MXN)
            if inv_rf_mx > 0:
                val_fin_rf_mx = inv_rf_mx * factor_total_cetes
                ret_rf_mx = factor_total_cetes - 1.0
            else:
                val_fin_rf_mx = np.zeros(num_sim_tablas)
                ret_rf_mx = np.zeros(num_sim_tablas)

            # 4) Renta Fija T-Bills (USD y MXN)
            if inv_rf_us_mxn > 0:
                val_fin_rf_us_usd = inv_rf_us_usd * factor_total_tbills
                ret_rf_us_usd = factor_total_tbills - 1.0
                val_fin_rf_us_mxn = val_fin_rf_us_usd * (tc_spot * factor_fx)
                ret_rf_us_mxn = (val_fin_rf_us_mxn / inv_rf_us_mxn) - 1.0
            else:
                val_fin_rf_us_usd = np.zeros(num_sim_tablas)
                ret_rf_us_usd = np.zeros(num_sim_tablas)
                val_fin_rf_us_mxn = np.zeros(num_sim_tablas)
                ret_rf_us_mxn = np.zeros(num_sim_tablas)

            # 5) Efecto Cambiario y Diferencia Cambiaria Neta
            inv_total_us_mxn = inv_rv_us_mxn + inv_rf_us_mxn
            val_fin_us_sin_fx_mxn = (val_fin_rv_us_usd + val_fin_rf_us_usd) * tc_spot
            val_fin_us_con_fx_mxn = val_fin_rv_us_mxn + val_fin_rf_us_mxn
            dif_cambiaria_mxn = val_fin_us_con_fx_mxn - val_fin_us_sin_fx_mxn

            if inv_total_us_mxn > 0:
                ret_fx = factor_fx - 1.0
            else:
                ret_fx = np.zeros(num_sim_tablas)

            # 6) Portafolio Global Final (MXN)
            val_fin_global = val_fin_rv_mx + val_fin_rv_us_mxn + val_fin_rf_mx + val_fin_rf_us_mxn
            ret_global = (val_fin_global / inversion_total) - 1.0

            # Función auxiliar para construir filas de porcentajes
            def fila_porcentaje(ret_vec, val_vec, inv_ini):
                if inv_ini <= 0 and np.all(ret_vec == 0):
                    return {
                        'Rendimiento': '0.00%', 'Riesgo': '0.00%',
                        '5.0% CUTOFF': '$0.00', '5.0% VAR': '$0.00',
                        'Q1': '0.00%', 'Q2': '0.00%', 'Q3': '0.00%',
                        'Máximo': '0.00%', 'Mínimo': '0.00%'
                    }
                cutoff_val = np.percentile(val_vec, 5)
                var_mon = max(0.0, inv_ini - cutoff_val) if inv_ini > 0 else 0.0
                return {
                    'Rendimiento': f"{np.mean(ret_vec) * 100:.2f}%",
                    'Riesgo': f"{np.std(ret_vec) * 100:.2f}%",
                    '5.0% CUTOFF': f"${cutoff_val:,.2f}",
                    '5.0% VAR': f"${var_mon:,.2f}",
                    'Q1': f"{np.percentile(ret_vec, 25) * 100:.2f}%",
                    'Q2': f"{np.percentile(ret_vec, 50) * 100:.2f}%",
                    'Q3': f"{np.percentile(ret_vec, 75) * 100:.2f}%",
                    'Máximo': f"{np.max(ret_vec) * 100:.2f}%",
                    'Mínimo': f"{np.min(ret_vec) * 100:.2f}%"
                }

            # --------------------------------------------------------------------------
            # TABLA 2: Resultados Finales en Porcentajes
            # --------------------------------------------------------------------------
            filas_pct = {
                'Portafolio Global Final (MXN)': fila_porcentaje(ret_global, val_fin_global, inversion_total),
                'Portafolio Renta Variable México (MXN)': fila_porcentaje(ret_rv_mx, val_fin_rv_mx, inv_rv_mx),
                'Portafolio Renta Variable EE. UU. (MXN)': fila_porcentaje(ret_rv_us_mxn, val_fin_rv_us_mxn, inv_rv_us_mxn),
                'Portafolio Renta Fija CETES (MXN)': fila_porcentaje(ret_rf_mx, val_fin_rf_mx, inv_rf_mx),
                'Portafolio Renta Fija T-Bills (MXN)': fila_porcentaje(ret_rf_us_mxn, val_fin_rf_us_mxn, inv_rf_us_mxn),
                'Efecto Rendimiento Cambiario': fila_porcentaje(ret_fx, np.zeros(num_sim_tablas), 0.0)
            }
            df_res_pct = pd.DataFrame.from_dict(filas_pct, orient='index')
            tablas_resultados_porcentajes[periodo_nombre] = df_res_pct

            # Función auxiliar para construir filas nominales
            def fila_nominal(val_vec, inv_ini, es_diferencia=False):
                if inv_ini <= 0 and np.all(val_vec == 0):
                    return {
                        'Inversión Inicial': '$0.00', 'Valor esperado': '$0.00', 'Riesgo': '$0.00',
                        '5.0% CUTOFF': '$0.00', '5.0% VAR': '$0.00',
                        'Q1': '$0.00', 'Q2': '$0.00', 'Q3': '$0.00',
                        'Máximo': '$0.00', 'Mínimo': '$0.00'
                    }
                cutoff_val = np.percentile(val_vec, 5)
                var_mon = max(0.0, inv_ini - cutoff_val) if not es_diferencia else abs(min(0.0, cutoff_val))
                return {
                    'Inversión Inicial': f"${inv_ini:,.2f}",
                    'Valor esperado': f"${np.mean(val_vec):,.2f}",
                    'Riesgo': f"${np.std(val_vec):,.2f}",
                    '5.0% CUTOFF': f"${cutoff_val:,.2f}",
                    '5.0% VAR': f"${var_mon:,.2f}",
                    'Q1': f"${np.percentile(val_vec, 25):,.2f}",
                    'Q2': f"${np.percentile(val_vec, 50):,.2f}",
                    'Q3': f"${np.percentile(val_vec, 75):,.2f}",
                    'Máximo': f"${np.max(val_vec):,.2f}",
                    'Mínimo': f"${np.min(val_vec):,.2f}"
                }

            # --------------------------------------------------------------------------
            # TABLA 3: Resultados Finales en Cantidades Nominales
            # --------------------------------------------------------------------------
            filas_nom = {
                'Portafolio Global Final (MXN)': fila_nominal(val_fin_global, inversion_total),
                'Portafolio Renta Variable México (MXN)': fila_nominal(val_fin_rv_mx, inv_rv_mx),
                'Portafolio Renta Variable EE. UU. (MXN)': fila_nominal(val_fin_rv_us_mxn, inv_rv_us_mxn),
                'Portafolio Renta Variable EE. UU. (USD)': fila_nominal(val_fin_rv_us_usd, inv_rv_us_usd),
                'Portafolio Renta Fija CETES (MXN)': fila_nominal(val_fin_rf_mx, inv_rf_mx),
                'Portafolio Renta Fija T-Bills (MXN)': fila_nominal(val_fin_rf_us_mxn, inv_rf_us_mxn),
                'Portafolio Renta Fija T-Bills (USD)': fila_nominal(val_fin_rf_us_usd, inv_rf_us_usd),
                'Diferencia Cambiaria Neta (RV USA + T-Bills en MXN)': fila_nominal(dif_cambiaria_mxn, 0.0, es_diferencia=True)
            }
            df_res_nom = pd.DataFrame.from_dict(filas_nom, orient='index')
            tablas_resultados_nominales[periodo_nombre] = df_res_nom

            # Mostrar las 4 tablas generadas para el periodo
            st.markdown(f"**💰 Distribución Dinámica del Capital Total (${inversion_total:,.2f} MXN) — {periodo_nombre}**")
            st.dataframe(df_dist_dinamica, use_container_width=True)

            st.markdown(f"**📊 Resultados Finales en Porcentajes (10,000 Simulaciones Bootstrap + Stop-Loss Individual 10%) — {periodo_nombre}**")
            st.dataframe(df_res_pct, use_container_width=True)

            st.markdown(f"**💵 Resultados Finales en Cantidades Nominales (MXN, USD y Diferencia Cambiaria Neta) — {periodo_nombre}**")
            st.dataframe(df_res_nom, use_container_width=True)
            st.caption(
                f"Resumen Global ({periodo_nombre}) -> "
                f"Rendimiento Esperado: {np.mean(ret_global)*100:.2f}% | "
                f"Volatilidad (Riesgo): {np.std(ret_global)*100:.2f}% | "
                f"VaR (5.0%): ${max(0.0, inversion_total - np.percentile(val_fin_global, 5)):,.2f} | "
                f"Mediana Final (Q2): ${np.percentile(val_fin_global, 50):,.2f}"
            )

            st.markdown(f"**🛡️ Ranking de Salidas por Stop-Loss (-10% Individual -> Refugio en CETES / T-Bills) — {periodo_nombre}**")
            st.dataframe(df_ranking, use_container_width=True)


# ==========================================
# 5. TRES PESTAÑAS PRINCIPALES
# ==========================================
st.title("📊 Modelación de Portafolios de Inversión")

tab_mx, tab_us, tab_gen = st.tabs([
    CONFIG_PORTAFOLIOS["mx"]["titulo_pestana"],
    CONFIG_PORTAFOLIOS["us"]["titulo_pestana"],
    "🌐 Portafolio General",
])

with tab_mx:
    renderizar_portafolio("mx")

with tab_us:
    renderizar_portafolio("us")

with tab_gen:
    renderizar_portafolio_general()
