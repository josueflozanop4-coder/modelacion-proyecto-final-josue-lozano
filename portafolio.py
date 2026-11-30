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
