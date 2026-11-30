# -*- coding: utf-8 -*-
"""
Aplicación Streamlit - Portafolio Mexicano, Americano y Portafolio General (GMV)
"""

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
            "1 Año":  {"min": 6.13, "moda": 6.81, "max": 7.47},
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
            "1 Año":  {"min": 3.52, "moda": 3.60, "max": 3.99},
            "2 Años": {"min": 3.52, "moda": 3.60, "max": 4.65},
            "3 Años": {"min": 3.52, "moda": 5.25, "max": 5.36},
        },
    },
}

TASAS_RF_GLOBAL_PROMEDIO = {
    "1 Año":  {"cetes": 6.81 / 100.0, "tbills": 3.60 / 100.0},
    "2 Años": {"cetes": 6.81 / 100.0, "tbills": 3.60 / 100.0},
    "3 Años": {"cetes": 11.00 / 100.0, "tbills": 5.25 / 100.0},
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
        r_log = np.log(datos_p / datos_p.shift(1)).dropna()
        cov_anual = r_
