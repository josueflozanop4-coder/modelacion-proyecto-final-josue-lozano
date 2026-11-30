import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(
    page_title="Modelación Financiera - Portafolio de Inversión",
    page_icon="📈",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. PARÁMETROS GENERALES Y PORTAFOLIOS
# ==========================================
PORTAFOLIOS = {
    "Portafolio Mexicano": {
        "empresas": ['AMXB.MX', 'BIMBOA.MX', 'CEMEXCPO.MX', 'KIMBERA.MX', 'WALMEX.MX'],
        "tasa_nombre": "CETES 28d",
        "tasas_tri": {
            "1 Año": (0.0700, 0.0850, 0.1050),
            "2 Años": (0.0850, 0.1025, 0.1125),
            "3 Años": (0.0950, 0.1100, 0.1150)
        },
        "moneda": "MXN"
    },
    "Portafolio Americano": {
        "empresas": ['AAPL', 'AMZN', 'MSFT', 'NVDA', 'TSLA'],
        "tasa_nombre": "T-Bills 3M",
        "tasas_tri": {
            "1 Año": (0.0380, 0.0430, 0.0480),
            "2 Años": (0.0420, 0.0490, 0.0540),
            "3 Años": (0.0450, 0.0510, 0.0550)
        },
        "moneda": "USD"
    },
    "Portafolio Global": {
        "empresas": [
            'AMXB.MX', 'BIMBOA.MX', 'CEMEXCPO.MX', 'KIMBERA.MX', 'WALMEX.MX',
            'AAPL', 'AMZN', 'MSFT', 'NVDA', 'TSLA'
        ],
        "tasa_nombre": "Tasa Mixta (CETES / T-Bills)",
        "tasas_tri": {
            "1 Año": (0.0540, 0.0640, 0.0765),
            "2 Años": (0.0635, 0.0758, 0.0833),
            "3 Años": (0.0700, 0.0805, 0.0850)
        },
        "moneda": "Mixta"
    }
}

FECHA_FIN = pd.to_datetime('2026-09-18')

# ==========================================
# 3. FUNCIONES CON CACHÉ PARA RENDIMIENTO
# ==========================================
@st.cache_data(show_spinner=False)
def descargar_datos(tickers, fecha_inicio_str, fecha_fin_str):
    raw = yf.download(tickers, start=fecha_inicio_str, end=fecha_fin_str, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        datos = raw['Close']
    else:
        datos = raw[['Close']] if 'Close' in raw.columns else raw
    return datos.dropna()

@st.cache_data(show_spinner=False)
def ejecutar_macro_simulacion(rend_medio_anual, cov_anualizada, tasa_params, n_bloques=1000, n_sims=5000, semilla=42):
    rng = np.random.default_rng(semilla)
    n_activos = len(rend_medio_anual)
    mu = rend_medio_anual.values
    sigma_mat = cov_anualizada.values

    t_min, t_moda, t_max = tasa_params

    sharpes_locales = np.zeros(n_bloques)
    mejor_sharpe_global = -np.inf
    mejores_pesos_global = np.zeros(n_activos)
    mejor_ret_global = 0.0
    mejor_vol_global = 0.0
    mejor_rf_global = 0.0

    for b in range(n_bloques):
        # Pesos aleatorios en acciones (70% del portafolio total)
        w_raw = rng.random((n_sims, n_activos))
        w_eq = (w_raw / w_raw.sum(axis=1, keepdims=True)) * 0.70

        # Tasa libre de riesgo estocástica triangular (30% del portafolio total)
        rf_sim = rng.triangular(t_min, t_moda, t_max, size=n_sims)

        ret_port = w_eq @ mu + 0.30 * rf_sim
        vol_port = np.sqrt(np.einsum('ij,jk,ik->i', w_eq, sigma_mat, w_eq))
        sharpe_port = (ret_port - rf_sim) / vol_port

        idx_max = np.argmax(sharpe_port)
        sharpe_bloque = sharpe_port[idx_max]
        sharpes_locales[b] = sharpe_bloque

        if sharpe_bloque > mejor_sharpe_global:
            mejor_sharpe_global = sharpe_bloque
            mejores_pesos_global = w_eq[idx_max]
            mejor_ret_global = ret_port[idx_max]
            mejor_vol_global = vol_port[idx_max]
            mejor_rf_global = rf_sim[idx_max]

    return {
        "sharpes_locales": sharpes_locales,
        "mejor_sharpe": mejor_sharpe_global,
        "mejores_pesos": mejores_pesos_global,
        "mejor_ret": mejor_ret_global,
        "mejor_vol": mejor_vol_global,
        "mejor_rf": mejor_rf_global
    }

# ==========================================
# 4. BARRA LATERAL (CONTROLES)
# ==========================================
st.sidebar.header("⚙️ Configuración del Análisis")

horizonte = st.sidebar.radio(
    "Selecciona el Horizonte Temporal:",
    options=["1 Año", "2 Años", "3 Años"],
    index=0
)

anos_map = {"1 Año": 1, "2 Años": 2, "3 Años": 3}
fecha_inicio = FECHA_FIN - pd.DateOffset(years=anos_map[horizonte])

st.sidebar.markdown("---")
st.sidebar.subheader("Parámetros de Simulación")
ejecutar_sim = st.sidebar.checkbox("Incluir Macro-Simulación Monte Carlo (70% RV / 30% RF)", value=True)
n_bloques = st.sidebar.number_input("Bloques de simulación", min_value=100, max_value=2000, value=1000, step=100)
n_sims = st.sidebar.number_input("Simulaciones por bloque", min_value=500, max_value=10000, value=5000, step=500)
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=1, max_value=9999, value=42)

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Ventana de análisis:**\n"
    f"Inicio: `{fecha_inicio.strftime('%Y-%m-%d')}`\n"
    f"Fin: `{FECHA_FIN.strftime('%Y-%m-%d')}`"
)

# ==========================================
# 5. FUNCIÓN DE RENDERIZADO POR PESTAÑA
# ==========================================
def render_portafolio(nombre_portafolio, config):
    empresas = config["empresas"]
    tasa_nombre = config["tasa_nombre"]
    tasa_params = config["tasas_tri"][horizonte]

    st.subheader(f"{nombre_portafolio} — Horizonte: {horizonte}")
    st.caption(f"Periodo evaluado: {fecha_inicio.strftime('%Y-%m-%d')} a {FECHA_FIN.strftime('%Y-%m-%d')} | Activos: {', '.join(empresas)}")

    with st.spinner(f"Descargando datos históricos de {nombre_portafolio}..."):
        datos = descargar_datos(
            empresas,
            fecha_inicio.strftime('%Y-%m-%d'),
            FECHA_FIN.strftime('%Y-%m-%d')
        )

    if datos.empty:
        st.error("No se pudieron obtener datos históricos para los tickers seleccionados en este periodo.")
        return

    # A. Tablas de precios y resumen estadístico
    st.markdown("### 1. Precios de Cierre y Resumen Estadístico")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown(f"**Primeras filas de precios de cierre ({horizonte})**")
        st.dataframe(datos.head(), use_container_width=True)
    with col_t2:
        st.markdown(f"**Resumen estadístico de precios ({horizonte})**")
        st.dataframe(datos.describe(), use_container_width=True)

    # B. Gráfico Base 100
    st.markdown("### 2. Rendimiento Relativo (Base 100)")
    fig_base100, ax1 = plt.subplots(figsize=(12, 4.5))
    for columna in datos.columns:
        serie_normalizada = (datos[columna] / datos[columna].dropna().iloc[0]) * 100
        ax1.plot(datos.index, serie_normalizada, label=columna, linewidth=1.6)

    ax1.set_title(f'Rendimiento Relativo (Base 100) - {nombre_portafolio} ({horizonte})', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Fecha', fontsize=11)
    ax1.set_ylabel('Valor Normalizado (Base 100)', fontsize=11)
    ax1.legend(title='Empresas', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_base100)
    plt.close(fig_base100)

    # C. Rendimientos y Matriz de Covarianza
    st.markdown("### 3. Rendimientos Logarítmicos y Matriz de Covarianza Anualizada")
    rendimientos_log = np.log(datos / datos.shift(1)).dropna()
    cov_anualizada = rendimientos_log.cov() * 252
    rend_medio_anual = rendimientos_log.mean() * 252
    vol_anual = rendimientos_log.std() * np.sqrt(252)

    df_metricas = pd.DataFrame({
        "Rendimiento Anual Esperado (%)": rend_medio_anual * 100,
        "Volatilidad Anual (%)": vol_anual * 100
    })

    col_c1, col_c2 = st.columns([1.1, 1])
    with col_c1:
        st.markdown("**Matriz de Covarianza Anualizada**")
        st.dataframe(cov_anualizada.style.format("{:.4f}"), use_container_width=True)
        st.markdown("**Métricas Anualizadas por Activo**")
        st.dataframe(df_metricas.style.format("{:.2f}%"), use_container_width=True)

    with col_c2:
        st.markdown("**Mapa de Calor de Covarianza**")
        fig_cov, ax2 = plt.subplots(figsize=(7, 5))
        sns.heatmap(cov_anualizada, annot=True, cmap="YlGnBu", fmt=".4f", ax=ax2)
        ax2.set_title(f"Covarianza Anualizada ({horizonte})", fontsize=12, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_cov)
        plt.close(fig_cov)

    # D. Macro-Simulación Monte Carlo (70% Renta Variable / 30% Renta Fija)
    if ejecutar_sim:
        st.markdown("---")
        st.markdown(f"### 4. Optimización Monte Carlo (70% Acciones / 30% {tasa_nombre})")
        st.caption(
            f"Distribución Triangular {tasa_nombre} ({horizonte}): "
            f"Mín = {tasa_params[0]*100:.2f}%, Moda = {tasa_params[1]*100:.2f}%, Máx = {tasa_params[2]*100:.2f}% | "
            f"{n_bloques:,} bloques × {n_sims:,} simulaciones"
        )

        with st.spinner("Ejecutando macro-simulación de Máximo Ratio de Sharpe..."):
            res_sim = ejecutar_macro_simulacion(
                rend_medio_anual,
                cov_anualizada,
                tasa_params,
                n_bloques=int(n_bloques),
                n_sims=int(n_sims),
                semilla=int(semilla)
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ratio de Sharpe Máximo", f"{res_sim['mejor_sharpe']:.4f}")
        m2.metric("Rendimiento Esperado Anual", f"{res_sim['mejor_ret']*100:.2f}%")
        m3.metric("Volatilidad Anual", f"{res_sim['mejor_vol']*100:.2f}%")
        m4.metric(f"Tasa {tasa_nombre} Óptima", f"{res_sim['mejor_rf']*100:.2f}%")

        col_s1, col_s2 = st.columns([1, 1.2])
        with col_s1:
            st.markdown("**Asignación Óptima de Capital (100%)**")
            etiquetas = list(datos.columns) + [tasa_nombre]
            pesos_pct = list(np.round(res_sim['mejores_pesos'] * 100, 2)) + [30.00]
            df_pesos = pd.DataFrame({
                "Activo": etiquetas,
                "Peso Óptimo (%)": pesos_pct
            })
            st.dataframe(df_pesos, use_container_width=True, hide_index=True)

        with col_s2:
            st.markdown("**Distribución KDE de Máximos Sharpe Locales**")
            fig_kde, ax3 = plt.subplots(figsize=(7, 4))
            sns.histplot(res_sim['sharpes_locales'], kde=True, color="#1f77b4", ax=ax3)
            ax3.axvline(res_sim['mejor_sharpe'], color="crimson", linestyle="--", linewidth=1.8,
                        label=f"Máximo Global: {res_sim['mejor_sharpe']:.4f}")
            ax3.set_title(f"Distribución de Máximos Sharpe ({n_bloques} bloques)", fontsize=11, fontweight='bold')
            ax3.set_xlabel("Ratio de Sharpe")
            ax3.set_ylabel("Frecuencia")
            ax3.legend()
            plt.tight_layout()
            st.pyplot(fig_kde)
            plt.close(fig_kde)

# ==========================================
# 6. ENCABEZADO Y PESTAÑAS PRINCIPALES
# ==========================================
st.title("📊 Modelación Financiera — Portafolios de Inversión")
st.markdown("Análisis histórico, matrices de covarianza anualizadas y optimización Monte Carlo por horizonte temporal.")

tab_mex, tab_usa, tab_glob = st.tabs([
    "🇲🇽 Portafolio Mexicano",
    "🇺🇸 Portafolio Americano",
    "🌎 Portafolio Global"
])

with tab_mex:
    render_portafolio("Portafolio Mexicano", PORTAFOLIOS["Portafolio Mexicano"])

with tab_usa:
    render_portafolio("Portafolio Americano", PORTAFOLIOS["Portafolio Americano"])

with tab_glob:
    render_portafolio("Portafolio Global", PORTAFOLIOS["Portafolio Global"])
