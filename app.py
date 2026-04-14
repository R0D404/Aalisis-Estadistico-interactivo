import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import shapiro
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="StatLab Pro", page_icon="📊", layout="wide")

# ---------------- FUNCIONES ----------------

def descriptive_stats(series):
    return {
        "n": len(series),
        "mean": series.mean(),
        "median": series.median(),
        "std": series.std(),
        "var": series.var(),
        "skew": series.skew(),
        "kurt": series.kurt(),
    }

def detect_outliers(series):
    q1, q3 = series.quantile(.25), series.quantile(.75)
    iqr = q3 - q1
    return series[(series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)]

def plot_data(series):
    fig, ax = plt.subplots(1,3, figsize=(14,4))

    ax[0].hist(series, bins=20)
    ax[0].set_title("Histograma")

    kde = stats.gaussian_kde(series)
    x = np.linspace(series.min(), series.max(), 200)
    ax[1].plot(x, kde(x))
    ax[1].set_title("KDE")

    ax[2].boxplot(series)
    ax[2].set_title("Boxplot")

    return fig

def z_test(data, mu0, sigma, alt, alpha):
    n = len(data)
    x = data.mean()
    z = (x - mu0) / (sigma / np.sqrt(n))

    if alt == "bilateral":
        p = 2*(1 - stats.norm.cdf(abs(z)))
        crit = stats.norm.ppf(1-alpha/2)
        reject = abs(z) > crit
    elif alt == "izquierda":
        p = stats.norm.cdf(z)
        crit = -stats.norm.ppf(1-alpha)
        reject = z < crit
    else:
        p = 1 - stats.norm.cdf(z)
        crit = stats.norm.ppf(1-alpha)
        reject = z > crit

    return z, p, crit, reject

# ---------------- SIDEBAR ----------------

st.sidebar.title("Datos")

option = st.sidebar.radio("Fuente", ["CSV","Sintéticos"])

if option == "CSV":
    file = st.sidebar.file_uploader("Sube CSV")
    if file:
        df = pd.read_csv(file)
        cols = df.select_dtypes(np.number).columns
        if len(cols) == 0:
            st.error("No hay columnas numéricas")
            st.stop()
        col = st.sidebar.selectbox("Variable", cols)
        data = df[col].dropna()
    else:
        data = None
else:
    n = st.sidebar.slider("n",30,500,100)
    data = pd.Series(np.random.normal(50,10,n))

# ---------------- MAIN ----------------

st.title("📊 StatLab Pro")

if data is None:
    st.info("Carga datos para comenzar")
    st.stop()

# -------- VISUALIZACIÓN --------
st.subheader("Distribución")

fig = plot_data(data)
st.pyplot(fig)

# -------- DIAGNÓSTICO --------
st.subheader("Diagnóstico")

skew = data.skew()
outliers = detect_outliers(data)

# Normalidad
_, p_norm = shapiro(data[:5000])
st.write("¿Distribución normal?")
st.write("Sí (no se rechaza)" if p_norm > 0.05 else "No")

# Sesgo
st.write("Sesgo:", "positivo" if skew>0 else "negativo" if skew<0 else "simétrico")

# Outliers
st.write("Outliers:", len(outliers))

# -------- PRUEBA Z --------
st.subheader("Prueba Z")

mu0 = st.number_input("H₀: μ", value=float(data.mean()))
sigma = st.number_input("σ", value=float(data.std()), min_value=0.0001)
alpha = st.selectbox("α",[0.01,0.05,0.1])
alt = st.selectbox("H₁",["bilateral","izquierda","derecha"])

if st.button("Ejecutar prueba"):

    if len(data) < 30:
        st.error("n debe ser ≥ 30")
        st.stop()

    z, p, crit, reject = z_test(data, mu0, sigma, alt, alpha)

    st.markdown("### Resultados")

    st.write(f"H₀: μ = {mu0}")
    if alt=="bilateral":
        st.write(f"H₁: μ ≠ {mu0}")
    elif alt=="izquierda":
        st.write(f"H₁: μ < {mu0}")
    else:
        st.write(f"H₁: μ > {mu0}")

    st.write(f"α = {alpha}")

    st.metric("Z", f"{z:.4f}")
    st.metric("p-value", f"{p:.4f}")

    if reject:
        st.error("Se rechaza H₀")
        st.write("Existe evidencia suficiente.")
    else:
        st.success("No se rechaza H₀")
        st.write("No hay evidencia suficiente.")
