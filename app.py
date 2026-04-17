# =============================================================================
#  StatLab Pro  |  Análisis Estadístico Profesional
#  Stack : Streamlit · Groq (llama-3.3-70b-versatile) · SciPy · Pandas
# =============================================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import shapiro
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, APIConnectionError, APIStatusError

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.family": "sans-serif"})

# ── Entorno ──────────────────────────────────────────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = "llama-3.3-70b-versatile"

# ── Config de página ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StatLab Pro",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
#  CSS  —  Estética Corporativa Industrial (inspirada en cobosrl.co)
# =============================================================================
CORPORATE_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Tokens ── */
:root {
    --bg-base:       #0a0c0f;
    --bg-surface:    #111418;
    --bg-card:       #161b22;
    --bg-hover:      #1c2330;
    --border:        #21262d;
    --border-accent: #e63946;
    --text-primary:  #e6edf3;
    --text-secondary:#8b949e;
    --text-muted:    #484f58;
    --accent-red:    #e63946;
    --accent-blue:   #388bfd;
    --accent-green:  #3fb950;
    --accent-amber:  #d29922;
    --radius-sm:     6px;
    --radius-md:     10px;
    --shadow-card:   0 1px 3px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.25);
    --shadow-hover:  0 4px 12px rgba(0,0,0,.5), 0 16px 48px rgba(0,0,0,.3);
    --font-display:  'Space Grotesk', sans-serif;
    --font-body:     'DM Sans', sans-serif;
    --font-mono:     'JetBrains Mono', monospace;
    --transition:    all 0.2s ease;
}

/* ── Reset global ── */
html, body, [class*="css"] {
    font-family: var(--font-body);
    color: var(--text-primary);
    background-color: var(--bg-base);
}
.stApp { background-color: var(--bg-base); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

/* ── Main ── */
.main .block-container {
    padding: 2rem 3rem 4rem !important;
    max-width: 1400px;
}

/* ── Tipografía ── */
h1, h2, h3, h4 {
    font-family: var(--font-display) !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}
h1 { font-size: 2.2rem !important; font-weight: 700 !important; }
h2 { font-size: 1.35rem !important; font-weight: 600 !important; }

/* ── Inputs ── */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.875rem !important;
    transition: var(--transition);
}
[data-testid="stNumberInput"] input:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 2px rgba(56,139,253,0.2) !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}

/* ── Slider ── */
[data-testid="stSlider"] > div > div > div {
    background-color: var(--accent-red) !important;
}

/* ── Radio ── */
[data-testid="stRadio"] label {
    color: var(--text-secondary) !important;
    font-size: 0.875rem !important;
}

/* ── Botones ── */
.stButton > button {
    background: var(--accent-red) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-display) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0.5rem 1.4rem !important;
    transition: var(--transition) !important;
    box-shadow: 0 2px 8px rgba(230,57,70,0.3) !important;
}
.stButton > button:hover {
    background: #c1121f !important;
    box-shadow: 0 4px 16px rgba(230,57,70,0.45) !important;
    transform: translateY(-1px) !important;
}

/* ── Métricas ── */
[data-testid="stMetric"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 1rem 1.25rem !important;
    transition: var(--transition) !important;
}
[data-testid="stMetric"]:hover {
    border-color: var(--border-accent) !important;
    box-shadow: var(--shadow-hover) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 1.4rem !important;
    font-weight: 500 !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: var(--bg-card) !important;
    border: 1px dashed var(--border) !important;
    border-radius: var(--radius-md) !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }
</style>
"""


# =============================================================================
#  HTML HELPERS  — componentes reutilizables
# =============================================================================

def _label(text: str) -> str:
    return (
        f'<p style="margin:0 0 0.2rem;font-size:0.68rem;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:0.1em;color:#484f58;">{text}</p>'
    )


def _value(text: str, color: str = "#e6edf3", mono: bool = False) -> str:
    font = "JetBrains Mono, monospace" if mono else "DM Sans, sans-serif"
    return (
        f'<p style="margin:0;font-size:1.05rem;font-weight:500;'
        f'color:{color};font-family:{font};">{text}</p>'
    )


def _card(content: str, accent: str = "") -> str:
    border = f"border-left:3px solid {accent};" if accent else ""
    return (
        f'<div style="background:#161b22;border:1px solid #21262d;'
        f'border-radius:10px;padding:1.25rem 1.5rem;margin-bottom:0.75rem;'
        f'box-shadow:0 1px 3px rgba(0,0,0,.4);{border}">{content}</div>'
    )


def _section_header(title: str, subtitle: str = "") -> str:
    sub = (
        f'<p style="margin:0.2rem 0 0;font-size:0.82rem;color:#8b949e;">{subtitle}</p>'
        if subtitle else ""
    )
    return (
        f'<div style="margin:2.2rem 0 1rem;padding-bottom:0.75rem;'
        f'border-bottom:1px solid #21262d;">'
        f'<h2 style="margin:0;font-family:\'Space Grotesk\',sans-serif;'
        f'font-size:1.1rem;font-weight:700;color:#e6edf3;letter-spacing:-0.01em;">'
        f'{title}</h2>{sub}</div>'
    )


# =============================================================================
#  FUNCIONES DE DATOS  (cacheadas)
# =============================================================================

@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes, _filename: str) -> pd.DataFrame:
    """Carga y cachea un CSV. El argumento _filename fuerza re-cache en nuevo archivo."""
    import io
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def compute_descriptive(values: tuple) -> dict:
    """Calcula estadísticas descriptivas completas. Recibe tupla para ser hasheable."""
    s = pd.Series(values, dtype=float)
    _, p_norm = shapiro(s[:5000])
    skew_val  = float(s.skew())
    return {
        "n":         int(len(s)),
        "mean":      float(s.mean()),
        "median":    float(s.median()),
        "std":       float(s.std()),
        "var":       float(s.var()),
        "skew":      skew_val,
        "kurt":      float(s.kurt()),
        "min":       float(s.min()),
        "max":       float(s.max()),
        "p25":       float(s.quantile(0.25)),
        "p75":       float(s.quantile(0.75)),
        "is_normal": bool(p_norm > 0.05),
        "p_norm":    float(p_norm),
        "skew_type": (
            "positivo" if skew_val > 0 else
            "negativo" if skew_val < 0 else
            "simétrico"
        ),
    }


@st.cache_data(show_spinner=False)
def compute_outliers(values: tuple) -> tuple:
    """Detección IQR. Retorna (n_outliers, lista_valores) como tupla hasheable."""
    s   = pd.Series(values, dtype=float)
    q1  = s.quantile(0.25)
    q3  = s.quantile(0.75)
    iqr = q3 - q1
    out = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]
    return int(len(out)), tuple(out.tolist())


def z_test(arr: np.ndarray, mu0: float, sigma: float,
           alt: str, alpha: float) -> dict:
    """Prueba Z de una muestra. Retorna diccionario con todos los resultados."""
    n     = len(arr)
    x_bar = float(np.mean(arr))
    z     = (x_bar - mu0) / (sigma / np.sqrt(n))

    if alt == "bilateral":
        p      = float(2 * (1 - stats.norm.cdf(abs(z))))
        crit   = float(stats.norm.ppf(1 - alpha / 2))
        reject = abs(z) > crit
        region = f"|Z| > {crit:.4f}"
    elif alt == "izquierda":
        p      = float(stats.norm.cdf(z))
        crit   = float(-stats.norm.ppf(1 - alpha))
        reject = z < crit
        region = f"Z < {crit:.4f}"
    else:
        p      = float(1 - stats.norm.cdf(z))
        crit   = float(stats.norm.ppf(1 - alpha))
        reject = z > crit
        region = f"Z > {crit:.4f}"

    return {"z": z, "p": p, "crit": crit, "reject": reject,
            "region": region, "n": n, "x_bar": x_bar}


# =============================================================================
#  GRÁFICAS  —  Tema oscuro corporativo
# =============================================================================

_BG    = "#0a0c0f"
_CARD  = "#161b22"
_BORDER= "#21262d"
_RED   = "#e63946"
_BLUE  = "#388bfd"
_AMBER = "#d29922"
_TEXT  = "#e6edf3"
_MUTED = "#8b949e"


def _style_ax(ax: plt.Axes) -> None:
    """Aplica tema oscuro a un eje matplotlib."""
    ax.set_facecolor(_CARD)
    ax.tick_params(colors=_MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(_BORDER)
    ax.xaxis.label.set_color(_MUTED)
    ax.yaxis.label.set_color(_MUTED)
    ax.title.set_color(_TEXT)
    ax.grid(color=_BORDER, linewidth=0.5, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)


def plot_distribution(series: pd.Series, d: dict) -> plt.Figure:
    """Panel 3-en-1: Histograma+KDE · Boxplot · QQ-Plot."""
    fig = plt.figure(figsize=(16, 5), facecolor=_BG)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32)

    # ── 1 · Histograma + KDE ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    ax1.hist(series, bins=25, color=_BLUE, alpha=0.5,
             edgecolor=_BG, linewidth=0.4)
    kde = stats.gaussian_kde(series)
    xk  = np.linspace(series.min(), series.max(), 300)
    ax_twin = ax1.twinx()
    ax_twin.plot(xk, kde(xk), color=_RED, linewidth=2)
    ax_twin.set_yticks([])
    for sp in ax_twin.spines.values():
        sp.set_visible(False)
    ax_twin.set_facecolor("none")
    ax1.axvline(d["mean"],   color=_RED,   lw=1.5, ls="--",
                label=f"Media {d['mean']:.2f}")
    ax1.axvline(d["median"], color=_AMBER, lw=1.5, ls=":",
                label=f"Mediana {d['median']:.2f}")
    ax1.legend(fontsize=7, facecolor=_CARD, edgecolor=_BORDER, labelcolor=_TEXT)
    ax1.set_title("Histograma + KDE", fontsize=10, fontweight="600", pad=10)
    ax1.set_xlabel("Valor")
    ax1.set_ylabel("Frecuencia")

    # ── 2 · Boxplot ───────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    ax2.boxplot(
        series, vert=True, patch_artist=True, widths=0.45,
        medianprops=dict(color=_RED, linewidth=2),
        boxprops=dict(facecolor="#1c2330", edgecolor=_BLUE, linewidth=1.5),
        whiskerprops=dict(color=_MUTED, linewidth=1.2),
        capprops=dict(color=_MUTED, linewidth=1.5),
        flierprops=dict(marker="o", markerfacecolor=_RED,
                        markeredgecolor="none", markersize=4, alpha=0.7),
    )
    ax2.set_title("Boxplot", fontsize=10, fontweight="600", pad=10)
    ax2.set_xticks([])
    ax2.set_ylabel("Valor")

    # ── 3 · QQ-Plot ───────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    _style_ax(ax3)
    (osm, osr), (slope, intercept, _) = stats.probplot(series, dist="norm")
    ax3.scatter(osm, osr, s=14, color=_BLUE, alpha=0.65, edgecolors="none")
    lx = np.array([osm.min(), osm.max()])
    ax3.plot(lx, slope * lx + intercept, color=_RED, lw=1.8, ls="--")
    ax3.set_title("QQ-Plot  (Normalidad)", fontsize=10, fontweight="600", pad=10)
    ax3.set_xlabel("Cuantiles teóricos")
    ax3.set_ylabel("Cuantiles observados")

    fig.patch.set_facecolor(_BG)
    fig.tight_layout(pad=1.5)
    return fig


def plot_z_density(res: dict, alt: str, alpha: float) -> plt.Figure:
    """Curva normal estándar con región de rechazo y estadístico Z."""
    fig, ax = plt.subplots(figsize=(10, 3.8), facecolor=_BG)
    _style_ax(ax)

    x = np.linspace(-4.5, 4.5, 600)
    y = stats.norm.pdf(x)
    ax.plot(x, y, color=_BLUE, linewidth=2)
    ax.fill_between(x, y, alpha=0.07, color=_BLUE)

    c = res["crit"]
    if alt == "bilateral":
        ax.fill_between(x[x <= -abs(c)], y[x <= -abs(c)], color=_RED, alpha=0.35)
        ax.fill_between(x[x >=  abs(c)], y[x >=  abs(c)], color=_RED, alpha=0.35)
    elif alt == "izquierda":
        ax.fill_between(x[x <= c], y[x <= c], color=_RED, alpha=0.35)
    else:
        ax.fill_between(x[x >= c], y[x >= c], color=_RED, alpha=0.35)

    z_plot = float(np.clip(res["z"], -4.4, 4.4))
    ax.axvline(z_plot, color=_AMBER, linewidth=2, linestyle="--")
    ax.text(
        z_plot, max(y) * 0.58, f"  Z = {res['z']:.3f}",
        color=_AMBER, fontsize=8.5, va="center",
        bbox=dict(facecolor=_CARD, edgecolor=_BORDER, boxstyle="round,pad=0.3"),
    )
    ax.set_title(
        f"Distribución Normal Estándar  ·  α = {alpha}  ·  H₁: {alt}",
        fontsize=10, fontweight="600", pad=10,
    )
    ax.set_xlabel("Z")
    ax.set_ylabel("Densidad")
    fig.patch.set_facecolor(_BG)
    fig.tight_layout(pad=1.5)
    return fig


# =============================================================================
#  GROQ  —  Generación de Insights con llama-3.3-70b-versatile
# =============================================================================

def _build_prompt(d: dict, num_outliers: int,
                  z_result: dict | None,
                  mu0: float | None, alt: str | None) -> str:
    lines = [
        "Eres un analista estadístico senior. Redacta un RESUMEN EJECUTIVO en español "
        "claro y sin jerga excesiva, dirigido a un tomador de decisiones de negocio.\n",
        f"## Datos  (n = {d['n']:,})",
        f"- Media: {d['mean']:.4f}  |  Mediana: {d['median']:.4f}",
        f"- Desv. estándar: {d['std']:.4f}  |  Varianza: {d['var']:.4f}",
        f"- Sesgo: {d['skew_type']} ({d['skew']:.4f})  |  Curtosis: {d['kurt']:.4f}",
        f"- Rango: [{d['min']:.4f}, {d['max']:.4f}]",
        f"- Prueba de normalidad Shapiro-Wilk: "
        f"{'NORMAL' if d['is_normal'] else 'NO NORMAL'} (p = {d['p_norm']:.4f})",
        f"- Valores atípicos (IQR): {num_outliers}\n",
    ]
    if z_result and mu0 is not None:
        lines += [
            f"## Prueba Z  (H₀: μ = {mu0},  H₁: {alt})",
            f"- Estadístico Z: {z_result['z']:.4f}",
            f"- p-valor: {z_result['p']:.4f}",
            f"- Valor crítico: {z_result['crit']:.4f}",
            f"- Conclusión: {'SE RECHAZA H₀' if z_result['reject'] else 'NO SE RECHAZA H₀'}\n",
        ]
    sections = (
        "1) Caracterización de los datos, "
        "2) Normalidad y forma de la distribución, "
        "3) Valores atípicos, "
        + ("4) Interpretación de la prueba de hipótesis, " if z_result else "")
        + "5) Recomendaciones accionables."
    )
    lines.append(
        f"Estructura tu respuesta en: {sections} "
        "Sé conciso (máx. 280 palabras). Usa viñetas donde aporten claridad."
    )
    return "\n".join(lines)


def generate_insights(
    d: dict,
    num_outliers: int,
    z_result: dict | None = None,
    mu0: float | None = None,
    alt: str | None = None,
) -> str:
    """
    Llama a Groq con llama-3.3-70b-versatile y retorna el texto generado.
    Lanza ValueError con mensaje descriptivo si falla.
    """
    if not GROQ_API_KEY:
        raise ValueError(
            "No se encontró GROQ_API_KEY en el archivo `.env`.\n"
            "Agrega la línea:  GROQ_API_KEY=tu_clave_aqui"
        )

    client = Groq(api_key=GROQ_API_KEY)
    prompt = _build_prompt(d, num_outliers, z_result, mu0, alt)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un analista estadístico senior. "
                        "Respondes EXCLUSIVAMENTE en español. "
                        "Eres preciso, conciso y orientado al impacto de negocio."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.35,
            max_tokens=900,
        )
        return response.choices[0].message.content.strip()

    except APIConnectionError as exc:
        raise ValueError(f"Error de conexión a la API de Groq: {exc}") from exc
    except APIStatusError as exc:
        raise ValueError(
            f"Error de la API de Groq (HTTP {exc.status_code}): {exc.message}"
        ) from exc


# =============================================================================
#  SIDEBAR
# =============================================================================

def render_sidebar() -> pd.Series | None:
    """Renderiza el sidebar y retorna la Serie activa (o None)."""

    # Marca
    st.sidebar.markdown(
        '<div style="padding:1.5rem 1rem 1rem;border-bottom:1px solid #21262d;'
        'margin-bottom:1rem;">'
        '<p style="margin:0;font-family:\'Space Grotesk\',sans-serif;'
        'font-size:1.3rem;font-weight:700;color:#e6edf3;letter-spacing:-0.02em;">'
        "◈ StatLab Pro</p>"
        '<p style="margin:0.15rem 0 0;font-size:0.68rem;color:#484f58;'
        'text-transform:uppercase;letter-spacing:0.1em;">Statistical Analysis Engine</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        '<p style="font-size:0.68rem;color:#484f58;text-transform:uppercase;'
        'letter-spacing:0.1em;margin:0 0 0.4rem;">Fuente de Datos</p>',
        unsafe_allow_html=True,
    )
    source = st.sidebar.radio(
        "", ["📂  CSV propio", "⚡  Datos sintéticos"],
        label_visibility="collapsed",
    )

    data: pd.Series | None = None

    if "CSV" in source:
        st.sidebar.markdown("---")
        file = st.sidebar.file_uploader("Sube un CSV", type=["csv"])
        if file:
            df       = load_csv(file.read(), _filename=file.name)
            num_cols = df.select_dtypes(np.number).columns.tolist()
            if not num_cols:
                st.sidebar.error("El CSV no tiene columnas numéricas.")
            else:
                col  = st.sidebar.selectbox("Variable a analizar", num_cols)
                data = df[col].dropna().reset_index(drop=True)
                st.sidebar.markdown(
                    _card(
                        _label("Filas cargadas") + _value(f"{len(data):,}", mono=True),
                        accent="#388bfd",
                    ),
                    unsafe_allow_html=True,
                )
    else:
        st.sidebar.markdown("---")
        n_obs = st.sidebar.slider("Observaciones", 50, 2000, 200, step=50)
        dist  = st.sidebar.selectbox(
            "Distribución base",
            ["Normal", "Sesgada derecha", "Bimodal", "Uniforme"],
        )
        seed = int(st.sidebar.number_input("Semilla aleatoria", value=42, step=1))
        rng  = np.random.default_rng(seed)

        raw: np.ndarray
        if dist == "Normal":
            raw = rng.normal(50, 10, n_obs)
        elif dist == "Sesgada derecha":
            raw = rng.exponential(scale=15, size=n_obs) + 30
        elif dist == "Bimodal":
            raw = np.concatenate([
                rng.normal(35, 5, n_obs // 2),
                rng.normal(65, 5, n_obs - n_obs // 2),
            ])
        else:
            raw = rng.uniform(20, 80, n_obs)

        data = pd.Series(raw, name="sintético")

    # Estado API
    st.sidebar.markdown("---")
    if GROQ_API_KEY:
        st.sidebar.markdown(
            _card(
                _label("Groq API Key") + _value("● Conectado", color="#3fb950"),
                accent="#3fb950",
            ),
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"Modelo: `{GROQ_MODEL}`")
    else:
        st.sidebar.markdown(
            _card(
                _label("Groq API Key") + _value("○ Sin clave", color="#e63946"),
                accent="#e63946",
            ),
            unsafe_allow_html=True,
        )
        st.sidebar.caption("Agrega `GROQ_API_KEY` al archivo `.env`")

    return data


# =============================================================================
#  MAIN
# =============================================================================

def main() -> None:
    # CSS global
    st.markdown(CORPORATE_CSS, unsafe_allow_html=True)

    # Sidebar
    data = render_sidebar()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="padding:0 0 1.5rem;border-bottom:1px solid #21262d;margin-bottom:2rem;">'
        '<h1 style="margin:0;font-family:\'Space Grotesk\',sans-serif;'
        'font-size:2.2rem;font-weight:700;color:#e6edf3;letter-spacing:-0.03em;">'
        'StatLab <span style="color:#e63946;">Pro</span></h1>'
        '<p style="margin:0.35rem 0 0;font-size:0.85rem;color:#8b949e;">'
        f"Statistical Analysis Engine  ·  Powered by Groq / {GROQ_MODEL}</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    if data is None:
        st.markdown(
            _card(
                '<p style="color:#8b949e;margin:0;font-size:0.9rem;">'
                "⬅️  Selecciona una fuente de datos en el panel lateral para comenzar.</p>"
            ),
            unsafe_allow_html=True,
        )
        return

    # ── Estadísticas descriptivas ─────────────────────────────────────────────
    d               = compute_descriptive(tuple(data.to_numpy()))
    num_outliers, _ = compute_outliers(tuple(data.to_numpy()))

    st.markdown(
        _section_header("① Estadísticas Descriptivas", f"n = {d['n']:,} observaciones"),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Media",           f"{d['mean']:.4f}")
    c2.metric("Mediana",         f"{d['median']:.4f}")
    c3.metric("Desv. Estándar",  f"{d['std']:.4f}")
    c4.metric("Varianza",        f"{d['var']:.4f}")
    c5.metric("Sesgo",           f"{d['skew']:.4f}")
    c6.metric("Curtosis",        f"{d['kurt']:.4f}")

    c7, c8, c9, c10 = st.columns(4)
    c7.metric("Mínimo",    f"{d['min']:.4f}")
    c8.metric("Máximo",    f"{d['max']:.4f}")
    c9.metric("Q1 / Q3",  f"{d['p25']:.3f} / {d['p75']:.3f}")
    c10.metric("Outliers (IQR)", str(num_outliers))

    # Diagnóstico rápido
    nc      = "#3fb950" if d["is_normal"] else "#e63946"
    nl      = "Normal ✓" if d["is_normal"] else "No normal ✗"
    sc      = "#d29922"  if d["skew_type"] != "simétrico" else "#3fb950"
    oc      = "#e63946"  if num_outliers > 0 else "#3fb950"
    p_norm  = d["p_norm"]
    sw_lbl  = f"Shapiro-Wilk  p={p_norm:.4f}"

    st.markdown(
        _card(
            '<div style="display:flex;gap:2.5rem;flex-wrap:wrap;align-items:center;">'
            + _label(sw_lbl) + _value(nl, color=nc)
            + '<div style="width:1px;"></div>'
            + _label("Sesgo") + _value(d["skew_type"].capitalize(), color=sc)
            + '<div style="width:1px;"></div>'
            + _label("Valores Atípicos") + _value(str(num_outliers), color=oc, mono=True)
            + '<div style="width:1px;"></div>'
            + _label("Modelo") + _value(GROQ_MODEL, mono=True)
            + "</div>"
        ),
        unsafe_allow_html=True,
    )

    # ── Visualización ─────────────────────────────────────────────────────────
    st.markdown(
        _section_header("② Distribución & Forma",
                         "Histograma + KDE  ·  Boxplot  ·  QQ-Plot"),
        unsafe_allow_html=True,
    )
    with st.spinner("Renderizando gráficas…"):
        fig = plot_distribution(data, d)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── Prueba Z ──────────────────────────────────────────────────────────────
    st.markdown(
        _section_header("③ Prueba de Hipótesis — Prueba Z",
                         "Requiere n ≥ 30 · Asume σ conocida"),
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        mu0   = st.number_input("H₀: μ  (valor hipotético)",
                                value=round(d["mean"], 4), format="%.4f")
        sigma = st.number_input("σ  (desviación estándar conocida)",
                                value=round(d["std"], 4),
                                min_value=0.0001, format="%.4f")
        alpha = st.selectbox("Nivel de significancia α", [0.01, 0.05, 0.10])
        alt   = st.selectbox(
            "Hipótesis alternativa H₁",
            ["bilateral", "izquierda", "derecha"],
            format_func=lambda x: {
                "bilateral": "Bilateral  (μ ≠ μ₀)",
                "izquierda": "Unilateral izquierda  (μ < μ₀)",
                "derecha":   "Unilateral derecha  (μ > μ₀)",
            }[x],
        )

    if d["n"] < 30:
        st.warning("Se necesitan al menos 30 observaciones para la prueba Z.")
    elif st.button("▶  Ejecutar Prueba Z"):
        res = z_test(data.to_numpy(), mu0, sigma, alt, alpha)
        st.session_state["z_result"] = res
        st.session_state["z_params"] = {
            "mu0": mu0, "sigma": sigma, "alpha": alpha, "alt": alt
        }

    # Resultados Z persistentes
    if "z_result" in st.session_state:
        zr = st.session_state["z_result"]
        zp = st.session_state["z_params"]

        rc = "#e63946" if zr["reject"] else "#3fb950"
        vd = "SE RECHAZA H₀" if zr["reject"] else "NO SE RECHAZA H₀"
        de = (
            "Existe evidencia estadística suficiente para rechazar la hipótesis nula."
            if zr["reject"] else
            "No existe evidencia suficiente en contra de la hipótesis nula."
        )

        z_val_str    = f"{zr['z']:.4f}"
        p_val_str    = f"{zr['p']:.4f}"
        crit_val_str = f"{zr['crit']:.4f}"

        with col_r:
            st.markdown(
                _card(
                    '<p style="margin:0 0 0.75rem;font-size:0.68rem;font-weight:600;'
                    'text-transform:uppercase;letter-spacing:0.1em;color:#484f58;">Resultados</p>'
                    '<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;margin-bottom:1rem;">'
                    + _label("Estadístico Z") + _value(z_val_str, mono=True)
                    + _label("p-valor")       + _value(p_val_str, mono=True)
                    + _label("Valor crítico") + _value(crit_val_str, mono=True)
                    + _label("Región de rechazo") + _value(zr["region"], mono=True)
                    + "</div>"
                    + f'<div style="padding:0.65rem 1rem;background:{rc}1a;'
                    + f'border:1px solid {rc}55;border-radius:6px;">'
                    + f'<p style="margin:0;font-family:\'Space Grotesk\',sans-serif;'
                    + f'font-size:0.9rem;font-weight:700;color:{rc};">{vd}</p>'
                    + f'<p style="margin:0.2rem 0 0;font-size:0.78rem;color:#8b949e;">{de}</p>'
                    + "</div>",
                    accent=rc,
                ),
                unsafe_allow_html=True,
            )

        z_fig = plot_z_density(zr, zp["alt"], zp["alpha"])
        st.pyplot(z_fig, use_container_width=True)
        plt.close(z_fig)

    # ── Insights Groq ─────────────────────────────────────────────────────────
    st.markdown(
        _section_header(
            "④ Insights Ejecutivos  ·  Groq / LLaMA 3.3 70B",
            "Análisis en lenguaje natural generado por IA",
        ),
        unsafe_allow_html=True,
    )

    if not GROQ_API_KEY:
        st.markdown(
            _card(
                '<p style="color:#8b949e;margin:0;font-size:0.875rem;">'
                "🔑  Agrega <code style='color:#e63946;'>GROQ_API_KEY=tu_clave</code> "
                "al archivo <code>.env</code> y reinicia la app para activar los insights.</p>",
                accent="#e63946",
            ),
            unsafe_allow_html=True,
        )
    else:
        zr_send = st.session_state.get("z_result")
        zp_send = st.session_state.get("z_params", {})

        if st.button("✦  Generar Insights con Groq"):
            with st.spinner(f"Consultando {GROQ_MODEL} via Groq…"):
                try:
                    text = generate_insights(
                        d            = d,
                        num_outliers = num_outliers,
                        z_result     = zr_send,
                        mu0          = zp_send.get("mu0"),
                        alt          = zp_send.get("alt"),
                    )
                    st.session_state["insights"] = text
                except ValueError as exc:
                    st.error(str(exc))

        if "insights" in st.session_state:
            st.markdown(
                _card(
                    f'<div style="color:#e6edf3;font-size:0.9rem;line-height:1.75;'
                    f'white-space:pre-wrap;">{st.session_state["insights"]}</div>',
                    accent="#388bfd",
                ),
                unsafe_allow_html=True,
            )


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()