# -*- coding: utf-8 -*-
"""
# 🍷 Análisis Exploratorio de Datos — Calidad de Vinos Tintos
### *Red Wine Quality Dataset (WineQT)*

---

**Objetivo:** Entender la estructura del dataset, las distribuciones de cada variable fisicoquímica,
sus relaciones entre sí y con la calidad del vino, para fundamentar decisiones de modelado.

> El dataset contiene **1 143 vinos tintos** de la variedad *Vinho Verde* (Portugal) con
> 11 variables fisicoquímicas medidas en laboratorio y una puntuación de calidad (3–8)
> otorgada por catadores certificados.

---

## 0 · Configuración e importaciones
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
from scipy import stats
from scipy.stats import pearsonr

# ── Estilo global ──────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titleweight":  "bold",
    "axes.titlesize":    12,
})

WINE_RED   = "#8B1A1A"
WINE_GOLD  = "#C9A84C"
PALETTE    = "RdYlGn"
NEUTRAL    = "#6c757d"
HIGHLIGHT  = "#2C3E50"

print("✅ Librerías cargadas correctamente")

"""---
## 1 · Carga y primera mirada a los datos

Antes de cualquier análisis, necesitamos conocer la **forma**, los **tipos de dato**
y si existen **valores faltantes**. Esta sección responde:
- ¿Cuántos vinos y cuántas variables tenemos?
- ¿Qué mide cada columna?
- ¿Los datos están completos?

"""

# ── Módulo: carga_datos ────────────────────────────────────────────────────
def cargar_datos(ruta: str) -> pd.DataFrame:
    """
    Carga el CSV, elimina la columna Id (no informativa) y
    devuelve el DataFrame limpio.
    """
    df = pd.read_csv(ruta)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df


def resumen_inicial(df: pd.DataFrame) -> None:
    """Imprime dimensiones, tipos y conteo de nulos."""
    print(f"📐 Dimensiones : {df.shape[0]:,} filas × {df.shape[1]} columnas")
    print(f"📋 Variables   : {list(df.columns)}")
    print(f"\n{'─'*55}")
    print(df.dtypes.rename("Tipo"))
    print(f"\n{'─'*55}")
    nulos = df.isnull().sum()
    if nulos.sum() == 0:
        print("✅ Sin valores nulos")
    else:
        print(nulos[nulos > 0])


# ── Ejecutar ──────────────────────────────────────────────────────────────
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_PATH, "..", "data", "WineQT.csv")
df = cargar_datos(DATA_PATH)
resumen_inicial(df)

# Vista de las primeras filas
df.head(8).style \
    .background_gradient(cmap="YlOrRd", subset=["quality"]) \
    .format(precision=3) \
    .set_caption("Primeras 8 filas del dataset")

"""---
## 2 · Estadísticas descriptivas

Las estadísticas de tendencia central y dispersión nos dan el **rango de operación** de
cada variable. Variables como `residual sugar` o `chlorides` con alta asimetría
(skewness) anticipan la presencia de outliers.

"""

# ── Módulo: estadisticas_descriptivas ─────────────────────────────────────
def estadisticas_descriptivas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera tabla extendida: media, mediana, std, min/max,
    skewness y curtosis para todas las variables numéricas.
    """
    desc = df.describe().T
    desc["skewness"] = df.skew(numeric_only=True)
    desc["kurtosis"] = df.kurt(numeric_only=True)
    desc["% outliers IQR"] = df.apply(
        lambda col: (
            ((col < col.quantile(0.25) - 1.5*(col.quantile(0.75)-col.quantile(0.25))) |
             (col > col.quantile(0.75) + 1.5*(col.quantile(0.75)-col.quantile(0.25))))
            .mean() * 100
        ) if pd.api.types.is_numeric_dtype(col) else np.nan
    )
    return desc[["mean","50%","std","min","max","skewness","kurtosis","% outliers IQR"]] \
              .rename(columns={"50%": "median"})


tabla = estadisticas_descriptivas(df)
tabla.style \
    .background_gradient(cmap="RdYlGn_r", subset=["skewness","% outliers IQR"]) \
    .background_gradient(cmap="Blues",    subset=["std"]) \
    .format(precision=3) \
    .set_caption("Estadísticas descriptivas extendidas")

"""> **💡 Observaciones clave:**
> - `chlorides` y `residual sugar` tienen la mayor asimetría → presencia de valores extremos.
> - `density` es la variable más estable (std muy baja).
> - `quality` se concentra entre 5 y 6 → dataset **desbalanceado**.

---
## 3 · Variable objetivo: `quality`

Antes de explorar los predictores, debemos entender **qué estamos prediciendo**.
¿Cuántos vinos hay por categoría? ¿El dataset está balanceado?
"""

# ── Módulo: plot_distribucion_objetivo ────────────────────────────────────
def plot_distribucion_objetivo(df: pd.DataFrame) -> None:
    """
    Panel doble: distribución absoluta y porcentual de la calidad.
    Incluye anotaciones de conteo y líneas de media/moda.
    """
    vc     = df["quality"].value_counts().sort_index()
    pct    = vc / vc.sum() * 100
    colores = sns.color_palette(PALETTE, len(vc))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Distribución de la calidad del vino tinto", fontsize=14, fontweight="bold", y=1.01)

    # — Barras absolutas
    bars = axes[0].bar(vc.index, vc.values, color=colores, edgecolor="white", linewidth=1.2)
    axes[0].set_title("Conteo absoluto por categoría")
    axes[0].set_xlabel("Puntuación de calidad (3 = peor, 8 = mejor)")
    axes[0].set_ylabel("N° de vinos")
    for bar, n in zip(bars, vc.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
                     str(n), ha="center", fontsize=10, fontweight="bold")
    axes[0].axvline(df["quality"].mean(), color=HIGHLIGHT, ls="--", lw=1.5,
                    label=f"Media = {df['quality'].mean():.2f}")
    axes[0].legend(fontsize=9)

    # — Barras porcentuales con acumulado
    bars2 = axes[1].bar(pct.index, pct.values, color=colores, edgecolor="white", linewidth=1.2)
    axes[1].set_title("Distribución porcentual")
    axes[1].set_xlabel("Puntuación de calidad")
    axes[1].set_ylabel("% del dataset")
    for bar, p in zip(bars2, pct.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                     f"{p:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Anotación de desbalance
    pct_56 = pct[[5,6]].sum()
    axes[1].annotate(f"El {pct_56:.0f}% de los vinos\ntienen calidad 5 o 6",
                     xy=(5.5, pct[5]), xytext=(7, 40),
                     arrowprops=dict(arrowstyle="->", color=HIGHLIGHT),
                     fontsize=9, color=HIGHLIGHT, fontweight="bold")

    plt.tight_layout()
    plt.show()


plot_distribucion_objetivo(df)

"""> **💡 Conclusión:** El dataset está **fuertemente desbalanceado** — el 82% de los vinos
> tienen calidad 5 o 6. Las clases extremas (3 y 8) tienen muy pocas muestras,
> lo que representa un reto para el modelado.

---
## 4 · Distribuciones individuales de variables fisicoquímicas

Cada variable describe una **propiedad química medible** del vino.
Los histogramas con KDE nos muestran la forma de cada distribución:
si es simétrica, sesgada, bimodal, etc.
"""

# ── Módulo: plot_histogramas ───────────────────────────────────────────────
def plot_histogramas(df: pd.DataFrame) -> None:
    """
    Histogramas con KDE para las 11 variables fisicoquímicas.
    Muestra media (rojo) y mediana (naranja) en cada panel.
    Las variables con alta asimetría se destacan con fondo amarillo.
    """
    features = [c for c in df.columns if c != "quality"]
    ncols, nrows = 4, 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 10))
    fig.suptitle("Distribuciones de variables fisicoquímicas", fontsize=15, fontweight="bold")
    axes = axes.flatten()

    for i, col in enumerate(features):
        ax = axes[i]
        skew_val = df[col].skew()

        # Fondo amarillo si alta asimetría
        if abs(skew_val) > 1.5:
            ax.set_facecolor("#fffde7")

        sns.histplot(df[col], kde=True, ax=ax, color=WINE_RED, alpha=0.55,
                     edgecolor="white", linewidth=0.4, bins=30)

        media   = df[col].mean()
        mediana = df[col].median()
        ax.axvline(media,   color=HIGHLIGHT, ls="--", lw=1.5, label=f"μ={media:.2f}")
        ax.axvline(mediana, color=WINE_GOLD, ls=":",  lw=1.5, label=f"Md={mediana:.2f}")

        ax.set_title(col)
        ax.set_xlabel("")
        ax.legend(fontsize=7, loc="upper right")

        # Etiqueta de asimetría
        color_skew = "#c0392b" if abs(skew_val) > 1 else "#27ae60"
        ax.text(0.03, 0.92, f"skew={skew_val:.2f}", transform=ax.transAxes,
                fontsize=8, color=color_skew, fontweight="bold")

    # Ocultar panel sobrante
    axes[-1].set_visible(False)

    fig.text(0.5, -0.01,
             "  -- Línea azul = media   ·  Línea dorada = mediana   ·  Fondo amarillo = alta asimetría (|skew|>1.5)",
             ha="center", fontsize=9, color=NEUTRAL)
    plt.tight_layout()
    plt.show()


plot_histogramas(df)

"""> **💡 Observaciones:**
> - `residual sugar` y `chlorides` tienen cola derecha muy larga → posibles outliers extremos.
> - `alcohol` y `pH` son aproximadamente normales.
> - `citric acid` muestra una distribución casi uniforme con pico en cero (vinos sin ácido cítrico añadido).

---
## 5 · ¿Qué diferencia a los vinos buenos de los malos?

Los boxplots segmentados por calidad responden directamente esta pregunta:
¿cuáles variables cambian **sistemáticamente** con la puntuación?
"""

# ── Módulo: plot_boxplots_calidad ──────────────────────────────────────────
def plot_boxplots_calidad(df: pd.DataFrame) -> None:
    """
    Boxplots de cada feature agrupados por calidad.
    Superpone puntos (stripplot) para mostrar la densidad real de datos.
    """
    features  = [c for c in df.columns if c != "quality"]
    ncols, nrows = 3, 4

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 16))
    fig.suptitle("Variables fisicoquímicas por nivel de calidad\n(¿qué distingue a los vinos de alta calidad?)",
                 fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for i, col in enumerate(features):
        ax = axes[i]
        df_plot = df.copy()
        df_plot["quality"] = df_plot["quality"].astype(str)

        sns.boxplot(data=df_plot, x="quality", y=col, ax=ax,
                    hue="quality", palette=PALETTE, legend=False,
                    flierprops=dict(marker=".", markersize=4, alpha=0.3),
                    linewidth=0.9)

        sns.stripplot(data=df_plot.sample(min(300, len(df_plot)), random_state=42),
                      x="quality", y=col, ax=ax,
                      color="black", alpha=0.12, size=2.5, jitter=True)

        # Tendencia: correlación de Spearman
        r, p = stats.spearmanr(df[col], df["quality"])
        color_r = "#27ae60" if r > 0.1 else ("#c0392b" if r < -0.1 else NEUTRAL)
        ax.text(0.97, 0.95, f"ρ={r:.2f}", transform=ax.transAxes,
                fontsize=8.5, color=color_r, fontweight="bold", ha="right", va="top")

        ax.set_title(col)
        ax.set_xlabel("Calidad")
        ax.set_ylabel("")

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    fig.text(0.5, -0.01, "ρ = correlación de Spearman con calidad  (verde=positiva, rojo=negativa)",
             ha="center", fontsize=9, color=NEUTRAL)
    plt.tight_layout()
    plt.show()


plot_boxplots_calidad(df)

"""> **💡 Hallazgos:**
> - `alcohol` (ρ≈+0.48): los vinos de calidad 7–8 tienen **mayor graduación alcohólica**.
> - `volatile acidity` (ρ≈−0.39): la acidez volátil (ácido acético = vinagre) es un **defecto**.
> - `sulphates` (ρ≈+0.25): los sulfatos actúan como conservante y antimicrobiano, favorecen la calidad.
> - `citric acid` (ρ≈+0.23): aporta frescor y sabor, favorece la calidad.

---
## 6 · Análisis de outliers

Los outliers en datos de vino no son necesariamente errores — pueden ser
vinos legítimos con características extremas. Por eso los **identificamos**
pero no los eliminamos ciegamente.
"""

# ── Módulo: plot_outliers ──────────────────────────────────────────────────
def plot_outliers(df: pd.DataFrame) -> None:
    """
    Panel de dos visualizaciones complementarias de outliers:
    1. Heatmap de z-score > 3 por observación y variable.
    2. Barras con % de outliers por IQR por variable.
    """
    features = [c for c in df.columns if c != "quality"]
    z_matrix = np.abs(stats.zscore(df[features]))
    z_df     = pd.DataFrame(z_matrix, columns=features)

    # — Calcular % outliers IQR
    outlier_pct = {}
    for col in features:
        Q1, Q3 = df[col].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        out = ((df[col] < Q1-1.5*IQR) | (df[col] > Q3+1.5*IQR)).mean()*100
        outlier_pct[col] = out
    pct_series = pd.Series(outlier_pct).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Análisis de outliers", fontsize=14, fontweight="bold")

    # — Heatmap z-score
    sns.heatmap((z_df > 3).astype(int), ax=axes[0], cmap="Reds",
                cbar_kws={"label": "Outlier (|z|>3)"},
                yticklabels=False, xticklabels=True, linewidths=0)
    axes[0].set_title("Mapa de outliers por z-score (|z| > 3)")
    axes[0].set_xlabel("Variable")
    axes[0].tick_params(axis='x', rotation=45)

    # — Barras % IQR
    colores_bar = [WINE_RED if v > 5 else (WINE_GOLD if v > 2 else "#95a5a6")
                   for v in pct_series.values]
    axes[1].barh(pct_series.index, pct_series.values, color=colores_bar, edgecolor="white")
    axes[1].axvline(5, color=WINE_RED, ls="--", lw=1.2, label="Umbral 5%")
    axes[1].set_title("% de outliers por variable (criterio IQR)")
    axes[1].set_xlabel("% de observaciones fuera del rango [Q1−1.5·IQR, Q3+1.5·IQR]")
    for i, (idx, val) in enumerate(pct_series.items()):
        axes[1].text(val + 0.1, i, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.show()

    # — Tabla resumen
    total_out = (z_df > 3).sum().sort_values(ascending=False)
    print("\nTop variables con outliers (z > 3):")
    print(total_out[total_out > 0].to_string())


plot_outliers(df)

"""> **💡 Decisión:** Se eliminan **duplicados exactos** (125 filas) pero se **conservan los outliers**,
> ya que representan vinos reales con características legítimamente extremas.
> El modelo debe aprender a manejarlos con técnicas robustas (árboles, escalado).

---
## 7 · Matriz de correlaciones

La correlación entre variables nos revela **relaciones fisicoquímicas reales** y
posibles problemas de **multicolinealidad** para el modelado.
"""

# ── Módulo: plot_correlacion ───────────────────────────────────────────────
def plot_correlacion(df: pd.DataFrame) -> None:
    """
    Panel de 2 gráficas:
    1. Heatmap triangular inferior con anotaciones.
    2. Bar chart horizontal de correlación de cada variable con 'quality'.
    """
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # triángulo superior

    fig, axes = plt.subplots(1, 2, figsize=(15, 6),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    fig.suptitle("Análisis de correlaciones (Pearson)", fontsize=14, fontweight="bold")

    # — Heatmap
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, linewidths=0.6, linecolor="white",
                ax=axes[0], cbar_kws={"shrink": 0.85}, annot_kws={"size": 8})
    axes[0].set_title("Correlación entre todas las variables")
    axes[0].tick_params(axis="x", rotation=45)

    # — Barras vs quality
    cq = corr["quality"].drop("quality").sort_values()
    colores = ["#c0392b" if v < -0.1 else ("#27ae60" if v > 0.1 else "#95a5a6")
               for v in cq.values]
    bars = axes[1].barh(cq.index, cq.values, color=colores, edgecolor="white", height=0.6)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].axvline( 0.1, color="#27ae60", lw=0.8, ls=":", alpha=0.6)
    axes[1].axvline(-0.1, color="#c0392b", lw=0.8, ls=":", alpha=0.6)
    axes[1].set_title("Correlación con Calidad")
    axes[1].set_xlabel("r de Pearson")
    for bar, val in zip(bars, cq.values):
        axes[1].text(val + (0.008 if val >= 0 else -0.008), bar.get_y() + bar.get_height()/2,
                     f"{val:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5)

    plt.tight_layout()
    plt.show()


plot_correlacion(df)

"""> **💡 Relaciones fisicoquímicas destacadas:**
> - `fixed acidity` ↔ `citric acid` (r=+0.67): el ácido tartárico y el cítrico provienen de la misma fuente.
> - `fixed acidity` ↔ `pH` (r=−0.68): a mayor acidez fija, menor pH (más ácido) — relación química directa.
> - `fixed acidity` ↔ `density` (r=+0.67): los ácidos disueltos aumentan la densidad del vino.
> - `free SO₂` ↔ `total SO₂` (r=+0.67): multicolinealidad — considerar eliminar una en el modelo.

---
## 8 · Pairplot de las variables más relevantes

Visualizamos las relaciones bidimensionales entre los **4 mejores predictores**
de calidad, coloreadas por categoría de vino.
"""

# ── Módulo: plot_pairplot_relevantes ──────────────────────────────────────
def plot_pairplot_relevantes(df: pd.DataFrame, n_top: int = 4) -> None:
    """
    Pairplot de los n_top predictores con mayor correlación absoluta con quality.
    Diagonales: KDE por clase. Triángulo inferior: scatter con alpha.
    """
    corr_abs = df.corr(numeric_only=True)["quality"].drop("quality").abs()
    top_cols  = corr_abs.nlargest(n_top).index.tolist()

    df_plot = df[top_cols + ["quality"]].copy()
    df_plot["quality"] = df_plot["quality"].astype(str)

    g = sns.pairplot(
        df_plot, hue="quality", palette=PALETTE,
        corner=True, diag_kind="kde",
        plot_kws={"alpha": 0.35, "s": 18, "linewidth": 0},
        diag_kws={"linewidth": 1.2}
    )
    g.figure.suptitle(
        f"Pairplot — Top {n_top} variables correlacionadas con calidad\n{top_cols}",
        y=1.02, fontsize=12, fontweight="bold"
    )
    g.figure.set_size_inches(10, 9)
    plt.show()


plot_pairplot_relevantes(df)

"""---
## 9 · Análisis profundo: Alcohol y Acidez Volátil

Estos dos son los predictores más fuertes. Merece la pena analizarlos en detalle.

"""

# ── Módulo: plot_alcohol_acidez ────────────────────────────────────────────
def plot_alcohol_acidez(df: pd.DataFrame) -> None:
    """
    Panel de 4 gráficas sobre los 2 predictores principales:
    violin + scatter con regresión para alcohol y volatile acidity.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Análisis profundo: Alcohol y Acidez Volátil", fontsize=14, fontweight="bold")

    df_str = df.copy()
    df_str["quality"] = df_str["quality"].astype(str)

    # — Violin: Alcohol por calidad
    sns.violinplot(data=df_str, x="quality", y="alcohol", ax=axes[0, 0],
                   hue="quality", palette=PALETTE, legend=False,
                   inner="box", linewidth=0.9)
    axes[0, 0].set_title("Alcohol por nivel de calidad")
    axes[0, 0].set_xlabel("Calidad")
    axes[0, 0].set_ylabel("Alcohol (% vol.)")

    # — Violin: Volatile Acidity por calidad
    sns.violinplot(data=df_str, x="quality", y="volatile acidity", ax=axes[0, 1],
                   hue="quality", palette=PALETTE, legend=False,
                   inner="box", linewidth=0.9)
    axes[0, 1].set_title("Acidez volátil por nivel de calidad")
    axes[0, 1].set_xlabel("Calidad")
    axes[0, 1].set_ylabel("Acidez volátil (g/L)")

    # — Scatter: Alcohol vs quality con jitter + regresión
    jitter = np.random.uniform(-0.25, 0.25, len(df))
    sc = axes[1, 0].scatter(df["alcohol"], df["quality"] + jitter,
                             c=df["quality"], cmap=PALETTE, alpha=0.4, s=14)
    # Línea de tendencia
    m, b = np.polyfit(df["alcohol"], df["quality"], 1)
    x_line = np.linspace(df["alcohol"].min(), df["alcohol"].max(), 100)
    axes[1, 0].plot(x_line, m*x_line + b, color=WINE_RED, lw=2, label=f"y = {m:.2f}x + {b:.2f}")
    axes[1, 0].set_title("Alcohol vs Calidad")
    axes[1, 0].set_xlabel("Alcohol (% vol.)")
    axes[1, 0].set_ylabel("Calidad")
    axes[1, 0].legend(fontsize=9)

    # — Scatter: Volatile Acidity vs quality
    axes[1, 1].scatter(df["volatile acidity"], df["quality"] + jitter,
                        c=df["quality"], cmap=PALETTE, alpha=0.4, s=14)
    m2, b2 = np.polyfit(df["volatile acidity"], df["quality"], 1)
    x_line2 = np.linspace(df["volatile acidity"].min(), df["volatile acidity"].max(), 100)
    axes[1, 1].plot(x_line2, m2*x_line2 + b2, color=WINE_RED, lw=2,
                    label=f"y = {m2:.2f}x + {b2:.2f}")
    axes[1, 1].set_title("Acidez Volátil vs Calidad")
    axes[1, 1].set_xlabel("Acidez volátil (g/L)")
    axes[1, 1].set_ylabel("Calidad")
    axes[1, 1].legend(fontsize=9)

    plt.tight_layout()
    plt.show()


plot_alcohol_acidez(df)

"""---
## 10 · Limpieza de datos

Con todo el contexto del EDA, tomamos decisiones **informadas** sobre limpieza.

"""

# ── Módulo: limpiar_datos ──────────────────────────────────────────────────
def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica limpieza conservadora:
    - Elimina duplicados exactos (detectados en sección 2).
    - Conserva outliers (son vinos reales con valores extremos legítimos).
    - No imputa nulos (no hay ninguno).
    Retorna DataFrame limpio con índice reseteado.
    """
    antes = len(df)
    df_limpio = df.drop_duplicates().reset_index(drop=True)
    eliminados = antes - len(df_limpio)

    print(f"{'─'*45}")
    print(f"  Filas originales    : {antes:,}")
    print(f"  Duplicados eliminados: {eliminados:,}")
    print(f"  Filas finales       : {len(df_limpio):,}")
    print(f"  Valores nulos       : {df_limpio.isnull().sum().sum()}")
    print(f"{'─'*45}")
    print(f"\n✅ Dataset listo para modelado: {df_limpio.shape}")
    return df_limpio


df_clean = limpiar_datos(df)

"""---
## 11 · Conclusiones del EDA y recomendaciones para el modelado

| # | Hallazgo | Implicación para el modelo |
|---|----------|--------------------------|
| 1 | **Alcohol** es el predictor más fuerte (r=+0.48) | Feature imprescindible |
| 2 | **Volatile acidity** es el mayor factor negativo (r=−0.39) | Feature imprescindible |
| 3 | Dataset fuertemente **desbalanceado** (82% en clases 5-6) | Usar `class_weight="balanced"` o SMOTE |
| 4 | `free SO₂` y `total SO₂` son **multicolineales** (r=+0.67) | Considerar eliminar una |
| 5 | `residual sugar` y `chlorides` tienen **outliers extremos** | Usar modelos robustos (árboles) o escalar |
| 6 | `pH` y `fixed acidity` son **redundantes** (r=−0.68) | Posible reducción de dimensionalidad |
| 7 | Las clases 3 y 8 tienen **muy pocas muestras** (6 y 16) | Considerar clasificación binaria (bajo/alto) |

### Próximos pasos
```
src/entrenamiento.py  →  RandomForest + GradientBoosting con class_weight balanceado
src/prueba.py         →  Evaluación con F1-weighted + matriz de confusión
```

"""