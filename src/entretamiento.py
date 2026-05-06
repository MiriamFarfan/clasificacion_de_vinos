# -*- coding: utf-8 -*-
"""entretamiento.ipynb
"""

"""
entrenamiento.py — Entrenamiento y selección de modelos de clasificación de vinos
Dataset: WineQT (calidad 3-8 → clasificación multiclase o binaria)
Modelos: Random Forest y Gradient Boosting
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Rutas ────────────────────────────────────────────────────────────────────
# When running in Colab, __file__ is not defined. Use os.getcwd() instead.
# Adjusting paths to assume data, modelos, and figuras are direct subdirectories
# of the current working directory.
BASE_PATH = os.path.dirname(os.path.abspath(__file__))

DATA_PATH   = os.path.join(BASE_PATH, "..", "data", "WineQT.csv")
MODELOS_DIR = os.path.join(BASE_PATH, "..", "modelos")
FIGURAS_DIR = os.path.join(BASE_PATH, "..", "figuras")
os.makedirs(MODELOS_DIR, exist_ok=True)
os.makedirs(FIGURAS_DIR, exist_ok=True)

RANDOM_STATE = 42


# ══════════════════════════════════════════════════════════════════════════════
# 1. CARGA Y PREPARACIÓN
# ══════════════════════════════════════════════════════════════════════════════
def cargar_y_preparar(ruta: str = DATA_PATH):
    df = pd.read_csv(ruta)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["quality"])
    y = df["quality"]
    return X, y, df


# ══════════════════════════════════════════════════════════════════════════════
# 2. DIVISIÓN TRAIN / TEST
# ══════════════════════════════════════════════════════════════════════════════
def dividir_datos(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n── División de datos ──────────────────────────────────────")
    print(f"  Train: {X_train.shape[0]} muestras   Test: {X_test.shape[0]} muestras")
    print(f"  Clases (train): {dict(y_train.value_counts().sort_index())}")
    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
# 3. ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════
def construir_modelos():
    """Devuelve un dict con pipelines (scaler + clasificador)."""
    modelos = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=RANDOM_STATE
            ))
        ]),
    }
    return modelos


def calcular_metricas(nombre, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return {"modelo": nombre, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def entrenar_modelos(modelos, X_train, X_test, y_train, y_test):
    resultados = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for nombre, pipeline in modelos.items():
        print(f"\n  ▶ Entrenando: {nombre}")
        pipeline.fit(X_train, y_train)

        # CV en train
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                                    scoring="f1_weighted", n_jobs=-1)
        print(f"    CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Métricas en test
        y_pred = pipeline.predict(X_test)
        m = calcular_metricas(nombre, y_test, y_pred)
        m["cv_f1_mean"] = cv_scores.mean()
        m["cv_f1_std"]  = cv_scores.std()
        resultados.append(m)

        print(f"    Accuracy : {m['accuracy']:.4f}")
        print(f"    Precision: {m['precision']:.4f}")
        print(f"    Recall   : {m['recall']:.4f}")
        print(f"    F1       : {m['f1']:.4f}")
        print(f"\n    Reporte detallado:\n")
        print(classification_report(y_test, y_pred, zero_division=0))

    return resultados


# ══════════════════════════════════════════════════════════════════════════════
# 4. COMPARACIÓN Y GUARDADO DEL MEJOR MODELO
# ══════════════════════════════════════════════════════════════════════════════
def seleccionar_y_guardar(modelos, resultados, X_train, y_train):
    df_res = pd.DataFrame(resultados).set_index("modelo")

    print("\n── Comparación de modelos ─────────────────────────────────")
    print(df_res[["accuracy", "precision", "recall", "f1", "cv_f1_mean"]].to_string())

    mejor_nombre = df_res["f1"].idxmax()
    mejor_modelo = modelos[mejor_nombre]
    print(f"\n✓ Mejor modelo: {mejor_nombre}  (F1 = {df_res.loc[mejor_nombre,'f1']:.4f})")

    # Guardar pipeline completo
    ruta_modelo = os.path.join(MODELOS_DIR, "mejor_modelo.pkl")
    joblib.dump(mejor_modelo, ruta_modelo)

    # Guardar metadata
    meta = {
        "mejor_modelo": mejor_nombre,
        "metricas": df_res.reset_index().to_dict(orient="records"),
        "features": list(mejor_modelo.named_steps["clf"].feature_names_in_
                         if hasattr(mejor_modelo.named_steps["clf"], "feature_names_in_")
                         else [])
    }
    with open(os.path.join(MODELOS_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Modelo guardado en: {ruta_modelo}")
    return mejor_nombre, mejor_modelo, df_res


# ══════════════════════════════════════════════════════════════════════════════
# 5. VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════
def plot_comparacion_modelos(df_res):
    metricas = ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metricas))
    width = 0.35
    colores = ["#2980b9", "#e74c3c"]

    for i, (nombre, row) in enumerate(df_res[metricas].iterrows()):
        bars = ax.bar(x + i*width - width/2, row.values, width,
                      label=nombre, color=colores[i], alpha=0.85, edgecolor="white")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metricas])
    ax.set_ylabel("Puntuación")
    ax.set_title("Comparación de métricas — Random Forest vs Gradient Boosting",
                 fontweight="bold")
    ax.legend()
    plt.tight_layout()
    ruta = os.path.join(FIGURAS_DIR, "09_comparacion_modelos.png")
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura guardada → {ruta}")


def plot_feature_importance(mejor_nombre, mejor_modelo, feature_names):
    clf = mejor_modelo.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    colores = ["#c0392b" if v >= importances.median() else "#7f8c8d" for v in importances.values]
    importances.plot(kind="barh", ax=ax, color=colores, edgecolor="white")
    ax.set_title(f"Importancia de variables — {mejor_nombre}", fontweight="bold")
    ax.set_xlabel("Importancia (Gini / media)")
    plt.tight_layout()
    ruta = os.path.join(FIGURAS_DIR, "10_feature_importance.png")
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura guardada → {ruta}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "═"*60)
    print("  ENTRENAMIENTO — Clasificación de calidad de vinos tintos")
    print("═"*60)

    X, y, df = cargar_y_preparar()
    X_train, X_test, y_train, y_test = dividir_datos(X, y)

    modelos = construir_modelos()
    print("\n── Entrenando modelos ─────────────────────────────────────")
    resultados = entrenar_modelos(modelos, X_train, X_test, y_train, y_test)

    mejor_nombre, mejor_modelo, df_res = seleccionar_y_guardar(modelos, resultados, X_train, y_train)

    print("\n── Generando visualizaciones ──────────────────────────────")
    plot_comparacion_modelos(df_res)
    plot_feature_importance(mejor_nombre, mejor_modelo, X.columns.tolist())

    print("\n✓ Entrenamiento completado.")


if __name__ == "__main__":
    main()