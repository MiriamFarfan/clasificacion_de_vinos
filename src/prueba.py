"""
prueba.py — Evaluación del modelo guardado en datos de prueba
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

DATA_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "WineQT.csv")
MODELOS_DIR = os.path.join(os.path.dirname(__file__), "..", "modelos")
FIGURAS_DIR = os.path.join(os.path.dirname(__file__), "..", "figuras")
os.makedirs(FIGURAS_DIR, exist_ok=True)

RANDOM_STATE = 42


def cargar_datos_prueba():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"No se encontró el dataset en: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["quality"])
    y = df["quality"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    return X_test, y_test

def cargar_modelo():
    ruta = os.path.join(MODELOS_DIR, "mejor_modelo.pkl")

    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró el modelo en: {ruta}")

    modelo = joblib.load(ruta)
    print(f"  Modelo cargado desde: {ruta}")

    meta_ruta = os.path.join(MODELOS_DIR, "metadata.json")

    if os.path.exists(meta_ruta):
        with open(meta_ruta) as f:
            meta = json.load(f)
        print(f"  Mejor modelo: {meta['mejor_modelo']}")

    return modelo


def evaluar(modelo, X_test, y_test):
    y_pred = modelo.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n── Métricas finales (test set) ────────────────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1       : {f1:.4f}")
    print(f"\n── Reporte detallado ──────────────────────────────────────")
    print(classification_report(y_test, y_pred, zero_division=0))

    return y_pred


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=sorted(y_test.unique()),
                yticklabels=sorted(y_test.unique()),
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión — Calidad de vinos tintos", fontweight="bold")
    plt.tight_layout()
    ruta = os.path.join(FIGURAS_DIR, "11_confusion_matrix.png")
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figura guardada → {ruta}")


def main():
    print("\n" + "="*60)
    print("  PRUEBA — Evaluación del modelo en datos de prueba")
    print("="*60)

    X_test, y_test = cargar_datos_prueba()
    modelo = cargar_modelo()
    y_pred = evaluar(modelo, X_test, y_test)

    print("\n── Generando matriz de confusión ──────────────────────────")
    plot_confusion_matrix(y_test, y_pred)

    print("\n✓ Evaluación completada.")


if __name__ == "__main__":
    main()
