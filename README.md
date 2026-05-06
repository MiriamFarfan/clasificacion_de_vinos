# Clasificación de Calidad de Vinos Tintos

Proyecto modularizado de EDA y clasificación sobre el dataset WineQT.

## Estructura

```
tu-repositorio/
├── data/
│   └── WineQT.csv
├── modelos/
│   └── mejor_modelo.pkl
├── figuras/
├── src/
│   ├── eda.py
│   ├── entrenamiento.py
│   └── prueba.py
└── README.md
```

## Ejecución (en orden)

```bash
python src/eda.py
python src/entrenamiento.py
python src/prueba.py
```

## Dependencias

```
pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, scipy
```
