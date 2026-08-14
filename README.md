# Predicción de la Emigración Internacional Peruana

Proyecto de Data Science que analiza y predice la emigración internacional
de peruanos usando series históricas oficiales del **INEI** (Instituto
Nacional de Estadística e Informática), en cooperación con la
Superintendencia Nacional de Migraciones y la OIM.

## Fuente de datos

- **Perú: Estadísticas de la Emigración Internacional de Peruanos e
  Inmigración de Extranjeros, 1990-2017** — INEI / MIGRACIONES / OIM.
  https://www.inei.gob.pe
- Serie anual de emigrantes (1990-2017), desagregada por sexo desde el 2000.
- Distribución por país de primer destino y país de residencia declarada (2018).

> ⚠️ **Nota importante**: el documento fuente cubre hasta 2017. El INEI
> publicó en enero de 2026 una actualización ("al 2025") que **no** está
> descargable automáticamente en este entorno (dominio bloqueado por red).
> Si quieres extender la serie hasta 2025, descarga el PDF manualmente desde
> el catálogo del INEI y colócalo en `data/raw/`, o dime y lo hacemos en la
> siguiente sesión.

## Estructura

```
migracion-peru-ds/
├── data/
│   ├── raw/              # CSVs originales extraídos del informe INEI
│   └── processed/        # Features + forecast generado
├── notebooks/
│   └── 01_eda_migracion_peru.py   # EDA y gráficos
├── src/
│   ├── prepare_data.py   # Limpieza y feature engineering
│   └── train_model.py    # Regresión Lineal, Random Forest, Prophet
├── models/                # Modelos entrenados (.pkl)
├── reports/figures/       # Gráficos PNG generados
└── requirements.txt
```

## Cómo correr

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/train_model.py
python notebooks/01_eda_migracion_peru.py
```

## Modelos comparados

| Modelo             | MAE      | MAPE  |
|---------------------|---------:|------:|
| Regresión Lineal    | ~72,691  | 50.5% |
| Random Forest       | ~42,900  | 29.5% |
| Prophet (forecast)  | ver `reports/figures/04_forecast.png` |

La serie es corta (28 puntos anuales) y no lineal — sube fuerte 2004-2009,
cae después. Con tan pocos datos el error es alto; el forecast debe leerse
como tendencia, no como cifra exacta. Próximo paso natural: incorporar
variables macro (tipo de cambio, desempleo, PBI) como predictores.

## Próximos pasos sugeridos

- Extender con datos 2018-2025 (informe INEI 2026).
- Modelo de series de tiempo con variables exógenas (SARIMAX).
- Proyecto complementario de **Data Engineering**: pipeline ETL que
  descargue y actualice estos datos automáticamente.
- Proyecto de **Agente de IA**: chatbot que responda preguntas sobre
  migración peruana usando este dataset como base de conocimiento (RAG).
