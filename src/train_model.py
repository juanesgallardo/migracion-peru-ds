"""
Modelo predictivo de la emigración internacional de peruanos.
Compara: Regresión Lineal, Random Forest, y Prophet (forecast a 2030).
"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import joblib

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)


def cargar_datos():
    return pd.read_csv(PROCESSED / "emigracion_features.csv")


def entrenar_regresion_lineal(df: pd.DataFrame):
    X = df[["tendencia"]].values
    y = df["emigrantes"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    modelo = LinearRegression().fit(X_train, y_train)
    pred = modelo.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    mape = mean_absolute_percentage_error(y_test, pred) * 100
    print(f"[Regresión Lineal] MAE: {mae:,.0f} | MAPE: {mape:.1f}%")
    return modelo, mae, mape


def entrenar_random_forest(df: pd.DataFrame):
    feats = ["tendencia", "emigrantes_lag1", "emigrantes_lag2"]
    d = df.dropna(subset=feats).copy()
    X = d[feats].values
    y = d["emigrantes"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    modelo = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=4)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    mape = mean_absolute_percentage_error(y_test, pred) * 100
    print(f"[Random Forest]     MAE: {mae:,.0f} | MAPE: {mape:.1f}%")
    return modelo, mae, mape


def forecast_prophet(df: pd.DataFrame, anios_futuro: int = 8):
    from prophet import Prophet

    d = df[["anio", "emigrantes"]].copy()
    d["ds"] = pd.to_datetime(d["anio"], format="%Y")
    d["y"] = d["emigrantes"]

    modelo = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.5,
    )
    modelo.fit(d[["ds", "y"]])

    futuro = modelo.make_future_dataframe(periods=anios_futuro, freq="YS")
    forecast = modelo.predict(futuro)

    resultado = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    resultado["anio"] = resultado["ds"].dt.year
    resultado = resultado.drop(columns="ds")
    resultado.to_csv(PROCESSED / "forecast_prophet_2018_2025.csv", index=False)
    print(f"\n[Prophet] Forecast guardado -> data/processed/forecast_prophet_2018_2025.csv")
    print(resultado.tail(anios_futuro).to_string(index=False))
    return modelo, resultado


def main():
    df = cargar_datos()

    print("=" * 60)
    print("ENTRENAMIENTO DE MODELOS - Emigración Internacional Perú")
    print("=" * 60)

    lr_model, lr_mae, lr_mape = entrenar_regresion_lineal(df)
    rf_model, rf_mae, rf_mape = entrenar_random_forest(df)

    joblib.dump(lr_model, MODELS / "regresion_lineal.pkl")
    joblib.dump(rf_model, MODELS / "random_forest.pkl")

    print("\n" + "=" * 60)
    print("FORECAST 2018-2025 (Prophet)")
    print("=" * 60)
    forecast_prophet(df)

    print("\nModelos guardados en /models")


if __name__ == "__main__":
    main()
