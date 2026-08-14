"""
Prepara y limpia la serie de emigración internacional peruana (INEI, 1990-2017).
Fuente: INEI/MIGRACIONES/OIM - "Perú: Estadísticas de la Emigración Internacional
de Peruanos e Inmigración de Extranjeros, 1990-2017"
"""
import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


def cargar_serie_anual() -> pd.DataFrame:
    df = pd.read_csv(RAW / "emigracion_anual_1990_2017.csv")
    df = df.sort_values("anio").reset_index(drop=True)
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["variacion_pct"] = df["emigrantes"].pct_change() * 100
    df["emigrantes_lag1"] = df["emigrantes"].shift(1)
    df["emigrantes_lag2"] = df["emigrantes"].shift(2)
    df["media_movil_3"] = df["emigrantes"].rolling(3).mean()
    df["tendencia"] = df["anio"] - df["anio"].min()
    df["acumulado"] = df["emigrantes"].cumsum()
    return df


def main():
    df = cargar_serie_anual()
    df_feat = feature_engineering(df)
    out_path = PROCESSED / "emigracion_features.csv"
    df_feat.to_csv(out_path, index=False)
    print(f"Guardado: {out_path}")
    print(df_feat.tail())


if __name__ == "__main__":
    main()
