"""
EDA - Migración internacional de peruanos (1990-2017)
Fuente: INEI / MIGRACIONES / OIM
Genera gráficos guardados en reports/figures/
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

df = pd.read_csv(BASE / "data" / "processed" / "emigracion_features.csv")
destinos = pd.read_csv(BASE / "data" / "raw" / "destinos_principales_1990_2017.csv")

# 1. Serie histórica
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df["anio"], df["emigrantes"], marker="o", color="#c0392b")
ax.set_title("Perú: Emigración Internacional, 1990-2017")
ax.set_xlabel("Año")
ax.set_ylabel("N° de emigrantes")
plt.tight_layout()
plt.savefig(FIG / "01_serie_historica.png", dpi=120)
plt.close()

# 2. Por sexo (2000-2017)
d2 = df.dropna(subset=["mujeres", "hombres"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(d2["anio"], d2["mujeres"], label="Mujeres", marker="o")
ax.plot(d2["anio"], d2["hombres"], label="Hombres", marker="o")
ax.set_title("Emigración por sexo, 2000-2017")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "02_por_sexo.png", dpi=120)
plt.close()

# 3. Top destinos
top = destinos.sort_values("pct_primer_destino", ascending=True).tail(10)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top["pais_destino"], top["pct_primer_destino"], color="#2980b9")
ax.set_title("Top 10 - Primer país de destino declarado (1990-2017)")
ax.set_xlabel("% del total de emigrantes")
plt.tight_layout()
plt.savefig(FIG / "03_top_destinos.png", dpi=120)
plt.close()

# 4. Forecast
fc = pd.read_csv(BASE / "data" / "processed" / "forecast_prophet_2018_2025.csv")
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df["anio"], df["emigrantes"], label="Histórico", color="#c0392b")
ax.plot(fc["anio"], fc["yhat"], label="Forecast (Prophet)", color="#27ae60", linestyle="--")
ax.fill_between(fc["anio"], fc["yhat_lower"], fc["yhat_upper"], alpha=0.2, color="#27ae60")
ax.set_title("Forecast de emigración internacional, 2018-2025")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "04_forecast.png", dpi=120)
plt.close()

print("Gráficos guardados en reports/figures/")
for f in sorted(FIG.glob("*.png")):
    print(" -", f.name)
