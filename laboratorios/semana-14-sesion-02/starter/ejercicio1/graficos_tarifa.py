"""Ejercicio 1: los resultados de noviembre, para dos audiencias.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, y si el viaje tenia tarifa fija. Este script calcula el resumen por
semana y dibuja dos graficos con los mismos datos: uno para el equipo de
datos (grafico_tecnico.png) y otro para la gerencia (grafico_ejecutivo.png).

    python graficos_tarifa.py
"""

import matplotlib
from IPython.terminal.shortcuts.auto_suggest import resume_hinting

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAE_PRUEBA = 1.17

viajes = pd.read_csv("tarifas_noviembre.csv")
viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
viajes["diferencia"] = viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]

# [DONE] 1: el resumen por semana: "viajes" (cuantos), "mae" (promedio de
# error), "pagan_20_mas" (fraccion de viajes en que la tarifa cobrada
# supera en mas de 20% a la estimada) y "diferencia" (promedio de
# diferencia, en dolares). Redondea a 3 decimales
viajes["pagan_20_mas"] = (
    viajes['tarifa_cobrada']
    > viajes["tarifa_estimada"] * 1.20
)
viajes_con_promedios = viajes.groupby(by="semana").agg({"semana": "count","error": "mean", "diferencia": "mean", "pagan_20_mas": "mean"})
resumen = pd.DataFrame(viajes_con_promedios)
print(resumen)

# El grafico tecnico: el MAE por semana, separado por tipo de tarifa, con
# el MAE de prueba como referencia.

por_tipo: pd.DataFrame = (
    viajes.groupby(["semana", "es_tarifa_fija"])["error"]
    .mean()
    .unstack()
)

por_tipo.columns = ["MAE Taxímetro", "MAE Tarifa fija"]

figura, eje = plt.subplots(figsize=(7, 4))

# Barras agrupadas
por_tipo.plot(
    kind="bar",
    ax=eje,
    rot=0
)

# Línea de referencia
eje.axhline(
    y=MAE_PRUEBA,
    linestyle="--",
    color="red",
    linewidth=2,
    label=f"MAE prueba ({MAE_PRUEBA:.2f} USD)"
)

# Etiqueta de la línea
eje.text(
    x=0.05,
    y=MAE_PRUEBA + 0.1,
    s=f"MAE prueba = {MAE_PRUEBA:.2f}",
    color="red",
    fontdict={
        'size': 8
    }
)

# Valores sobre cada barra
for contenedor in eje.containers:
    if hasattr(contenedor, "datavalues"):
        eje.bar_label(
            contenedor,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

# Título y etiquetas
eje.set_title(
    "Error Absoluto Medio (MAE) por Semana y Tipo de Tarifa",
    fontsize=12,
    pad=15
)

eje.set_xlabel(
    "Semana"
)

eje.set_ylabel(
    "MAE (USD)"
)

# Leyenda
eje.legend(
    loc="upper left",
    frameon=False
)

# Ajustes finales
figura.tight_layout()

figura.savefig(
    "grafico_tecnico.png",
    dpi=150,
    bbox_inches="tight"
)

# El grafico ejecutivo: una sola serie, con el mensaje en el titulo.

figura, eje = plt.subplots(figsize=(7, 4))

# Porcentaje de pasajeros que pagaron más de 20% sobre lo estimado
porcentajes = resumen["pagan_20_mas"] * 100

# Colores: últimas dos semanas destacadas
colores = ["steelblue"] * len(porcentajes)
colores[-2:] = ["orange", "orange"]

# Barras
barras = eje.bar(
    porcentajes.index.astype(str),
    porcentajes.values,
    color=colores
)

# Valores encima de cada barra
eje.bar_label(
    barras,
    fmt="%.1f%%",
    padding=3
)

# Etiquetas de ejes
eje.set_xlabel("Semana")
eje.set_ylabel("Pasajeros afectados (%)")

# Título ejecutivo: conclusión, no métrica
eje.set_title(
    "Las últimas semanas muestran más pasajeros pagando significativamente sobre la tarifa estimada",
    pad=15
)

figura.tight_layout()

figura.savefig(
    "grafico_ejecutivo.png",
    dpi=150,
    bbox_inches="tight"
)

print("Graficos guardados: grafico_tecnico.png y grafico_ejecutivo.png")
