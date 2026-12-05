"""Calibra PSI con ventanas normales y contrasta deriva de datos y conceptual."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from modelado.entrenar_modelos import MUESTRA_CURSO
from modelado.pipeline_proyecto import cargar_y_dividir
from monitoreo.deriva import proporciones, psi


def main():
    proyecto = Path(__file__).resolve().parents[1]
    paquete = joblib.load(proyecto / 'servicio/modelo.joblib')
    pares, _, _ = cargar_y_dividir(MUESTRA_CURSO)
    x, y = pares['PRUEBA']
    x = x[paquete['columnas']]
    nombres = [n for n in ['R_1_MEAN_7D', 'R_9_MEAN_7D'] if n in x.columns]
    if len(nombres) != 2:
        raise ValueError('El modelo debe incluir las dos features SMART de la simulación')
    ventana = 300  # Hipótesis: 300 SSD elegibles por lote diario.
    referencia = {'ventana': ventana, 'features': {}, 'run_id': paquete['run_id']}
    for n in nombres:
        cortes = np.unique(np.quantile(x[n], np.linspace(0.1, 0.9, 9))).tolist()
        referencia['features'][n] = {'cortes': cortes, 'proporciones': proporciones(x[n], cortes).tolist()}
    rng = np.random.default_rng(42)
    normales = []
    for _ in range(100):
        muestra = x.iloc[rng.choice(len(x), ventana, replace=False)]
        normales.append(max(psi(r['proporciones'], proporciones(muestra[n], r['cortes']))
                            for n, r in referencia['features'].items()))
    referencia['umbral'] = float(max(0.01, np.quantile(normales, 0.99)*1.5))
    alterado = x.copy()
    for n in nombres:
        alterado[n] += max(float(x[n].std()), 1.0)*3
    prob = paquete['modelo'].predict_proba(x)[:, 1]
    # Firmware hipotético: las mismas señales pasan a asociarse con fallas distintas.
    conceptual = np.asarray(y).copy()
    positivos = rng.choice(len(y), int(y.sum()), replace=False)
    conceptual[:] = 0
    conceptual[positivos] = 1
    filas = []
    for escenario, datos, etiquetas, probabilidades in [
        ('normal', x, y, prob),
        ('datos_carga_trabajo', alterado, y, paquete['modelo'].predict_proba(alterado)[:, 1]),
        ('conceptual_firmware', x, conceptual, prob),
    ]:
        fila = {'escenario': escenario, 'pr_auc': average_precision_score(etiquetas, probabilidades)}
        fila.update({n: psi(r['proporciones'], proporciones(datos[n], r['cortes']))
                     for n, r in referencia['features'].items()})
        filas.append(fila)
    salida = proyecto / 'data/processed'
    salida.mkdir(exist_ok=True, parents=True)
    (proyecto/'servicio/referencia_deriva.json').write_text(json.dumps(referencia, indent=2))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida/'simulacion_deriva.csv', index=False)
    print(tabla.to_string(index=False))
    print('PSI máximo normal p99:', np.quantile(normales, .99), 'umbral:', referencia['umbral'])


if __name__ == '__main__':
    main()
