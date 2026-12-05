# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Para una semana donde no exista deriva de datos, esperaria un PSI con una diferencia mínima entre el PSI calculado con los datos de entrenamiento por feature y el calculado en base a los datos de entrenamiento. Si bien siempre habrá una diferencia mínima entre las distribuciones de las features de entrenamiento y los datos reales a los que se expone el modelo, la diferencia entre estos PSIs debería de ser mínima y no alzar ninguna alarma.

```terminaloutput
Semanas normales: 200
      psi_distancia  psi_zona     mae
mean         0.0497    0.0354  1.1639
95%          0.0923    0.0795  1.2672
max          0.1214    0.1091  1.3164
```

El maximo registrado fue de 0.1214 para el psi de la distnacia y 0.1091 para el PSI de las zonas, esto demuestra que existe una variacion en la distribucion de las zonas registradas en los viajes y en la distancia de los viajes comparados con los viajes usados en entrenamiento. Como son mayore a 0.10 pero menores que 0.20 no deberian de alzar una alarma de reentrenamiento.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

Espero que para la semana del feriado y la semana de aumento, el PSI comparado con los datos de entrenamiento o prueba aumente debido a que inyectamos una modificacion externa que incrementa el data drift de los datos recopilados y comparados con la fuente de entrenamiento.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

Aunque se registre el incremento del PSI, el modelo muestra un MAE de 0.94, menor al MAE registrado en los incrementos anteriores, el modelo no esta teniendo una perdida de capacidad predictiva que increment el MAE, en su lugar, la metrica de evaluacion del modelo esta disminuyendo a medida que incrementa el PSI de los datos por la modificacion inducida

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Utilizaria el umbral de 0.10 debido a que cubre todas las alarmas en base a los resultados que calcula, y ademas no registra un numero elevado de falsas alarmas como lo haria 0.05. En este caso, aunemtnar del 0.10 genera que se pierdan alarmas a medida que aumenta, por lo que para evitar una sobrecarga de alertas falsas y cubrir los casos correctos se mantiene 0.10

**Lo que mostró la simulación:**

```terminaloutput
Semanas normales: 200
      psi_distancia  psi_zona     mae
mean         0.0497    0.0354  1.1639
95%          0.0923    0.0795  1.2672
max          0.1214    0.1091  1.3164
```

|  | deriva | psi\_distancia | psi\_zona | mae |
| :--- | :--- | :--- | :--- | :--- |
| 0 | datos \(aeropuerto x1\) | 0.051 | 0.0326 | 1.1919 |
| 1 | datos \(aeropuerto x2\) | 0.0591 | 0.0553 | 1.1548 |
| 2 | datos \(aeropuerto x4\) | 0.2211 | 0.1965 | 1.0441 |
| 3 | datos \(aeropuerto x8\) | 0.5422 | 0.4193 | 0.944 |
| 4 | conceptual \(+0%\) | 0.0456 | 0.0426 | 1.1919 |
| 5 | conceptual \(+5%\) | 0.0456 | 0.0426 | 1.5333 |
| 6 | conceptual \(+10%\) | 0.0456 | 0.0426 | 2.2545 |
| 7 | conceptual \(+20%\) | 0.0456 | 0.0426 | 4.0505 |

|  | umbral | falsas\_alarmas | deteccion\_feriado\_x4 |
| :--- | :--- | :--- | :--- |
| 0 | 0.05 | 0.495 | 1.0 |
| 1 | 0.1 | 0.04 | 1.0 |
| 2 | 0.15 | 0.0 | 0.975 |
| 3 | 0.2 | 0.0 | 0.715 |
| 4 | 0.25 | 0.0 | 0.32 |

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

```terminaloutput
Despues de la semana normal: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0534, 'zona_origen': 0.0546}, 'alerta': False}
Despues de la semana feriado: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.258, 'zona_origen': 0.2211}, 'alerta': True}
Despues de la semana aumento: {'viajes_en_ventana': 300, 'psi': {'distancia_km': 0.0578, 'zona_origen': 0.0477}, 'alerta': False}
```

Ninguna alerta es sorprendente dado que el umbral registrado en MonitorDeDeriva es 0.15 y la mayoria de als alerta false son casos en donde el PSI no supera el PSI de 1, en cambio para la semana del feriado donde artificalmente seleccionaos con mayor pobabilidad los viajes del aueropuerto, hay una deriva porque el modelo aprende en general de la distribucion de viajes en la ciudad, y el aeropuerto, pero sus datos se comparan contra el aueropuerto en general, lo que modifica la distribucion de la distancia dado que los viajes al aeropuerto son mas largos, y la zona origen porque sesgamos la distribucion de la variable hacia mas instancias de los aeropuerots.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta de MAE de la sesión pasada sí habría detectado el deterioro cuando el error superara su umbral. En la semana del aumento, los PSI fueron 0.0578 para distancia y 0.0477 para zona, ambos menores que 0.15: las entradas mantienen una distribución parecida, pero cambia la tarifa real para esos viajes. El PSI no observa ese cambio en la relación entre las entradas y el objetivo. La alerta de MAE tarda más porque necesita recibir las tarifas reales y compararlas con las predicciones; el PSI puede calcularse apenas llegan las entradas.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Usaría las dos alertas como señales para investigar, sin asumir que por sí solas prueban la causa:

- Sin alerta de PSI ni de MAE: no hay evidencia de cambio o deterioro en lo monitoreado; continuar el seguimiento.
- Con alerta de PSI y sin alerta de MAE: hay indicios de deriva de datos sin deterioro observado. Revisar la calidad y procedencia de las entradas y el desempeño por segmentos; no reentrenar automáticamente. La semana de feriado ilustra esta señal: PSI de 0.258 y 0.2211.
- Sin alerta de PSI y con alerta de MAE: sospechar deriva conceptual o un problema con las etiquetas. Verificar las tarifas reales y, si se confirma el cambio, actualizar o reentrenar el modelo y validarlo antes de desplegarlo. Es lo que se esperaría en la semana del aumento, aunque esta ejecución solo informa PSI.
- Con ambas alertas: hay cambio en las entradas y deterioro del desempeño; investigar si el cambio de población explica el error o si también cambió la relación con la tarifa. Corregir problemas de datos y evaluar un modelo actualizado antes de promoverlo.


## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

En mi proyecto de predicción de fallas de SSD a 30 días, una deriva de datos probable sería un cambio en la composición de la flota o en la carga de trabajo que modifique las distribuciones de las ventanas SMART. No necesariamente empeoraría el modelo: habría que medir PR-AUC y el desempeño por segmentos con etiquetas maduras. Una deriva conceptual posible sería un cambio de firmware o de los mecanismos de falla que haga que un mismo patrón SMART implique una probabilidad de falla distinta. Estas son hipótesis del proyecto, no resultados de la simulación de taxis.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Revisaría primero la calidad de los datos, los cambios de flota y el desempeño por segmentos. Mantendría el modelo mientras su desempeño siga siendo aceptable, con seguimiento más frecuente y sin reentrenar solo por el PSI. En este proyecto, además, comprobaría que las etiquetas hayan completado los 30 días de seguimiento: una métrica todavía sin etiquetas maduras no permite descartar deterioro.

