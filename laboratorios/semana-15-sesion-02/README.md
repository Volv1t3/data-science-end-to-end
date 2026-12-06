# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [X] Corrí `cargar.py` sin resolver y leí el período provisional.
    
```
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/cargar.py 
hotel.duckdb: 119208 reservas
reservas
       119208

Process finished with exit code 0
```

- [X] TODO 1: el período sale de `arrival_date`.
- [X] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.

```
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/cargar.py 
hotel.duckdb: 119208 reservas
      periodo  cantidad_reservas  tasa_cancelacion primera_fecha_llegada ultima_fecha_llegada
entrenamiento              78589             0.362            2015-07-01           2016-12-31
   validacion              18442             0.365            2017-01-01           2017-04-30
   produccion              22177             0.406            2017-05-01           2017-08-31

Process finished with exit code 0

```
- [X] `comprobar.py` dice `Etapa 1: OK`.

```
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: revisa (mejor_umbral no devuelve el umbral mas barato y su costo (TODO 3); el modelo todavia recibe una columna que se conoce despues de la llegada (TODO 5); no hay corridas de entrenar.py en el experimento cancelaciones-hotel)
Etapa 3: revisa (no hay version con el alias produccion en cancelaciones-hotel (TODO 7), o MLflow no responde)
Etapa 4: revisa (primero, la Etapa 2 (TODO 5))
Etapa 5: revisa (psi no es el de la Semana 14 (TODO 11); con_decision no sigue el criterio del docstring; reubicados_por_grupo no sigue el docstring)

Process finished with exit code 0

```


**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, el conjunto de validación no tenía una fecha de inicio explícitamente definida, puesto que la asignación de las reservas dependía de que su identificador fuera divisible para cinco (`id_reserva % 5 = 0`) y no de su fecha de llegada. Por lo tanto, tanto el conjunto de entrenamiento como el de validación podían contener reservas de distintos períodos temporales anteriores a mayo de 2017.

Si el modelo se utiliza por primera vez en enero de 2017, durante su entrenamiento podría tener acceso a reservas correspondientes a los meses de enero a abril de 2017, incluyendo resultados de cancelaciones que todavía no se conocerían en ese momento. Esto constituye una fuga de información temporal (*temporal data leakage*), puesto que el modelo estaría aprendiendo a partir de información futura.

La implementación corregida evita este problema de particionamiento al establecer límites temporales explícitos mediante `arrival_date`, garantizando que las reservas utilizadas para el entrenamiento tengan fechas de llegada anteriores al inicio del período de validación.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [X] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [X] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [X] Corrí `entrenar.py` y leí el costo de los dos modelos.

```
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/entrenar.py 
Entrenamiento: 78589 reservas. Validacion: 18442 reservas.
 linea-base: umbral 0.05, costo 0 euros, recall 1.0, precision 1.0
     bosque: umbral 0.25, costo 0 euros, recall 1.0, precision 1.0
 sin modelo: 673600 euros (no se sobrevende ninguna habitacion)

Process finished with exit code 0
```
- [X] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [X] `comprobar.py` dice `Etapa 2: OK`.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: OK
Etapa 3: revisa (no hay version con el alias produccion en cancelaciones-hotel (TODO 7), o MLflow no responde)
Etapa 4: revisa (reservas_de_la_semana('2017-08-07') deberia traer las 1089 llegadas del 7 al 13 de agosto (TODO 8); puntuar no devuelve las cinco columnas del docstring (TODO 9); test_sobrevender_sigue_al_umbral no tiene ningun assert: nunca puede fallar (TODO 10); pytest no pasa)
Etapa 5: revisa (psi no es el de la Semana 14 (TODO 11); con_decision no sigue el criterio del docstring; reubicados_por_grupo no sigue el docstring)

Process finished with exit code 0
```

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

En este caso, la forma en la que conocemos los datos con un recall 1.0 y precision 1.0 esto indica un tipo de leakage que esta permitiendo que el 
modelo genere una estructura 100% acoplada a los datos entrantes y por tanto tenga metricas precisas. El caso que tenemos aqui puede ser de `target leakage` dado que tenemos una posible fuga de informacion que hace que el modelo pueda sobreajustarse a los datos de entrada.

El problema parte aqui, en la funcion de leer

```python
def leer(periodo):
    """Las reservas de un periodo ("entrenamiento", "validacion" o
    "produccion") de la vista reservas_modelo, ordenadas por llegada."""
    con = duckdb.connect(RUTA_DB)
    reservas = con.execute(
        f"SELECT * FROM reservas_modelo WHERE periodo = '{periodo}' ORDER BY arrival_date, id_reserva"
    ).df()
    con.close()
    return reservas
```
Esta funcion no tiene un filtrado de las columnas de seleccion para el periodo leido, por lo que recarga al caller realizar un filtrado de las columnas retornadas (que incluyen el target y las demas). El filtro no se realiza en el codigo de entrenamiento

```python
    for nombre, estimador in MODELOS.items():
        modelo = Pipeline([("preparar", preparacion()), ("modelo", estimador)])
        modelo.fit(X(entrenamiento), entrenamiento[OBJETIVO])
        probabilidad = modelo.predict_proba(X(validacion))[:, 1]
        umbral, costo_validacion = mejor_umbral(y_validacion, probabilidad)
        marcadas = probabilidad >= umbral
        metricas = {
            "costo_validacion": costo_validacion,
            "recall": round(float(((y_validacion == 1) & marcadas).sum() / (y_validacion == 1).sum()), 4),
            "precision": round(float(((y_validacion == 1) & marcadas).sum() / max(marcadas.sum(), 1)), 4),
        }
```

Aqui el conjunto de entrenamiento usado para el `.fit` del modelo contiene todas las columanas del entrenamiento `entrenamiento = leer("entrenamiento")`, mientras que el objetivo si filtra solo para la columna de `is_cancelled` que es el `OBJETIVO` registrado en el archivo. Dado que las features de entrenamiento tienen el target, tenemos `target leakage` confirmado.

Ademas en la seccion de las columnas de entrada en `hotel.py` la columna de `reservation_status` depende directamente del conocimiento 
del estado final de la habitacion, si se cancelo, o si esta reservada, vacante, etc. La elimine de la lista en

```python
# [DONE] 5: una columna de esta lista se conoce recien cuando la reserva ya se
# cancelo o el huesped ya se fue. Quitala.
CATEGORICAS = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]
```

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Ahora si hay un ganador, el modelo de arbol de decision con Random Forest preenta un recall mas alto y una precision menor relativamente hablando con un costo menor de 421900 euros comparados con 444200 en la linea base.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/entrenar.py 
Entrenamiento: 78589 reservas. Validacion: 18442 reservas.
 linea-base: umbral 0.55, costo 444200 euros, recall 0.4961, precision 0.8645
     bosque: umbral 0.5, costo 421900 euros, recall 0.5806, precision 0.8487
 sin modelo: 673600 euros (no se sobrevende ninguna habitacion)

Process finished with exit code 0

```

En comparación con la estrategia de no sobrevender nunca una habitación, cuyo costo asciende a 673 600 euros, el bosque aleatorio genera un ahorro de 251 700 euros, equivalente a una reducción del 37.37 % del costo operativo.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [X] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [X] TODO 7: la versión nueva tiene el alias `produccion`.
- [X] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.

![](/IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/captura-modelo-produccion.png)

![](/IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/captura-experimento-bosque.png)

- [X] `comprobar.py` dice `Etapa 3: OK`.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: OK
Etapa 3: OK
Etapa 4: revisa (reservas_de_la_semana('2017-08-07') deberia traer las 1089 llegadas del 7 al 13 de agosto (TODO 8); puntuar no devuelve las cinco columnas del docstring (TODO 9); test_sobrevender_sigue_al_umbral no tiene ningun assert: nunca puede fallar (TODO 10); pytest no pasa)
Etapa 5: revisa (psi no es el de la Semana 14 (TODO 11); con_decision no sigue el criterio del docstring; reubicados_por_grupo no sigue el docstring)

Process finished with exit code 0

```

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Al definir la linea de `ultima = corridas["params.ejecucion"].max()` la funcion implementada realiza una busqueda de la ultima ejecucion, como en nuestro caso realizamos una ejecucion luego de generar los modelos de costo perfecto, el sistma determina que la ultima ejecucion es la mas reciente que tiene y es la corregida. Si solo hubiese la corrida inicial el modelo hubiese receptado y promovido a produccion a un modelo con costo 0.

Luego de un mes si alguien quisiera revisar, se les puede direccionar al apartado de `columnas` de los parametros del MLFlow que registramos en donde esta el listado completo de columnas para todos los modelos incluyendo los que pasen a produccion

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [X] TODO 8: la consulta trae las llegadas del lunes al domingo.
```terminaloutput
(.venv) vscode ➜ .../data-science-end-to-end/laboratorios/semana-15-sesion-02/starter (laboratorio/semana-15-02) $ python puntuar_semana.py 2017-08-07
Version 2, umbral 0.5: 1089 llegadas, 236 para sobrevender
 id_reserva arrival_date  probabilidad  sobrevender version_modelo
      13273   2017-08-07         0.702         True              2
      13274   2017-08-07         0.691         True              2
      13275   2017-08-07         0.521         True              2
      13276   2017-08-07         0.329        False              2
      13277   2017-08-07         0.745         True              2
      13278   2017-08-07         0.304        False              2
      13279   2017-08-07         0.304        False              2
      13280   2017-08-07         0.596         True              2
```
- [X] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [X] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.

```terminaloutput
(.venv) vscode ➜ .../data-science-end-to-end/laboratorios/semana-15-sesion-02/starter (laboratorio/semana-15-02) $ pytest -v
========================================================================================================== test session starts ==========================================================================================================
platform linux -- Python 3.11.17, pytest-8.3.3, pluggy-1.7.0 -- /IdeaProjects/data-science-end-to-end/.venv/bin/python3.11
cachedir: .pytest_cache
rootdir: /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter
plugins: platformdirs-4.14.5, anyio-4.6.2.post1
collected 3 items                                                                                                                                                                                                                       

test_puntuar_semana.py::test_columnas_de_salida PASSED                                                                                                                                                                            [ 33%]
test_puntuar_semana.py::test_una_fila_por_reserva_en_orden PASSED                                                                                                                                                                 [ 66%]
test_puntuar_semana.py::test_sobrevender_sigue_al_umbral PASSED                                                                                                                                                                   [100%]

=========================================================================================================== warnings summary ============================================================================================================
../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:64
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:64: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("togetherai_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:78
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:78: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("cohere_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:86
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:86: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("ai21labs_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:95
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:95: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("mosaicml_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:125
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:125: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("openai_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:182
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:182: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("anthropic_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:190
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:190: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("palm_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:230
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:230: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("mistral_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:284
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:284: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("provider", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:311
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:311: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("config", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:351
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:351: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("name")

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:361
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:361: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("model", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:372
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:372: PydanticDeprecatedSince20: Pydantic V1 style `@root_validator` validators are deprecated. You should migrate to Pydantic V2 style `@model_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @root_validator(skip_on_failure=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:394
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:394: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("route_type", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:400
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:400: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("limit", pre=True)

../../../.venv/lib/python3.11/site-packages/pydantic/_internal/_config.py:291
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/pydantic/_internal/_config.py:291: PydanticDeprecatedSince20: Support for class-based `config` is deprecated, use ConfigDict instead. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
==================================================================================================== 3 passed, 16 warnings in 1.03s =====================================================================================================
```
- [X] `comprobar.py` dice `Etapa 4: OK`.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: OK
Etapa 3: OK
Etapa 4: OK
Etapa 5: revisa (psi no es el de la Semana 14 (TODO 11); con_decision no sigue el criterio del docstring; reubicados_por_grupo no sigue el docstring)

Process finished with exit code 0
```

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

Para la semana del 7 al 13 de agosto de 2017 se registran 1089 llegadas, de las cuales 236 se marcan para sobrevender, lo que representa aproximadamente el 21,67 % del total.

Sería necesario implementar un mecanismo de inferencia en línea si el hotel recibiera nuevas reservas de manera continua y necesitara tomar decisiones de sobreventa en el momento en que estas se realizan. En este escenario, el procesamiento por lotes sería insuficiente, puesto que las reservas realizadas después de la ejecución del lunes no serían evaluadas por el modelo durante esa semana.

La inferencia en línea permitiría calcular la probabilidad de cancelación de cada nueva reserva y utilizar este resultado para tomar decisiones inmediatas sobre la disponibilidad y la sobreventa de habitaciones.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

En el caso de la impelmentacion antes del TODO 10, la funcion no realizaba ninguna prueba y no tenia ningun assert, solo realizaba la carga de los datos y no realizaba validacion adicional.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [X] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [X] `con_decision`, sin `TODO`: sigue el docstring.
- [X] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/monitorear.py 
Version 2, umbral 0.5, recall en validacion 0.5806
    mes  reservas  cancelaciones  recall  costo_modelo  costo_sin_modelo  psi_lead_time decision
2017-05      6305           2762   0.586        159300            276200          0.162 mantener
2017-06      5639           2438   0.595        151400            243800          0.234 mantener
2017-07      5310           1984   0.473        167800            198400          0.308  ajustar
2017-08      4923           1814   0.436        147200            181400          0.227  ajustar

Reubicados entre quienes llegaron:
 reservas_Portugal  reservas_resto  tasa_Portugal  tasa_resto  revisar
               568            2975       0.044014    0.067227    False
               590            2611       0.049153    0.090004    False
               578            2748       0.126298    0.088064     True
               718            2391       0.096100    0.064826     True

Process finished with exit code 0
```
- [X] `comprobar.py` dice `Etapa 5: OK`.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: OK
Etapa 3: OK
Etapa 4: OK
Etapa 5: OK

Process finished with exit code 0

```

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

Julio y Agosto marcan que se debe ajustar el modelo dado que ambos tienen un recall menor al  85% del valor del recall de validacion de 0.58 y una disminucion en el PSI registrado para Agosto, aunque Junio debia marcar un problema de ajuste por el PSI. Ninguno de estos meses dice retirar, pero no hay mese en donde el modelo tenga un costo mayor en euros a no tener modelo.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

El PSI de julio mide la diferencia entre la distribución de los datos de ese mes y la distribución de la totalidad de los datos de entrenamiento. Dado que los datos de referencia no están filtrados por mes, el PSI puede estar capturando tanto una deriva de los datos como un comportamiento estacional propio del verano, sin permitir distinguir directamente entre ambos fenómenos.

Julio de 2017 podría compararse contra los datos correspondientes a julio de 2015 y julio de 2016 para obtener una visión más certera de la deriva entre períodos temporalmente equivalentes, reduciendo la influencia de la estacionalidad introducida al considerar la distribución de todos los meses del entrenamiento.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Los meses que requieren revisión son julio y agosto, coincidiendo con los meses en los que también se recomienda ajustar el modelo debido a la disminución del recall. Durante julio, de cada 100 huéspedes de Portugal que llegaron al hotel, aproximadamente 13 fueron reubicados, mientras que para el resto de los huéspedes esta cifra fue de aproximadamente 9. Esto representa una tasa de reubicación aproximadamente un 43,4 % superior para los huéspedes de Portugal.

No eliminaría inmediatamente la variable `country` del modelo sin antes evaluar su influencia sobre el rendimiento económico y la equidad de las predicciones. Para ello, entrenaría una segunda versión del modelo que excluya esta variable y compararía los costos operativos, las métricas de clasificación y las tasas de reubicación de ambos grupos bajo las mismas condiciones de evaluación.

También sería necesario determinar si la diferencia observada está directamente relacionada con la inclusión de `country` o con otras variables correlacionadas con el país de procedencia. La eliminación de esta variable no garantiza por sí sola la desaparición de las diferencias entre los grupos.

La decisión final debería ser tomada conjuntamente por el equipo de ciencia de datos, los responsables de las operaciones y la dirección del hotel, con el asesoramiento del equipo legal y de cumplimiento normativo. El equipo técnico proporciona la evidencia necesaria para tomar una decisión informada que considere tanto los beneficios económicos como las implicaciones éticas y legales del modelo.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo de predicción de cancelaciones continúa generando beneficios económicos para el hotel, pero requiere ajustes debido a la disminución de su rendimiento y las diferencias observadas en las tasas de reubicación entre grupos de huéspedes.

**El número que la sostiene, en euros, con su supuesto:**

Entre mayo y agosto de 2017, el modelo habría generado un ahorro acumulado de 274 100 euros, equivalente a una reducción del 30,46 % respecto al costo de no sobrevender ninguna habitación. Esta estimación se fundamenta en los costos establecidos para las habitaciones vacías y las reubicaciones, suponiendo que dichos costos permanecen constantes durante el período evaluado y que cada reserva sobrevendida que no se cancela requiere una reubicación.

**La limitación que tienen que conocer:**

Durante julio y agosto se observa una disminución de la capacidad del modelo para identificar cancelaciones, acompañada de una tasa de reubicación desproporcionadamente alta para los huéspedes de Portugal. Adicionalmente, en julio se identifica un cambio significativo en la distribución de los datos, aunque no se puede determinar directamente si este cambio corresponde a una deriva de los datos o a un comportamiento estacional. Por lo tanto, no se puede garantizar que los beneficios económicos observados se mantengan durante los próximos meses.

**El pedido (qué decisión necesitas de ellos):**

Solicitaría a la gerencia mantener temporalmente el modelo en producción y autorizar un proceso de ajuste y reevaluación que permita recuperar su capacidad predictiva, investigar la influencia de la variable `country` y reducir las diferencias en las tasas de reubicación. La continuidad definitiva del modelo debería depender de los resultados de esta evaluación, considerando tanto su rentabilidad económica como su impacto sobre los huéspedes.

## Checklist final

- [X] `python comprobar.py` dice `OK` en las cinco etapas.

```terminaloutput
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/comprobar.py 
Etapa 1: OK
Etapa 2: OK
Etapa 3: OK
Etapa 4: OK
Etapa 5: OK

Process finished with exit code 0
``` 
- [X] `pytest -v` pasa.

```terminaloutput
(.venv) vscode ➜ .../data-science-end-to-end/laboratorios/semana-15-sesion-02/starter (laboratorio/semana-15-02) $ pytest -v
========================================================================================================== test session starts ==========================================================================================================
platform linux -- Python 3.11.17, pytest-8.3.3, pluggy-1.7.0 -- /IdeaProjects/data-science-end-to-end/.venv/bin/python3.11
cachedir: .pytest_cache
rootdir: /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter
plugins: platformdirs-4.14.5, anyio-4.6.2.post1
collected 3 items                                                                                                                                                                                                                       

test_puntuar_semana.py::test_columnas_de_salida PASSED                                                                                                                                                                            [ 33%]
test_puntuar_semana.py::test_una_fila_por_reserva_en_orden PASSED                                                                                                                                                                 [ 66%]
test_puntuar_semana.py::test_sobrevender_sigue_al_umbral PASSED                                                                                                                                                                   [100%]

=========================================================================================================== warnings summary ============================================================================================================
../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:64
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:64: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("togetherai_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:78
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:78: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("cohere_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:86
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:86: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("ai21labs_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:95
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:95: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("mosaicml_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:125
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:125: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("openai_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:182
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:182: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("anthropic_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:190
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:190: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("palm_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:230
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:230: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("mistral_api_key", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:284
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:284: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("provider", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:311
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:311: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("config", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:351
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:351: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("name")

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:361
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:361: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("model", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:372
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:372: PydanticDeprecatedSince20: Pydantic V1 style `@root_validator` validators are deprecated. You should migrate to Pydantic V2 style `@model_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @root_validator(skip_on_failure=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:394
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:394: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("route_type", pre=True)

../../../.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:400
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/mlflow/gateway/config.py:400: PydanticDeprecatedSince20: Pydantic V1 style `@validator` validators are deprecated. You should migrate to Pydantic V2 style `@field_validator` validators, see the migration guide for more details. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    @validator("limit", pre=True)

../../../.venv/lib/python3.11/site-packages/pydantic/_internal/_config.py:291
  /IdeaProjects/data-science-end-to-end/.venv/lib/python3.11/site-packages/pydantic/_internal/_config.py:291: PydanticDeprecatedSince20: Support for class-based `config` is deprecated, use ConfigDict instead. Deprecated in Pydantic V2.0 to be removed in V3.0. See Pydantic V2 Migration Guide at https://errors.pydantic.dev/2.9/migration/
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
==================================================================================================== 3 passed, 16 warnings in 1.00s =====================================================================================================
(.venv) vscode ➜ .../data-science-end-to-end/laboratorios/semana-15-sesion-02/starter (laboratorio/semana-15-02) $ 
```
- [X] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [X] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

```
/IdeaProjects/data-science-end-to-end/.venv/bin/python /IdeaProjects/data-science-end-to-end/laboratorios/semana-15-sesion-02/starter/entrenar.py 
Entrenamiento: 78589 reservas. Validacion: 18442 reservas.
 linea-base: umbral 0.55, costo 441200 euros, recall 0.5059, precision 0.8628
     bosque: umbral 0.45, costo 419200 euros, recall 0.6116, precision 0.8394
 sin modelo: 673600 euros (no se sobrevende ninguna habitacion)

Process finished with exit code 0
```

Cuando se conoce la semana el recal del modelo de bosque se incrementa al igual que la linea base, el incremento es relativamente leve, de 3 puntos porcentuales para el recall y una disminucion minuscula en el precision del bosque actual. No obstante, sus resultados economicos para la empresa son mejores. El costo del modelo es de 419200 euros comparados con 421900 para el modelo de bosque previo sin incluir esta columna. Si bien se necesitaria hacer una validacion sustantiva del beneficio economico a largo plazo del modelo igual que a los anteriores, la evidencia inicial demuestra que desde el punto de vista de costo y metricas ML, incluir esta columna mejora el resultado para el negocio.
