# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Le diría: «En la semana del 16 de noviembre, 145 de los 308 viajes (47,1 %) terminaron con un cobro más de 20 % superior a la estimación, frente al 2,7 % de la primera semana». Este porcentaje describe una diferencia que entiende la gerente sin conocer el MAE. Además, el cobro superó la estimación en 4,23 USD por viaje en promedio esa semana; esa diferencia no equivale por sí sola a una pérdida de la empresa.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

- **Métrica:** el técnico muestra el error absoluto medio en USD; el ejecutivo muestra el porcentaje de viajes cuyo cobro supera en más de 20 % la estimación.
- **Título:** el técnico identifica la métrica y la segmentación («Error Absoluto Medio (MAE) por Semana y Tipo de Tarifa»); el ejecutivo comunica la conclusión («Las últimas semanas muestran más pasajeros pagando significativamente sobre la tarifa estimada»).
- **Series:** el técnico presenta dos series de barras, taxímetro y tarifa fija, más una línea de referencia de prueba de 1,17 USD; el ejecutivo presenta una sola serie agregada y no incluye esa referencia.
- **Colores:** en el técnico, azul y naranja distinguen tipos de tarifa, y rojo señala la referencia; en el ejecutivo, azul identifica las primeras dos semanas y naranja destaca las dos últimas.
- **Etiquetas y leyenda:** el técnico muestra importes con dos decimales y una leyenda; el ejecutivo usa porcentajes con un decimal y no necesita leyenda.
- **Lo que se conserva:** los mismos viajes, las cuatro semanas, el eje temporal y las barras como forma de comparación.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**El error aumenta desde el 16 de noviembre en los viajes con taxímetro.**

![Error semanal por tipo de tarifa](starter/ejercicio1/grafico_tecnico.png)

Se calculó el MAE semanal de 1156 viajes comparando la estimación de la versión 1 con el cobro final, por tipo de tarifa.<br>
En taxímetro pasó de 1,30 USD a 4,75 USD en la semana del 16/11; en tarifa fija se mantuvo entre 0,22 y 0,44 USD.<br>
El deterioro se concentra en taxímetro y justifica revisar ese segmento antes de actualizar el modelo.<br>
Son cuatro semanas observadas: no identifican la causa y la referencia de prueba de 1,17 USD es global, no específica de cada segmento.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Casi la mitad de los viajes terminó con un cobro más de 20 % superior a la estimación en las últimas dos semanas.**

![Viajes con cobros superiores a la estimación](starter/ejercicio1/grafico_ejecutivo.png)

La proporción de viajes con esa diferencia pasó del 2,7 % al 47,1 % y 46,4 % en las dos últimas semanas.<br>
El cobro superó la estimación en unos 4,2 USD por viaje en promedio esas semanas; aún no se midieron pérdidas, reclamos ni abandonos.<br>
Recomendamos revisar las estimaciones de viajes con taxímetro y mostrar una advertencia de variación mientras se investiga.<br>
Solicitamos autorización para esa medida temporal y tiempo del equipo para validar una corrección antes de desplegarla.


## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

El paso 4 indicó: «La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dólares, 2,7 veces una semana normal». Para decidir, faltan una acción propuesta, su responsable, el esfuerzo o presupuesto requerido y los riesgos de actuar o esperar. También debe aclararse que son costos estimados con supuestos, no pérdidas contables verificadas.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

En la semana del 16 de noviembre quedaron sin detectar 55 de 76 fraudes, frente a 17 y 19 en las dos semanas anteriores. Con los supuestos de 40 USD por fraude no detectado y 3 USD por revisión de un pago legítimo, el costo estimado subió a 2359 USD frente a 867 USD por semana normal; cuatro semanas así sumarían 5968 USD adicionales. Recomendamos investigar la caída y evaluar una regla temporal de revisión con los datos ya confirmados. Solicitamos autorización y capacidad del equipo para validar y probar esa medida antes de desplegarla. Mientras se valida, siguen existiendo fraudes no detectados y aumentar la revisión puede generar más falsas alarmas.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Lo indicaría en ambas versiones: en el mensaje ejecutivo como supuesto que condiciona la cifra y en el técnico con la fórmula y el análisis de sensibilidad. Si cada fraude no detectado costara 20 USD, la semana del 16 costaría 55 × 20 + 53 × 3 = 1259 USD; una semana normal costaría 18 × 20 + 49 × 3 = 507 USD. El exceso sería 752 USD por semana, o 3008 USD en cuatro semanas, aproximadamente 2,48 veces el costo normal. Seguiría recomendando investigar, pero el presupuesto y la conveniencia de aumentar revisiones tendrían que reevaluarse porque el beneficio económico potencial sería menor.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

En la versión ejecutiva usé 489 observaciones enviadas a revisión y 4 de 40 observaciones de falla detectadas (36 sin alertar), cifras que no aparecen en la técnica. Se obtienen de las predicciones de la versión 1 sobre las 9782 observaciones de prueba, con umbral 0,50; coinciden con la precisión y el recall guardados en `corridas_proyecto.csv`. Son observaciones SSD-día, no cantidades de dispositivos únicos. Los entregables están en [`resultados_tecnico.pdf`](../../psets/proyecto/docs/resultados_tecnico.pdf) y [`resultados_ejecutivo.pdf`](../../psets/proyecto/docs/resultados_ejecutivo.pdf).

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

En ambas indiqué que la verdad tarda 30 días más la demora de ingesta y que falta evidencia suficiente en operación. En la técnica precisé que el registro de prueba del servicio solo contiene un caso y no permite calcular PR-AUC de producción; en la ejecutiva expliqué que todavía no se ha demostrado su desempeño en operación y que no detecta todas las fallas ni reemplaza las alarmas actuales.
