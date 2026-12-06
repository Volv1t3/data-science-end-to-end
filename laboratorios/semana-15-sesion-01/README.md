# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Según el criterio implementado, la semana del 16 se decide ajustar: el MAE de 4,292 USD supera 1,5 × 1,17 = 1,755 USD, pero todavía no se han completado dos semanas consecutivas con al menos 25 % de pasajeros pagando más de 20 % sobre lo estimado. Mantendría esa regla con una advertencia visible y seguimiento durante la corrección; no interpretaría la espera como ausencia de daño. Retirarlo inmediatamente evitaría seguir mostrando estimaciones poco confiables, pero dejaría a los pasajeros sin esa orientación mientras se prepara una alternativa. Esperar permite comprobar la persistencia del deterioro y validar una corrección, pero expone a más pasajeros a diferencias importantes: la semana siguiente todavía afecta al 46,4 %. Si no se puede mitigar ese perjuicio durante la espera, justificaría una suspensión anticipada, documentando la excepción al criterio.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

El 4,4 % global no describe por igual a todas las zonas. El resultado señala Harlem: con 39 viajes, el 10,3 % terminó con un cobro más de 20 % superior a la estimación, aproximadamente 4 de 39 viajes. Cumple el mínimo de 30 casos y supera el doble de la tasa global (aproximadamente 8,8 %), por lo que corresponde revisarlo incluso antes del deterioro general. Es una señal de perjuicio concentrado que el promedio oculta; estos datos no permiten atribuirlo por sí solos a la zona ni afirmar su causa. Revisaría distancias, tipo de tarifa y errores de ese segmento antes de decidir el ajuste.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Al cerrar la semana del 23, se cumplen dos semanas seguidas por encima del 25 % de daño: 47,1 % y 46,4 %. Por eso `retirar` tiene prioridad aunque `ajustar` también sea verdadero. El script solo calcula la decisión: el responsable del servicio y operaciones deben ejecutarla, desactivar la publicación de estimaciones de esa versión, registrar el motivo y avisar a soporte y al equipo de datos. Mientras se valida una alternativa, el pasajero debería ver que la estimación no está disponible y cómo se determinará el precio final; si existe una tarifa fija verificada, se puede mostrar como tal. No debería seguir apareciendo la predicción retirada ni reemplazarse por un importe inventado. Una versión corregida debe validarse antes de volver a mostrar estimaciones.


## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

La decisión fue `esperar`. Al 14 de diciembre todavía no han transcurrido 21 días desde el domingo 29 de noviembre: esa semana termina de madurar el 20 de diciembre. El recall 0,394 y el costo de 1717 USD son provisionales porque faltan contracargos por confirmar. Aunque `ajustar` sea verdadero, `con_espera` reemplaza la decisión hasta contar con la verdad completa; esperar no significa declarar que el modelo funciona bien.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

El grupo señalado es el de tarjetas extranjeras: aproximadamente 9,8 de cada 100 compras legítimas se envían a revisión, frente a 3,5 de cada 100 en el total. La tasa es unas 2,8 veces la global y se calculó sobre 244 pagos legítimos, por encima del mínimo de 200. Es una carga de revisión desproporcionada que merece investigar incluso cuando el resultado agregado parece aceptable.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Corresponde revisar y preparar un ajuste, en lugar de seguir igual por el buen recall global. El resultado por grupo no activa por sí solo la regla de retirada basada en dos semanas de costo elevado, pero sí revela una carga mayor sobre clientes con tarjetas extranjeras. La decisión debe tomarla el responsable de fraude con operaciones y atención al cliente, considerando las demoras o rechazos que produce la revisión, los fraudes detectados por grupo, el tamaño de muestra y el costo real de cada error. Un ajuste debe probar que reduce el perjuicio sin dejar sin protección a ese grupo; mientras se evalúa, debe existir revisión humana y posibilidad de reclamar.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Al evaluar con `HOY = "2026-12-21"`, la semana del 23 pasa a `retirar`: los fraudes confirmados suben de 66 a 82, el recall queda en 0,402 y el costo alcanza 2056 USD. Ya está madura y, junto con los 2359 USD de la semana del 16, completa dos semanas consecutivas por encima de 2 × 867 = 1734 USD. La espera permitió completar las confirmaciones y aplicar la regla con datos maduros; el paso del tiempo por sí solo no corrigió el modelo.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

En la simulación de deriva de datos de Semana 14, el PSI de R_9_MEAN_7D fue 5,542716, superior al umbral 0,094631: activaría la condición de revisar una ventana completa. La prueba histórica sin alteración tuvo PR-AUC 0,013095, inferior a 0,0293, por lo que también justifica revisar el piloto. No puedo afirmar que ya corresponda retirar por dos semanas consecutivas: el monitoreo de Semana 13 solo contiene un caso de prueba y no permite calcular PR-AUC de producción ni verificar persistencia semanal. La simulación conceptual mostró además PR-AUC 0,004878 con PSI cero. El criterio completo está en [`criterio_retirada.md`](../../psets/proyecto/docs/criterio_retirada.md).

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

Propongo revisar por separado los SSD-día con cobertura SMART reducida (R_9_COUNT_30D < 20), porque menos historial puede limitar la detección y trasladar el riesgo a los servicios que dependen de esas unidades. Es una hipótesis para investigar, no una conclusión demostrada de que ese grupo sufra más. No disponemos de criticidad del servicio, redundancia ni identidad de sus usuarios para establecer quién resulta más perjudicado. El documento exige mínimos de casos y positivos, compara la tasa de alertas y PR-AUC por cobertura y mantiene revisión humana cuando la evidencia es insuficiente.
