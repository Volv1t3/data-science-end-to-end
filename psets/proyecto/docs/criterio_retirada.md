# Criterio de ajuste y retirada — SSD MC1

Este criterio corresponde al piloto de priorización de revisiones de SSD,
no a un sistema que reemplace automáticamente unidades. Sus umbrales son
provisionales y requieren aprobación del responsable del modelo y operaciones.
Los casos son observaciones SSD-día, no dispositivos únicos.

## Sustitución y consecuencias

Si se retira el modelo, operaciones vuelve al monitoreo SMART y las alertas
del fabricante, la comprobación de redundancia y la revisión humana del
inventario. No se publica una probabilidad calculada por el modelo retirado.
La línea base Dummy predice la clase mayoritaria y no identifica fallas:
se conserva para comparar, pero no es una alternativa de seguridad.
El equipo pierde la ordenación anticipada de riesgo a 30 días y asume más
trabajo manual. Permanecen activos los mecanismos de alerta existentes.

## Condiciones y respuestas

Las métricas proceden de `/metricas`, `/deriva` y `monitoreo/desempeno.py`,
descritos en `monitoreo.md`. Se archivan cortes por lote y versión: los
contadores en memoria se reinician y no demuestran por sí solos persistencia.
Un período sin datos suficientes no cuenta como período sano ni confirma
la condición. La retirada es una decisión operativa; este documento no
implementa apagado automático.

| Respuesta | Métrica y umbral | Persistencia y mínimo | Riesgo y motivo |
|---|---|---|---|
| Revisar | Cualquier 5xx; o errores 422 > 1 %; o p95 > 200 ms | Un lote diario; para tasas, al menos 100 peticiones | Servicio incompleto o entradas incompatibles. Una incidencia basta para investigar. |
| Retirar temporalmente la publicación | 5xx > 5 % de las peticiones | Dos lotes consecutivos de al menos 100 peticiones | Resultados ausentes o selección accidental de qué SSD reciben evaluación. Dos lotes distinguen un fallo persistente; una corrupción confirmada justifica suspensión inmediata. |
| Revisar | PSI de alguna feature > 0,094631 | Una ventana completa de 300 peticiones | Cambio de población o carga; no prueba pérdida de desempeño. |
| Ajustar, previa investigación | PSI > 0,094631 y tasa de alertas fuera de 1,7 %–6,9 % | Dos lotes diarios completos; al menos 300 casos por lote | Cambios persistentes en entradas y decisiones. Se valida la preparación y se evalúa una nueva versión, sin reentrenar automáticamente. |
| Revisar | Cobertura de verdad madura < 95 % | Una semana con al menos 200 observaciones maduras | Sesgo por etiquetas ausentes: no se puede afirmar que el modelo siga funcionando. |
| Ajustar | PR-AUC < 0,0293 | Una semana completamente madura, con cobertura >= 95 %, al menos 200 casos y 5 positivos, y ambas clases | Pérdida de capacidad de priorización frente a la referencia de validación 0,039071. Una semana abre investigación; no prueba por sí sola una tendencia. |
| Retirar | PR-AUC < 0,0293 | Dos semanas consecutivas que cumplan los mínimos anteriores | Persistencia del deterioro y riesgo de mantenimiento mal priorizado. Se confirma antes la calidad de etiquetas. |

La madurez semanal exige que la última observación de la semana haya
completado 30 días y que termine la ingesta. No se juzga una semana solo
con sus primeras etiquetas: `desempeno.py` admite filas maduras dentro de
una semana todavía incompleta, por lo que el responsable debe comprobar
este cierre antes de aplicar las reglas. El umbral de PR-AUC ya es superado
a la baja por la prueba histórica (0,013095); justifica revisar el piloto,
no autoriza a afirmar dos semanas consecutivas de deterioro en producción.

## Condición por grupo

Se comparan observaciones con cobertura SMART reducida
(`R_9_COUNT_30D < 20`) frente a cobertura de al menos 20 observaciones.
La feature ya está en la entrada registrada; se puede unir con la verdad
por SSD y fecha. Esta división es una hipótesis operativa: menos historial
puede dificultar la detección y dejar menos protegidos los servicios que
dependen de esas unidades. No hay evidencia de que este sea el grupo más
perjudicado, ni datos de clientes, criticidad o redundancia para afirmarlo.

Se revisará un grupo si su tasa de alertas supera el doble de la global
o cae por debajo de la mitad durante una semana con al menos 100 casos de
ese grupo. Con etiquetas, se ajustará si su PR-AUC es menor que el 75 % de
la del otro grupo en dos semanas maduras consecutivas, con al menos 200
casos y 5 positivos en cada grupo y semana y cobertura de verdad >= 95 %.
Si persiste dos semanas maduras adicionales después de investigar, se
suspende el uso del modelo en ese grupo y se vuelve a revisión manual.

Son las mismas métricas ya registradas, desagregadas por la feature; el
reporte actual agrupa únicamente por período y versión. Esta comparación
requiere un análisis adicional del JSONL, no está automatizada en
`desempeno.py`. No se descarta un grupo pequeño: se mantiene revisión humana
hasta acumular evidencia suficiente, sin atribuirle desempeño aceptable.
Una falsa alarma consume capacidad y puede causar reemplazos innecesarios;
una falla no alertada puede afectar datos y disponibilidad de terceros.
Operaciones registra las revisiones y permite solicitar una segunda
evaluación; la recomendación del modelo no anula ese mecanismo.

## Responsables, comunicación y vuelta a producción

- **Revisar:** el responsable del modelo analiza datos y etiquetas con
  operaciones/SRE, que recibe el aviso y registra el incidente.
- **Ajustar:** el responsable del modelo propone la corrección; operaciones
  acuerda el piloto y la capacidad de revisión. Se informa a soporte y a
  los responsables de almacenamiento afectados.
- **Retirar:** operaciones/SRE puede suspender la publicación por incidente;
  el responsable del modelo documenta la evaluación y la persona a cargo
  del servicio aprueba la retirada sostenida. Se avisa a soporte y a los
  responsables de los servicios afectados, con el procedimiento alternativo.

Se conserva la versión, su corrida, el motivo, el período y los datos de
la decisión. Para volver, la versión candidata debe pasar las pruebas de
contrato, trazabilidad y preparación; evaluarse sobre datos temporales
maduros posteriores al ajuste, sin entrenar con ellos; alcanzar PR-AUC
>= 0,0293 y no empeorar frente a la versión retirada en la misma evaluación;
y satisfacer la condición por grupo o mantener ese grupo en revisión manual.
Se requieren dos semanas maduras con los mínimos anteriores para aceptar
el piloto. Operaciones revisa la carga de alertas antes de ampliar su uso.
El responsable registra la aprobación, promueve el alias con
`servicio/promover.py`, exporta, reconstruye la imagen y comprueba la versión
servida. Mover el alias por sí solo no sustituye un contenedor en ejecución.

## Lo que el criterio no ve

Puede cambiar la relación entre SMART y fallas manteniendo PSI y tasa de
alertas estables. El deterioro quedaría oculto durante los 30 días de espera
o en grupos sin suficientes positivos. También puede concentrarse en SSD
que alojan servicios críticos, atributo que el registro no contiene.
Ni una buena PR-AUC global garantiza que el umbral 0,50 detecte suficientes
fallas, ni las métricas de latencia demuestran utilidad. La prueba histórica
solo alertó 4 de 40 casos positivos: por ello la recomendación sigue siendo
un piloto supervisado, sin sustitución de las alertas operativas.
