"""Genera las dos diapositivas PDF de Semana 14, sesión 2 (requiere reportlab)."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parent
W, H = 960, 540


def slide(nombre, titulo, subtitulo, tabla, bloques, pie):
    c = canvas.Canvas(str(ROOT / nombre), pagesize=(W,H))
    c.setTitle(titulo)
    c.setFillColor(colors.HexColor('#102A43')); c.rect(0,0,W,H,fill=1,stroke=0)
    def texto(s,x,y,width,size=16,color='#FFFFFF'):
        p=Paragraph(s,ParagraphStyle('s',fontName='Helvetica',fontSize=size,leading=size*1.27,textColor=colors.HexColor(color)))
        _,h=p.wrap(width,H);p.drawOn(c,x,y-h);return h
    texto(titulo,38,506,884,25)
    texto(subtitulo,38,428,884,12,'#A9D6E5')
    t=Table(tabla,colWidths=[350,180,180],rowHeights=29)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#247BA0')),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#EAF2F8')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),12),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),12)]))
    tw,th=t.wrap(W,H);t.drawOn(c,38,388-th)
    y=360-th
    for titulo_b,contenido in bloques:
        h=texto('<b>'+titulo_b+'</b> '+contenido,38,y,884,15);y-=h+14
    texto(pie,38,34,884,9,'#B8C9D6')
    c.showPage();c.save()


slide('resultados_tecnico.pdf',
      'La MLP mejora la línea base, pero pierde desempeño fuera de validación.',
      'MC1 · versión 1 · 41 features SMART · umbral de decisión 0,50 · evaluación histórica',
      [['Average precision (PR-AUC)','MLP (32, 16)','Dummy'],['Validación: 9798 observaciones','0,039071','0,006532'],['Prueba: 9782 observaciones','0,013095','0,004089']],
      [('Validación temporal.', 'Entrenamiento hasta junio de 2019; validación agosto–septiembre; prueba noviembre; embargo en julio y octubre. Selección por validación, sin ajustar con prueba.'),
       ('Monitoreo y simulación.', 'PR-AUC: 0,013095 normal; 0,006955 con desplazamiento SMART; 0,004878 con etiquetas reasignadas. PSI de R_9: 5,543 en deriva de datos y 0 en conceptual; umbral 0,094631.'),
       ('Límites.', 'Muestra de entrenamiento sobremuestreada; probabilidades sin calibrar. La verdad requiere 30 días más ingesta. El registro de prueba del servicio tiene un único caso: no permite medir PR-AUC de producción.')],
      'Fuentes: corridas_proyecto.csv; simulacion_deriva.csv; monitoreo_semanal.csv. Simulaciones sintéticas; no prueban deriva real.')

slide('resultados_ejecutivo.pdf',
      'Conviene un piloto supervisado antes de automatizar el mantenimiento.',
      'SSD MC1 · resultados históricos · revisión humana antes de migrar datos o reemplazar unidades',
      [['Resultado al aplicar la regla actual','Casos','Interpretación'],['Observaciones enviadas a revisión','489 de 9782','Carga de revisión'],['Observaciones de falla detectadas','4 de 40','36 no alertadas']],
      [('Qué significa.', 'En la prueba histórica, la regla generó muchas revisiones y dejó sin alertar la mayoría de los casos de falla; los casos son observaciones de SSD por día, no equipos únicos.'),
       ('Qué recomendamos y necesitamos.', 'Mantener un piloto con revisión humana y solicitar capacidad del equipo de operaciones para analizar las alertas, registrar costos reales y validar una mejor regla antes de ampliar su uso.'),
       ('Qué no garantiza.', 'No detecta todas las fallas ni reemplaza las alarmas operativas. Confirmar el resultado exige 30 días más el tiempo de recopilar los datos; todavía no hay evidencia suficiente de desempeño en operación.')],
      'Fuente: prueba histórica de noviembre de 2019, versión 1, regla actual. No se han medido ahorros ni pérdidas económicas reales.')
