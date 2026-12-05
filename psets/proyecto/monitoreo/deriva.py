"""PSI de ventanas SMART respecto de una referencia congelada."""
from collections import deque
from threading import Lock
import numpy as np


def proporciones(valores, cortes):
    conteos, _ = np.histogram(valores, [-np.inf, *cortes, np.inf])
    return conteos / max(1, conteos.sum())


def psi(referencia, actual):
    r, a = np.clip(referencia, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((a-r)*np.log(a/r)))


class MonitorDeriva:
    def __init__(self, referencia):
        self.referencia = referencia
        self.filas = deque(maxlen=referencia['ventana'])
        self.lock = Lock()

    def registrar(self, caracteristicas):
        with self.lock:
            self.filas.append(dict(caracteristicas))

    def estado(self):
        with self.lock:
            filas = list(self.filas)
        valores = {
            nombre: psi(ref['proporciones'], proporciones([f[nombre] for f in filas], ref['cortes']))
            for nombre, ref in self.referencia['features'].items()
        } if filas else {}
        return {'observaciones': len(filas), 'ventana': self.referencia['ventana'],
                'umbral': self.referencia['umbral'], 'psi': valores,
                'alerta': len(filas) == self.referencia['ventana'] and
                          any(v > self.referencia['umbral'] for v in valores.values())}
