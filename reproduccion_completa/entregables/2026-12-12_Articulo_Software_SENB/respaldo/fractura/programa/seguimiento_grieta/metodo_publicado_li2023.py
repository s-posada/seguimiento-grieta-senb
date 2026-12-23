"""Largo de grieta según un método ya publicado, para compararlo con el nuestro sobre la misma mancha de grieta.

Fuente: Z. Li, C. Yin y X. Zhang, "Crack Segmentation Extraction and Parameter Calculation of Asphalt Pavement
Based on Image Processing", Sensors 23 (2023) 9161, https://doi.org/10.3390/s23229161, sección 4.3.
El artículo calcula el largo en tres pasos:
  (1) esqueleto de la grieta con el algoritmo de adelgazamiento de Zhang y Suen;
  (2) quitar las rebabas del esqueleto con el "método del umbral de dominios conectados", en cuatro pasos;
  (3) contar los píxeles que quedan, l, y multiplicar por la escala (ecuación 14, L = l × β).
Lo que el artículo no fija y aquí se declara:
  - el umbral de tamaño de las rebabas ("an appropriate threshold"); se usa 10 px y se prueba con 5 y 20;
  - β aparece definido como escala de área (mm²/px); para un largo se usa la escala lineal en mm/px.
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize

UMBRAL_REBABA_PX = 10
_NUCLEO = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)


def _vecinos(m):
    """Cuántos de los ocho vecinos de cada píxel son grieta."""
    return cv2.filter2D(m.astype(np.float32), -1, _NUCLEO, borderType=cv2.BORDER_CONSTANT).round().astype(int)


def quitar_rebabas(esq, umbral=UMBRAL_REBABA_PX):
    """Los cuatro pasos de la sección 4.3 (2) del artículo."""
    esq = esq.astype(bool)
    # paso 1: los píxeles con más de 2 vecinos se anotan y se pasan a fondo; el esqueleto queda partido en ramas
    nudos = esq & (_vecinos(esq) > 2)
    ramas = esq & ~nudos
    # pasos 2 y 3: se cuenta el tamaño de cada rama (dominio conectado, ocho vecinos) y se borran las chicas
    n, et, datos, _ = cv2.connectedComponentsWithStats(ramas.astype(np.uint8), connectivity=8)
    grande = datos[:, cv2.CC_STAT_AREA] >= umbral
    grande[0] = False
    queda = grande[et]
    # paso 4: se recorren los píxeles anotados y se devuelve cada uno que tenga más de 1 vecino de grieta
    for y, x in zip(*np.nonzero(nudos)):
        y1, y2, x1, x2 = max(0, y - 1), y + 2, max(0, x - 1), x + 2
        if queda[y1:y2, x1:x2].sum() > 1:
            queda[y, x] = True
    return queda


def largo_li2023(mancha, umbral=UMBRAL_REBABA_PX, esqueleto=None):
    """Largo en píxeles según la ecuación 14, antes de multiplicar por la escala. Devuelve también el esqueleto
    limpio para poder dibujarlo. `mancha` es la grieta sobre el corte inicial. Si se entrega `esqueleto`, se usa
    ese en vez de calcularlo (sirve para darle al método el mismo esqueleto que usa el nuestro)."""
    esq = skeletonize(np.asarray(mancha, bool)) if esqueleto is None else np.asarray(esqueleto, bool)   # Zhang y Suen
    limpio = quitar_rebabas(esq, umbral)
    return float(limpio.sum()), limpio


def mancha_sobre_el_corte(grieta, fila_origen):
    """La misma preparación que hace trayectoria_grieta.medidas_del_cuadro antes de medir: se queda con la mancha
    unida a la fila del corte inicial y entrega (a) la parte que queda sobre esa fila y (b) el esqueleto que usa
    nuestro método, que sale de la mancha alargada 80 filas hacia abajo y recortada en la fila del corte."""
    alto = grieta.shape[0]
    fila_origen = int(round(fila_origen))
    if fila_origen < 1 or not grieta[:min(fila_origen, alto)].any():
        return None, None
    if fila_origen >= alto:
        grieta = np.vstack([grieta, np.repeat(grieta[-1:], fila_origen - alto + 1, axis=0)])
    larga = np.vstack([grieta, np.repeat(grieta[-1:], 80, axis=0)]).astype(np.uint8)
    n, et = cv2.connectedComponents(larga, connectivity=8)
    ids = np.unique(et[fila_origen]); ids = ids[ids > 0]
    if len(ids) == 0:
        return None, None
    larga = np.isin(et, ids)
    return larga[:fila_origen + 1], skeletonize(larga)[:fila_origen + 1]
