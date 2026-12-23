"""Prueba del medidor con grietas dibujadas de largo conocido.

Cada grieta parte como una línea quebrada de largo conocido. Después se abre como se abre la probeta en el
ensayo: las dos mitades giran en sentidos opuestos alrededor de un punto que queda sobre la punta (la bisagra).
Los dos bordes de la abertura son copias giradas de la misma línea, así que el largo real de la grieta es el de
la línea original. Se dibuja a 8 veces la resolución y se reduce, para que los bordes queden como en una imagen
real. El error de cada medida se calcula sin intervención humana.

Uso:
    python pruebas/test_grietas_dibujadas.py      imprime la tabla de errores
    pytest pruebas                                comprueba que el error no supere los límites
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seguimiento_grieta import medidas_del_cuadro

S = 8
ALTO, ANCHO, FILA0, X0 = 260, 300, 200, 150
RECORRIDOS = {                          # tramos (dx, dy hacia arriba) en píxeles; 17 px son cerca de 1 mm
    "recta vertical": [(0, 90)],
    "diagonal 45°": [(64, 64)],
    "al lado y arriba": [(45, 12), (5, 60)],
    "zigzag": [(-22, 25), (30, 22), (-28, 26), (18, 24)],
    "curva": [(8, 20), (18, 18), (24, 12), (26, 4)],
}
ABERTURAS = (4, 12, 25)                 # grados que se abre la grieta
MEDIDAS = ("trayectoria", "filas", "bordes", "borde_izq", "borde_der", "vertical")


def girar(p, centro, grados):
    a = np.deg2rad(grados); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (p - centro) @ R.T + centro


def dibujar(tramos, abertura):
    """Máscara de la grieta abierta, su largo real en píxeles y la fila de origen."""
    pts = [np.array([X0, FILA0 + 70.0]), np.array([X0, FILA0], float)]      # 70 px de muesca bajo el origen
    for dx, dy in tramos:
        pts.append(pts[-1] + [dx, -dy])
    pts = np.array(pts)
    real = float(np.sqrt((np.diff(pts[1:], axis=0) ** 2).sum(1)).sum())
    bisagra = pts[-1] + [0, -15]
    izq, der = girar(pts, bisagra, +abertura / 2), girar(pts, bisagra, -abertura / 2)
    fila0 = 0.5 * (izq[1, 1] + der[1, 1])                                   # fila del origen después de abrir
    lienzo = np.zeros((ALTO * S, ANCHO * S), np.uint8)
    cv2.fillPoly(lienzo, [np.round(np.vstack([izq, der[::-1]]) * S).astype(np.int32)], 255)
    for flanco in (izq, der):                                               # grosor mínimo de 2 px, como una hendidura
        cv2.polylines(lienzo, [np.round(flanco * S).astype(np.int32)], False, 255, 2 * S)
    return cv2.resize(lienzo, (ANCHO, ALTO), interpolation=cv2.INTER_AREA) > 127, real, int(round(fila0))


def tabla_de_errores():
    """Error de cada medida respecto del largo real, en %, para los 15 casos."""
    filas = []
    for nombre, tramos in RECORRIDOS.items():
        for abertura in ABERTURAS:
            m, real, fila0 = dibujar(tramos, abertura)
            r = medidas_del_cuadro(m[:fila0 + 30], fila0)
            filas.append(dict(recorrido=nombre, abertura_grados=abertura, largo_real_px=round(real, 1),
                              **{k: round(100 * (r[k] - real) / real, 1) for k in MEDIDAS}))
    return pd.DataFrame(filas)


def test_la_linea_central_mide_dentro_del_limite():
    """Con la línea central, el error medio no supera 5 % y el máximo no supera 20 %."""
    e = tabla_de_errores()["trayectoria"].abs()
    assert e.mean() <= 5.0, e.mean()
    assert e.max() <= 20.0, e.max()


def test_la_linea_central_mide_mejor_que_la_altura():
    """En una grieta que no sube recta, la altura mide menos que el recorrido."""
    t = tabla_de_errores()
    assert t["trayectoria"].abs().mean() < t["vertical"].abs().mean()


def test_grieta_recta_vertical():
    """En una grieta recta y vertical, recorrido y altura coinciden con el largo real (error bajo 3 %)."""
    t = tabla_de_errores()
    recta = t[t.recorrido == "recta vertical"]
    assert recta["trayectoria"].abs().max() <= 3.0
    assert recta["vertical"].abs().max() <= 3.0


if __name__ == "__main__":
    t = tabla_de_errores()
    print("Error de cada medida respecto del largo real de la grieta dibujada, en %")
    print(t.to_string(index=False))
    print("\nError absoluto medio (%):", t[list(MEDIDAS)].abs().mean().round(1).to_dict())
    print("Error absoluto máximo (%):", t[list(MEDIDAS)].abs().max().round(1).to_dict())
