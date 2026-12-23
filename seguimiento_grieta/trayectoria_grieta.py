"""Largo de la grieta siguiendo su trayectoria (no solo su altura), sobre la máscara que ya entrega vision_grieta.py.

Pedido de los profesores en la clase del 18-11-2026 (grabación "optimización entrega...", minutos 3:07 a 4:01 y
13:00 a 17:59): el crecimiento de grieta es el recorrido desde la punta original, no el desplazamiento vertical;
tomar el punto central entre el borde izquierdo y el derecho, sumar la distancia entre cada punto y el anterior
("suma vectorial"), quedarse con la rama más larga si hay dos, y dibujar el recorrido para comprobarlo.

Este módulo no cambia vision_grieta.py: usa su calibración, su sincronización y su máscara de grieta abierta, y
agrega cuatro medidas del mismo cuadro para poder compararlas:
  1. vertical      altura del frente sobre el corte inicial (lo entregado el 18-11);
  2. trayectoria   línea central de la grieta (esqueleto), camino más largo desde el corte inicial, medido como
                   suma de tramos rectos cortos;
  3. por filas     el punto medio entre los dos bordes en cada fila, sumando tramo a tramo (la idea tal como se
                   dibujó en la pizarra);
  4. bordes        el largo del borde izquierdo y el del derecho, de la fila de origen a la punta, y su promedio
                   (la alternativa "irse por el borde" o "perímetro sobre dos" conversada en clase).
"""
from collections import deque

import cv2
import numpy as np
from scipy.signal import medfilt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from . import vision_grieta as vg

PASO_PX = 5        # cada cuántos píxeles del camino se pone un punto central (5 px son cerca de 0,3 mm)
VECINOS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _largo(puntos):
    """Suma de las distancias entre puntos consecutivos (en píxeles)."""
    p = np.asarray(puntos, float)
    return float(np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1)).sum()) if len(p) > 1 else 0.0


def _camino_mas_largo(esq):
    """Camino más largo sobre el esqueleto, partiendo del píxel del esqueleto que cruza la fila de origen."""
    ys, xs = np.nonzero(esq)
    if len(ys) < 2:
        return None
    indice = -np.ones(esq.shape, int)
    indice[ys, xs] = np.arange(len(ys))
    fi, co, pe = [], [], []
    for dy, dx in VECINOS:
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < esq.shape[0]) & (x2 >= 0) & (x2 < esq.shape[1])
        j = indice[y2[ok], x2[ok]]
        v = j >= 0
        fi.append(np.arange(len(ys))[ok][v]); co.append(j[v])
        pe.append(np.full(v.sum(), np.hypot(dy, dx)))
    grafo = coo_matrix((np.concatenate(pe), (np.concatenate(fi), np.concatenate(co))), shape=(len(ys), len(ys))).tocsr()
    en_origen = np.where(ys == ys.max())[0]                     # la fila más baja que quedó es la de origen
    # Dijkstra da la distancia más corta por el esqueleto desde la fila de origen hasta cada píxel.
    # La punta de la grieta es el píxel que queda más lejos, y el camino hasta él es la rama más larga.
    dist, previo, _ = dijkstra(grafo, directed=False, indices=en_origen, return_predecessors=True, min_only=True)
    dist[~np.isfinite(dist)] = -1
    k = int(np.argmax(dist))
    camino = []
    while k >= 0:
        camino.append((xs[k], ys[k])); k = previo[k]
    return np.array(camino[::-1], float)


def medidas_del_cuadro(grieta, fila_origen, paso=PASO_PX):
    """Las cuatro medidas (en píxeles) de un cuadro. `grieta` es la máscara dentro de la ventana y `fila_origen`
    la fila del corte inicial (a0) dentro de esa ventana. Devuelve también los puntos centrales para dibujarlos."""
    vacio = dict(vertical=0.0, trayectoria=0.0, filas=0.0, borde_izq=0.0, borde_der=0.0, bordes=0.0, puntos=None, punta=None, origen=None)
    alto = grieta.shape[0]
    fila_origen = int(round(fila_origen))
    if fila_origen < 1 or not grieta[:min(fila_origen, alto)].any():
        return vacio
    if fila_origen >= alto:                                    # el corte inicial ya salió de la ventana por abajo
        grieta = np.vstack([grieta, np.repeat(grieta[-1:], fila_origen - alto + 1, axis=0)])
    # la grieta se alarga hacia abajo repitiendo su última fila, para que la línea central llegue recta al origen
    larga = np.vstack([grieta, np.repeat(grieta[-1:], 80, axis=0)]).astype(np.uint8)
    n, et = cv2.connectedComponents(larga, connectivity=8)
    ids = np.unique(et[fila_origen]); ids = ids[ids > 0]
    if len(ids) == 0:
        return vacio
    larga = np.isin(et, ids)
    arriba = larga[:fila_origen + 1]                            # lo que queda sobre el corte inicial
    cols0 = np.nonzero(arriba[fila_origen])[0]
    filas_con = np.nonzero(arriba.any(axis=1))[0]
    vertical = float(fila_origen - filas_con[0])

    # 2. trayectoria: esqueleto (línea a igual distancia de los dos bordes) y camino más largo desde el origen
    esq = skeletonize(larga)[:fila_origen + 1]
    camino = _camino_mas_largo(esq)
    if camino is None:
        return vacio | dict(vertical=vertical)
    # el esqueleto termina un poco antes del borde: se agrega el tramo hasta el píxel de grieta más adelantado
    base = camino[max(0, len(camino) - 9)]
    rumbo = camino[-1] - base
    if np.hypot(*rumbo) > 0:
        rumbo = rumbo / np.hypot(*rumbo)
        yy, xx = np.nonzero(arriba)
        cerca = np.hypot(xx - camino[-1][0], yy - camino[-1][1]) <= 12
        if cerca.any():
            adelante = (xx[cerca] - camino[-1][0]) * rumbo[0] + (yy[cerca] - camino[-1][1]) * rumbo[1]
            lado = np.abs(-(xx[cerca] - camino[-1][0]) * rumbo[1] + (yy[cerca] - camino[-1][1]) * rumbo[0])
            adelante = np.where(lado <= 2.5, adelante, -1)
            if adelante.max() > 0.5:
                i = int(np.argmax(adelante))
                camino = np.vstack([camino, [xx[cerca][i], yy[cerca][i]]])
    sel = list(range(0, len(camino), paso))
    if sel[-1] != len(camino) - 1:
        sel.append(len(camino) - 1)
    puntos = camino[sel]                                        # puntos centrales, uno cada `paso` píxeles
    trayectoria = _largo(puntos)

    # 3. por filas: punto medio entre el borde izquierdo y el derecho, cada `paso` filas
    medios = []
    for y in list(range(fila_origen, filas_con[0], -paso)) + [filas_con[0]]:
        c = np.nonzero(arriba[y])[0]
        if len(c):
            medios.append((0.5 * (c.min() + c.max()), y))
    filas = _largo(medios)

    # 4. por los bordes: largo del borde izquierdo y del derecho, desde la fila de origen hasta la punta
    contornos, _ = cv2.findContours(arriba.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contornos, key=len)[:, 0, :].astype(float)
    i_p = int(np.argmin(np.hypot(c[:, 0] - puntos[-1][0], c[:, 1] - puntos[-1][1])))
    en_base = np.where(c[:, 1] == fila_origen)[0]
    i_i, i_d = en_base[np.argmin(c[en_base, 0])], en_base[np.argmax(c[en_base, 0])]

    def arco(i, j, evitar):
        ida = np.arange(i, j + 1) if i <= j else np.r_[np.arange(i, len(c)), np.arange(0, j + 1)]
        if evitar in ida[1:-1]:
            ida = (np.arange(j, i + 1) if j <= i else np.r_[np.arange(j, len(c)), np.arange(0, i + 1)])[::-1]
        s_ = list(range(0, len(ida), paso))
        if s_[-1] != len(ida) - 1:
            s_.append(len(ida) - 1)
        return _largo(c[ida[s_]])
    borde_izq, borde_der = arco(i_i, i_p, i_d), arco(i_d, i_p, i_i)
    return dict(vertical=vertical, trayectoria=trayectoria, filas=filas, borde_izq=borde_izq, borde_der=borde_der,
                bordes=0.5 * (borde_izq + borde_der),
                puntos=puntos, punta=puntos[-1], origen=puntos[0])


def grieta_con_puentes(fr, cal, dy_px, umbrales=vg.UMBRALES, puente_px=9, media_ancho=120):
    """La misma grieta abierta de vision_grieta.frentes_region, pero uniendo antes las aberturas que están
    separadas por menos de `puente_px` píxeles (9 px son cerca de 0,5 mm). Sirve para el grupo químico, donde
    quedan hilos de plástico cruzando la grieta y la parten en varias manchas."""
    y_sup_c, y_punta_c = cal["y_sup"] + dy_px, cal["y_punta"] + dy_px
    x1, x2 = max(0, cal["x_m"] - media_ancho), min(fr.shape[1], cal["x_m"] + media_ancho)
    y1, y2 = max(0, y_sup_c + 12), min(fr.shape[0], y_punta_c + 30)
    if y2 - y1 < 20:
        return None
    f = fr[y1:y2, x1:x2].astype(float)
    Bz, G, R = f[..., 0], f[..., 1], f[..., 2]
    rojo = ((R - G) > umbrales["rojo_rg"]) & (Bz < umbrales["rojo_b"])
    abierto = (rojo | ((Bz + G + R) / 3.0 < umbrales["oscuro"])).astype(np.uint8)
    abierto = cv2.morphologyEx(abierto, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (puente_px, puente_px)))
    n, et = cv2.connectedComponents(abierto, connectivity=8)
    ys0 = slice(max(0, min(y_punta_c - y1 + 2, (y2 - y1) - 6)), y2 - y1)
    xs0 = slice(max(0, cal["x_m"] - x1 - 14), cal["x_m"] - x1 + 15)
    ids = np.unique(et[ys0, xs0]); ids = ids[ids > 0]
    return np.isin(et, ids) if len(ids) else None


def medir_trayectoria_video(ruta, delta_final, umbrales=vg.UMBRALES, guardar=(0.4, 0.75, 1.0)):
    """Recorre un video y entrega, contra la bajada del cabezal δ, las medidas en mm, la posición de la punta de
    la grieta respecto del corte inicial (x hacia la derecha, y hacia arriba, en mm) y el recorrido final."""
    ruta = str(ruta)
    cap = cv2.VideoCapture(ruta); ok, f0 = cap.read(); cap.release()
    cal = vg.calibrar(f0)
    ts, y_cab = vg.seguir_cabezal(ruta, cal)
    sinc = vg.sincronizar(ts, y_cab, delta_final)
    delta_t = sinc["delta"]; d0 = delta_t[0]
    n_fin = int(np.searchsorted(ts, sinc["t_fin"], side="right"))
    k0 = max(0, int(np.argmax(delta_t > 0)) - 1)
    quiero = {int(np.argmin(np.abs(delta_t[:n_fin] - f * delta_final))): f for f in guardar}
    nombres = ("vertical", "trayectoria", "filas", "borde_izq", "borde_der", "bordes")
    serie = {k: [] for k in nombres + ("trayectoria_puentes",)}
    t_m, d_m, px, py, imagenes, caminos, ultimos = [], [], [], [], {}, [], deque(maxlen=10)
    for k, (t, fr) in enumerate(vg.leer_video(ruta)):
        if k < k0:
            continue
        if k >= n_fin:
            break
        baja_px = (delta_t[k] - d0) / cal["mm_px"]
        y_ab, roi, grieta, zona = vg.frentes_region(fr, cal, int(round(baja_px)), umbrales)
        fila0 = cal["y_a0"] + baja_px - roi[2]
        m = medidas_del_cuadro(grieta, fila0) if grieta is not None else medidas_del_cuadro(np.zeros((2, 2), bool), 1)
        unida = grieta_con_puentes(fr, cal, int(round(baja_px)), umbrales)
        mp = medidas_del_cuadro(unida, fila0) if unida is not None else m
        for n in nombres:
            serie[n].append(m[n] * cal["mm_px"])
        serie["trayectoria_puentes"].append(mp["trayectoria"] * cal["mm_px"])
        if m["punta"] is not None:
            # posición respecto de un centro de referencia fijo: la columna de la muesca en el primer cuadro
            # y la fila del corte inicial (que baja con la probeta). En mm; y positivo hacia arriba.
            centro = np.array([cal["x_m"] - roi[0], fila0])
            rel = (m["puntos"] - centro) * [cal["mm_px"], -cal["mm_px"]]
            px.append(rel[-1][0]); py.append(rel[-1][1]); caminos.append(rel)
        else:
            px.append(0.0); py.append(0.0); caminos.append(np.zeros((1, 2)))
        t_m.append(t); d_m.append(delta_t[k])
        foto = dict(cuadro=fr, delta=float(delta_t[k]), roi=roi, grieta=grieta, unida=unida,
                    puntos=None if m["puntos"] is None else m["puntos"] + [roi[0], roi[2]],
                    puntos_puentes=None if mp["puntos"] is None else mp["puntos"] + [roi[0], roi[2]],
                    fila_a0=float(cal["y_a0"] + baja_px), camino_mm=caminos[-1],
                    trayectoria_puentes=mp["trayectoria"] * cal["mm_px"], **{n: m[n] * cal["mm_px"] for n in nombres})
        if k in quiero and quiero[k] < 1.0:
            imagenes[quiero[k]] = foto
        ultimos.append(foto)                                   # se conservan solo los 10 cuadros finales
    crudo = {n: np.array(v) for n, v in serie.items()}
    # igual que en la entrega anterior: mediana de 5 cuadros y, después, la grieta no retrocede
    suave = {n: np.maximum.accumulate(medfilt(v, 5)) if len(v) >= 5 else v for n, v in crudo.items()}
    # cuadro final para dibujar: entre los 10 últimos, el que más se parece al valor final ya filtrado
    # (así no se muestra un cuadro con un salto que el filtro de mediana descartó)
    final = suave["trayectoria"][-1] if len(suave["trayectoria"]) else 0.0
    imagenes[1.0] = min(ultimos, key=lambda f: abs(f["trayectoria"] - final))
    return dict(cal=cal, sinc={k: v for k, v in sinc.items() if k != "delta"}, t=np.array(t_m), delta=np.array(d_m),
                crudo=crudo, punta_x=medfilt(np.array(px), 5), punta_y=medfilt(np.array(py), 5),
                camino_final=imagenes[1.0]["camino_mm"], imagenes=imagenes, **suave)
