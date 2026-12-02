"""Grieta abierta en cada cuadro del video de un ensayo de flexión en tres puntos (probeta SENB), con OpenCV.

No usa redes neuronales ni entrenamiento. Hace cuatro cosas:
- calibrar: en el primer cuadro busca los bordes de la probeta, la escala (mm por píxel, a partir del alto W de
  la probeta), el centro de la muesca y la fila del corte inicial a0;
- seguir_cabezal y sincronizar: sigue el cabezal de la máquina en el video y une el reloj del video con la
  bajada del cabezal que entrega la máquina de ensayo;
- frentes_region: separa por color la grieta abierta (fondo rojo u hendidura oscura) y la zona blanca;
- medir_video: avance vertical de la grieta contra la bajada del cabezal.

Supuestos fijos de esta versión, que hay que cambiar para otro montaje: cuadros de 640 px de ancho con la
probeta horizontal y la muesca abajo, fondo rojo detrás de la probeta, W = 20 mm, a0 = 10 mm y cabezal a
10 mm/min.
"""
import cv2
import numpy as np
from scipy.signal import medfilt

V_MM_S = 10.0 / 60.0          # velocidad del cabezal programada en la Zwick, 10 mm/min
W_MM, A0_MM = 20.0, 10.0      # alto de la probeta y corte inicial de diseño, en mm

# Umbrales de color (niveles de 0 a 255). Se dejan juntos para poder moverlos y ver cuánto cambia el resultado.
UMBRALES = dict(rojo_rg=21,   # un píxel es fondo rojo si rojo − verde supera este valor...
                rojo_b=42,    # ...y además su azul es menor que este
                oscuro=38,    # un píxel es hendidura oscura si su gris es menor que este valor
                blanco=40)    # un píxel es zona blanca si su gris supera al del PLA sano en este valor


def leer_video(ruta):
    """Entrega, uno por uno, la hora real (s) y la imagen de cada cuadro guardado en el video."""
    cap = cv2.VideoCapture(str(ruta))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, fr
    cap.release()


def calibrar(f0):
    """Primer cuadro: bordes de la probeta, escala, centro de la muesca y posición del corte inicial.

    Los bordes superior e inferior se buscan en los costados (lejos de la muesca y del cabezal).
    Como entre ellos hay W = 20 mm, la escala es 20 mm dividido por esa cantidad de píxeles.
    """
    flanco = np.concatenate([f0[:, 70:170, :], f0[:, 470:570, :]], axis=1).astype(float)
    b0, g0, r0 = flanco[..., 0], flanco[..., 1], flanco[..., 2]
    pla = (b0 > 32) & ((r0 - g0) < 25)                       # píxeles de PLA: ni rojos ni negros
    filas = np.where(pla.mean(axis=1) > 0.5)[0]
    y_sup, y_inf = int(filas[0]), int(filas[-1])
    H_px = y_inf - y_sup
    mm_px = W_MM / H_px                                       # escala única de todo el análisis

    f = f0.astype(float)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    banda = ((r[y_inf - 70:y_inf - 20, 230:430] - g[y_inf - 70:y_inf - 20, 230:430]) > 22) | (b[y_inf - 70:y_inf - 20, 230:430] < 32)
    cols = np.where(banda.sum(axis=0) > 10)[0]
    x_m = 230 + int(np.median(cols)) if len(cols) else 325    # columna del centro de la muesca

    y_punta = y_sup + int(round(0.5 * H_px))                  # punta visible de la muesca (sirve de semilla)
    for y in range(y_inf - 30, y_sup + 130, -1):
        seg = slice(x_m - 14, x_m + 15)
        hueco = (((r[y, seg] - g[y, seg]) > 20) | (b[y, seg] < 35)).sum()
        if hueco == 0:
            y_punta = y
            break
    y_a0 = y_inf - A0_MM / mm_px                              # fila del corte inicial de diseño (a0 = 10 mm)
    gris = (b + g + r) / 3.0
    zona = (slice(y_sup + 20, y_punta - 15), slice(x_m - 25, x_m + 25))
    return dict(y_sup=y_sup, y_inf=y_inf, H_px=H_px, mm_px=mm_px, x_m=x_m, y_punta=y_punta, y_a0=float(y_a0),
                a_visible_mm=float((y_inf - y_punta) * mm_px), gris_base=float(np.median(gris[zona])))


def frentes_region(fr, cal, dy_px, umbrales=UMBRALES, media_ancho=120):
    """Grieta abierta y zona blanca en un cuadro, por crecimiento de región (sigue grietas en diagonal).

    1. Ventana (máscara ROI) de ±120 px alrededor de la muesca, desde 12 px bajo el borde superior
       hasta 30 px bajo la punta visible. La ventana baja dy_px junto con la probeta.
    2. Píxeles abiertos = fondo rojo o hendidura oscura (ver UMBRALES).
    3. Se queda solo con la mancha abierta que toca la muesca. Su fila más alta es el frente de la grieta.
    4. Zona blanca = píxeles bastante más claros que el PLA sano, en manchas pegadas a la grieta (a menos de 6 px).
    Devuelve la fila del frente, la ventana, la máscara de la grieta y la de la zona blanca.
    """
    y_sup_c = cal["y_sup"] + dy_px
    y_punta_c = cal["y_punta"] + dy_px
    x1, x2 = max(0, cal["x_m"] - media_ancho), min(fr.shape[1], cal["x_m"] + media_ancho)
    y1, y2 = max(0, y_sup_c + 12), min(fr.shape[0], y_punta_c + 30)
    if y2 - y1 < 20:
        return None, (x1, x2, y1, y2), None, None
    f = fr[y1:y2, x1:x2].astype(float)                        # solo se convierte la ventana, no todo el cuadro
    Bz, G, R = f[..., 0], f[..., 1], f[..., 2]
    Gr = (Bz + G + R) / 3.0
    rojo = ((R - G) > umbrales["rojo_rg"]) & (Bz < umbrales["rojo_b"])
    abierto = (rojo | (Gr < umbrales["oscuro"])).astype(np.uint8)
    n, et = cv2.connectedComponents(abierto, connectivity=8)
    # semilla: franja de la muesca bajo la punta visible; si ya salió del cuadro, las últimas filas visibles
    ys0 = slice(max(0, min(y_punta_c - y1 + 2, (y2 - y1) - 6)), y2 - y1)
    xs0 = slice(max(0, cal["x_m"] - x1 - 14), cal["x_m"] - x1 + 15)
    ids = np.unique(et[ys0, xs0])
    ids = ids[ids > 0]
    grieta = np.isin(et, ids)
    if not grieta.any():
        return None, (x1, x2, y1, y2), None, None
    y_ab = y1 + int(np.where(grieta.any(axis=1))[0][0])
    blanco = ((Gr > cal["gris_base"] + umbrales["blanco"]) & ~rojo).astype(np.uint8)
    cerca = cv2.dilate(grieta.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    nb, eb = cv2.connectedComponents(blanco, connectivity=8)
    idb = np.unique(eb[cerca & (blanco > 0)])
    idb = idb[idb > 0]
    zona_blanca = np.isin(eb, idb) & ~grieta
    return y_ab, (x1, x2, y1, y2), grieta, zona_blanca


def seguir_cabezal(ruta, cal):
    """Cuánto ha bajado el cabezal (en píxeles) en cada cuadro del video.

    Se recorta un trozo del cabezal en el primer cuadro (plantilla) y se busca ese mismo trozo en cada
    cuadro siguiente. El cabezal es de metal y no se deforma, así que la plantilla calza siempre.
    """
    x0, x1 = cal["x_m"] - 55, cal["x_m"] + 55
    y1t, y2t = max(8, cal["y_sup"] - 70), cal["y_sup"] - 12
    ts, ys, plantilla = [], [], None
    for t, fr in leer_video(ruta):
        franja = cv2.cvtColor(fr[:, x0 - 6:x1 + 6], cv2.COLOR_BGR2GRAY)   # solo la franja del cabezal
        if plantilla is None:
            plantilla = franja[y1t:y2t, 6:-6]
        m = cv2.matchTemplate(franja, plantilla, cv2.TM_CCOEFF_NORMED)
        _, _, _, (cx, cy) = cv2.minMaxLoc(m)
        col, yy = m[:, cx], float(cy)
        if 0 < cy < len(col) - 1:                              # afinado a fracción de píxel
            curv = col[cy - 1] - 2 * col[cy] + col[cy + 1]
            if curv != 0:
                yy = cy + 0.5 * (col[cy - 1] - col[cy + 1]) / curv
        ts.append(t); ys.append(yy - y1t)
    return np.array(ts), np.array(ys)


def sincronizar(ts, y_cab, delta_final):
    """Une el reloj del video con el de la Zwick.

    El cabezal baja en línea recta (velocidad constante) y se detiene cuando la Zwick termina el ensayo.
    Se ajusta una recta al tramo de bajada y el fin del ensayo, t_fin, es el instante en que esa recta
    llega al punto más bajo. Hacia atrás, δ(t) = δ_final − v (t_fin − t), entre 0 y δ_final.
    """
    i_max = int(np.argmax(y_cab)); y_max = y_cab[i_max]
    tramo = (y_cab > 0.15 * y_max) & (y_cab < 0.85 * y_max) & (np.arange(len(y_cab)) < i_max)
    pend, corte = np.polyfit(ts[tramo], y_cab[tramo], 1)       # píxeles por segundo
    t_fin = (y_max - corte) / pend
    t_inicio = t_fin - delta_final / V_MM_S
    residuo = float(np.std(y_cab[tramo] - (pend * ts[tramo] + corte)))
    # cuánto se había movido ya el cabezal en el instante calculado como inicio (acercamiento de la precarga)
    previo_mm = float(np.interp(t_inicio, ts, y_cab) * V_MM_S / pend) if t_inicio >= ts[0] else float("nan")
    delta = np.clip(delta_final - V_MM_S * (t_fin - ts), 0.0, delta_final)
    return dict(t_fin=float(t_fin), t_inicio=float(t_inicio), px_s=float(pend), mm_px_cabezal=float(V_MM_S / pend),
                residuo_px=residuo, previo_mm=previo_mm, delta=delta)


def medir_video(ruta, delta_final, umbrales=UMBRALES, guardar=(0.4, 0.75, 1.0), previo=None):
    """Mide un video completo y devuelve el avance de la grieta contra la bajada del cabezal δ.

    Avance de la grieta abierta, Δa = distancia vertical entre la fila del corte inicial (a0 = 10 mm) y el
    frente de la grieta, en mm. Antes de comparar, la fila del corte inicial se baja lo mismo que bajó el
    cabezal, porque la probeta baja con él.
    `guardar` son las fracciones de δ_final en las que se conserva la imagen para dibujarla después.
    `previo` es un resultado anterior del mismo video: se reutilizan su calibración y el seguimiento del
    cabezal (sirve para repetir la medición con otros umbrales sin volver a seguir el cabezal).
    """
    ruta = str(ruta)
    if previo is None:
        cap = cv2.VideoCapture(ruta)
        ok, f0 = cap.read()
        cap.release()
        cal = calibrar(f0)
        ts, y_cab = seguir_cabezal(ruta, cal)
    else:
        cal, ts, y_cab = previo["cal"], previo["t_cabezal"], previo["y_cabezal"]
    sinc = sincronizar(ts, y_cab, delta_final)
    delta_t = sinc["delta"]
    d0 = delta_t[0]                                            # δ del primer cuadro (0 si el video partió antes del ensayo)
    n_fin = int(np.searchsorted(ts, sinc["t_fin"], side="right"))
    k0 = max(0, int(np.argmax(delta_t > 0)) - 1)
    quiero = {int(np.argmin(np.abs(delta_t[:n_fin] - f * delta_final))): f for f in guardar}

    t_m, d_m, da, area, imagenes = [], [], [], [], {}
    for k, (t, fr) in enumerate(leer_video(ruta)):
        if k < k0:
            continue
        if k >= n_fin:
            break
        baja_px = (delta_t[k] - d0) / cal["mm_px"]
        y_ab, roi, grieta, zona = frentes_region(fr, cal, int(round(baja_px)), umbrales)
        if y_ab is None:
            a, ar = 0.0, 0.0
        else:
            a = (cal["y_a0"] + baja_px - y_ab) * cal["mm_px"]
            ar = float(zona.sum()) * cal["mm_px"] ** 2
        t_m.append(t); d_m.append(delta_t[k]); da.append(max(0.0, a)); area.append(ar)
        if k in quiero:
            imagenes[quiero[k]] = (fr.copy(), float(delta_t[k]), int(round(baja_px)))
    # mediana de 5 cuadros para quitar saltos que duran uno o dos cuadros; después, la grieta no retrocede
    da = np.maximum.accumulate(medfilt(da, kernel_size=5))
    area = medfilt(area, kernel_size=5)
    if len(area) > 4:
        area[-2:] = area[-3]                                   # la mediana no alcanza los dos últimos cuadros
    return dict(cal=cal, sinc={k: v for k, v in sinc.items() if k != "delta"}, t_cabezal=ts, y_cabezal=y_cab,
                n_guardados=len(ts), duracion_s=float(ts[-1]), t=np.array(t_m), delta=np.array(d_m),
                da_abierta=da, area_blanca=area, imagenes=imagenes)


def avance_en_cuadro(fr, cal, baja_px, umbrales=UMBRALES):
    """Δa (mm) y área blanca (mm²) de un solo cuadro. Sirve para probar otros umbrales sobre la misma imagen."""
    y_ab, roi, grieta, zona = frentes_region(fr, cal, int(round(baja_px)), umbrales)
    if y_ab is None:
        return 0.0, 0.0
    return max(0.0, (cal["y_a0"] + baja_px - y_ab) * cal["mm_px"]), float(zona.sum()) * cal["mm_px"] ** 2
