"""Videos del ensayo SENB con abertura (CTOD*, delta local, CMOD), desplazamiento y relación tiempo-fuerza.

Genera en `entregables/2026-12-17_Videos_Abertura_y_Desplazamiento/`:
  - 12 videos individuales H.264 (`<probeta>_abertura_y_desplazamiento.mp4`).
  - 1 video comparativo de los 4 grupos sincronizados por tiempo/desplazamiento
    (`Comparativo_4_grupos_abertura_y_desplazamiento.mp4`).
  - En `respaldo/`:
      * `abertura_12_probetas_resumen.csv`
      * `series_abertura_tiempo_fuerza/<probeta>.csv` (serie cuadro a cuadro)
      * `muestras_revision/<probeta>_final.png` (fotograma de control por probeta)

Uso (Python de .venv):
    .venv/Scripts/python.exe 03_scripts/video_abertura_y_desplazamiento.py
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI))
RAIZ = AQUI.parent
E3 = RAIZ / "entregables/2026-11-25_Entrega3"
VIDEOS = E3 / "datos/videos"
XLS = RAIZ / "segundo ensayo/ensayo flexión correcto/Ensayo de flexión_correcto.xls"
SALIDA = RAIZ / "entregables/2026-12-17_Videos_Abertura_y_Desplazamiento"
RESPALDO = SALIDA / "respaldo"
SERIES_DIR = RESPALDO / "series_abertura_tiempo_fuerza"
MUESTRAS_DIR = RESPALDO / "muestras_revision"

# Paleta institucional UdeC + colores del esquema del profesor para vectores de abertura
UDEC_AZUL = (34, 60, 106)       # #223c6a
UDEC_AMARILLO = (230, 155, 10)  # #e69b0a
UDEC_GRIS = (140, 140, 140)
COL_CTOD = (0, 148, 96)         # verde (CTOD* en base a0)
COL_DLOC = (205, 38, 38)        # rojo (delta local detrás de la punta)
COL_CMOD = (34, 96, 185)        # azul (CMOD en boca inferior)
COL_TRAY = (195, 128, 0)        # ámbar (trayectoria)

NOMBRE = {"B": "Blanco", "TQ": "Químico", "TT": "Térmico", "TTQ": "Combinado"}
COMPARAR = ["B_002", "TQ_001", "TT_001", "TTQ_001"]

# Geometría del lienzo: recorte vertical más amplio para ver también la boca inferior mientras esté en cuadro
ZOOM = 3
MEDIO_ANCHO = 140               # 280 px * 3 = 840 px de ancho
ALTO_REC = 240                  # 240 px * 3 = 720 px de alto (muestra desde arriba de la punta hasta la boca)
PANEL = 580                     # panel derecho 580 x 720 -> total 1420 x 720 (par, ideal para H.264)
PASO_MALLA = 0.02               # mm de bajada entre cuadros del video comparativo (0,12 s a 10 mm/min)


def fuente(tam, negrita=False):
    return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if negrita else "C:/Windows/Fonts/arial.ttf", tam)


F_TIT = fuente(26, True)
F_SUB = fuente(17, True)
F_NUM = fuente(24, True)
F_TXT = fuente(16)
F_CHICA = fuente(14)
F_MINI = fuente(13, True)


def fmt(x, nd=2):
    if x is None or not np.isfinite(x):
        return "fuera de cuadro"
    return f"{x:.{nd}f}".replace(".", ",")


def dibujar_vector_cv(rec, p1, p2, color_bgr, grosor=3):
    """Dibuja un vector de abertura con topes perpendiculares en ambos extremos."""
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    dist = np.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    cv2.line(rec, (x1, y1), (x2, y2), color_bgr, grosor, cv2.LINE_AA)
    # pequeños topes perpendiculares en los extremos
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    px, py = -uy * 7, ux * 7
    for (xa, ya) in ((x1, y1), (x2, y2)):
        cv2.line(
            rec,
            (int(round(xa - px)), int(round(ya - py))),
            (int(round(xa + px)), int(round(ya + py))),
            color_bgr,
            max(2, grosor - 1),
            cv2.LINE_AA,
        )


def lado_izquierdo(fr, cal, baja_px, grieta, roi, puntos, punta_xy, ctod_seg, dloc_seg, cmod_seg):
    """Recorte ampliado con trayectoria, punta de grieta y vectores CTOD* (verde), delta local (rojo) y CMOD (azul)."""
    ya0 = cal["y_a0"] + baja_px
    # encuadre anclado a la base a0 con margen inferior para ver también la muesca y la boca si está en cuadro
    yb = int(round(ya0)) + 100
    ya = yb - ALTO_REC
    xa = cal["x_m"] - MEDIO_ANCHO
    xb = cal["x_m"] + MEDIO_ANCHO

    lienzo = np.zeros((ALTO_REC, 2 * MEDIO_ANCHO, 3), np.uint8)
    y1, y2 = max(0, ya), min(fr.shape[0], yb)
    x1, x2 = max(0, xa), min(fr.shape[1], xb)
    if y2 > y1 and x2 > x1:
        lienzo[y1 - ya:y2 - ya, x1 - xa:x2 - xa] = fr[y1:y2, x1:x2]
    rec = cv2.resize(lienzo, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)

    def T(x, y):
        return (int(round((x - xa + 0.5) * ZOOM)), int(round((y - ya + 0.5) * ZOOM)))

    # contorno sutil de la grieta abierta
    if grieta is not None:
        g = np.zeros((ALTO_REC, 2 * MEDIO_ANCHO), np.uint8)
        rx1, rx2, ry1, ry2 = roi
        gy1, gy2 = max(ry1, ya), min(ry2, yb)
        gx1, gx2 = max(rx1, xa), min(rx2, xb)
        if gy2 > gy1 and gx2 > gx1:
            g[gy1 - ya:gy2 - ya, gx1 - xa:gx2 - xa] = grieta[gy1 - ry1:gy2 - ry1, gx1 - rx1:gx2 - rx1]
        g = cv2.resize(g, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rec, cs, -1, (170, 235, 170), 1, cv2.LINE_AA)

    # línea de referencia de la base inicial del corte (a0 = 10 mm)
    y0_px = T(xa, ya0)[1]
    if 0 <= y0_px < rec.shape[0]:
        for xk in range(0, rec.shape[1], 18):
            cv2.line(rec, (xk, y0_px), (min(rec.shape[1], xk + 9), y0_px), (200, 200, 200), 1, cv2.LINE_AA)

    # trayectoria central (amarillo UdeC en BGR)
    if puntos is not None and len(puntos) > 1:
        pts = np.array([T(*p) for p in puntos], np.int32)
        cv2.polylines(rec, [pts], False, (10, 155, 230), 3, cv2.LINE_AA)

    # vector CMOD (azul) si está visible en cuadro
    if cmod_seg is not None:
        p1, p2 = T(*cmod_seg[0]), T(*cmod_seg[1])
        dibujar_vector_cv(rec, p1, p2, (210, 110, 34), 3)

    # vector CTOD* (verde) en la base a0
    if ctod_seg is not None:
        p1, p2 = T(*ctod_seg[0]), T(*ctod_seg[1])
        dibujar_vector_cv(rec, p1, p2, (96, 175, 0), 4)

    # vector delta_local (rojo) perpendicular detrás de la punta
    if dloc_seg is not None:
        p1, p2 = T(*dloc_seg[0]), T(*dloc_seg[1])
        dibujar_vector_cv(rec, p1, p2, (40, 40, 230), 4)

    # punta de grieta (punto rojo con borde blanco, igual al esquema del profesor)
    if punta_xy is not None:
        pt = T(*punta_xy)
        cv2.circle(rec, pt, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(rec, pt, 5, (35, 35, 225), -1, cv2.LINE_AA)

    # regla de 5 mm arriba a la izquierda
    L = int(round(5.0 / cal["mm_px"] * ZOOM))
    cv2.rectangle(rec, (20, 22), (20 + L, 28), (255, 255, 255), -1)

    im = Image.fromarray(cv2.cvtColor(rec, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.text((20 + L / 2, 34), "5 mm", font=F_TXT, fill=(255, 255, 255), anchor="ma")

    # etiquetas limpias al lado derecho de cada vector visible
    if dloc_seg is not None:
        p2 = T(*dloc_seg[1])
        if 10 < p2[1] < rec.shape[0] - 40:
            d.text((min(rec.shape[1] - 75, p2[0] + 10), p2[1] - 8), "δ local", font=F_MINI, fill=(255, 110, 110))
    if ctod_seg is not None:
        p2 = T(*ctod_seg[1])
        if 10 < p2[1] < rec.shape[0] - 40:
            d.text((min(rec.shape[1] - 75, p2[0] + 10), p2[1] - 8), "CTOD*", font=F_MINI, fill=(100, 240, 155))
    if cmod_seg is not None:
        p2 = T(*cmod_seg[1])
        if 10 < p2[1] < rec.shape[0] - 40:
            d.text((min(rec.shape[1] - 75, p2[0] + 10), p2[1] - 8), "CMOD", font=F_MINI, fill=(120, 195, 255))

    # barra de leyenda inferior discreta
    H_im, W_im = im.size[1], im.size[0]
    d.rectangle((0, H_im - 34, W_im, H_im), fill=(22, 26, 34))
    ley = [
        ((235, 65, 65), "Punta / δ local (1 mm)"),
        ((60, 210, 130), "CTOD* (base a0)"),
        ((95, 175, 255), "CMOD (boca)"),
        (UDEC_AMARILLO, "Trayectoria"),
    ]
    xk = 18
    for col, txt in ley:
        d.rectangle((xk, H_im - 22, xk + 14, H_im - 12), fill=col)
        d.text((xk + 20, H_im - 25), txt, font=F_CHICA, fill=(235, 235, 235))
        xk += 205 if "Punta" in txt else (180 if "CTOD" in txt else 145)
    return im


def lado_derecho(
    h,
    grupo,
    t_cur,
    delta_cur,
    fuerza_cur,
    tray_cur,
    ctod_cur,
    dloc_cur,
    cmod_cur,
    t_xls,
    f_xls,
    t_hist,
    f_hist,
    ctod_hist,
    dloc_hist,
    cmod_hist,
    tray_hist,
):
    """Panel derecho con telemetría, gráfico Tiempo-Fuerza y gráfico Aberturas + Trayectoria vs. Tiempo."""
    H = ALTO_REC * ZOOM
    im = Image.new("RGB", (PANEL, H), (255, 255, 255))
    d = ImageDraw.Draw(im)

    # barra superior institucional UdeC
    d.rectangle((0, 0, PANEL, 8), fill=UDEC_AZUL)
    d.text((22, 18), f"{h.replace('_0', ' ')}  ·  {NOMBRE[grupo]}", font=F_TIT, fill=UDEC_AZUL)
    d.text(
        (22, 52),
        f"Tiempo: {fmt(t_cur, 1)} s    |    Bajada δ: {fmt(delta_cur, 2)} mm    |    Fuerza: {fmt(fuerza_cur, 1)} N",
        font=F_TXT,
        fill=(55, 60, 70),
    )
    d.line((22, 78, PANEL - 22, 78), fill=(225, 228, 234), width=1)

    # 4 lecturas clave en grilla 2x2
    cards = [
        (22, 88, "Trayectoria Δa", fmt(tray_cur) + " mm", COL_TRAY),
        (298, 88, "CTOD* (base a0)", (fmt(ctod_cur) + " mm") if np.isfinite(ctod_cur) else "fuera de cuadro", COL_CTOD),
        (22, 142, "δ local (1 mm de punta)", fmt(dloc_cur) + " mm", COL_DLOC),
        (298, 142, "CMOD (boca)", (fmt(cmod_cur) + " mm") if np.isfinite(cmod_cur) else "fuera de cuadro", COL_CMOD),
    ]
    for x, y, lab, val, col in cards:
        d.rectangle((x, y + 3, x + 5, y + 42), fill=col)
        d.text((x + 13, y), lab, font=F_CHICA, fill=(95, 100, 110))
        f_val = F_NUM if "fuera" not in val else F_SUB
        d.text((x + 13, y + 18), val, font=f_val, fill=col if "fuera" not in val else (145, 145, 145))

    t_max = max(30.0, float(np.ceil(t_xls[-1] / 10.0) * 10.0))

    # --- GRÁFICO 1: RELACIÓN TIEMPO - FUERZA ---
    gx, gy, gw, gh = 68, 412, 480, 178
    f_max = 600.0
    d.text((22, gy - gh - 26), "Relación tiempo – fuerza  (F en N contra t en s, v = 10 mm/min)", font=F_SUB, fill=UDEC_AZUL)
    # grilla horizontal suave
    for fv in (0, 200, 400, 600):
        yy = gy - fv / f_max * gh
        d.line((gx, yy, gx + gw, yy), fill=(235, 237, 240), width=1)
        d.text((gx - 8, yy), str(fv), font=F_CHICA, fill=(115, 115, 115), anchor="rm")
    paso_t = 10 if t_max <= 50 else 20
    for tv in range(0, int(t_max) + 1, paso_t):
        xx = gx + tv / t_max * gw
        d.line((xx, gy, xx, gy - gh), fill=(242, 244, 247), width=1)
        d.text((xx, gy + 5), f"{tv} s", font=F_CHICA, fill=(115, 115, 115), anchor="ma")
    d.line((gx, gy, gx + gw, gy), fill=(90, 95, 105), width=2)
    d.line((gx, gy, gx, gy - gh), fill=(90, 95, 105), width=2)

    # curva completa tenue de referencia (submuestreada para rapidez)
    idx_sub = np.linspace(0, len(t_xls) - 1, min(300, len(t_xls))).astype(int)
    pts_full = [(gx + t_xls[k] / t_max * gw, gy - min(f_max, max(0.0, f_xls[k])) / f_max * gh) for k in idx_sub]
    if len(pts_full) > 1:
        d.line(pts_full, fill=(210, 215, 224), width=2)

    # tramo recorrido en azul UdeC
    if len(t_hist) > 1:
        pts_cur = [(gx + a / t_max * gw, gy - min(f_max, max(0.0, b)) / f_max * gh) for a, b in zip(t_hist, f_hist)]
        d.line(pts_cur, fill=UDEC_AZUL, width=3)
    # punto actual y cursor vertical
    xc = gx + min(t_max, t_cur) / t_max * gw
    yc = gy - min(f_max, max(0.0, fuerza_cur)) / f_max * gh
    d.line((xc, gy, xc, gy - gh), fill=UDEC_AMARILLO, width=1)
    d.ellipse((xc - 5, yc - 5, xc + 5, yc + 5), fill=UDEC_AMARILLO, outline=UDEC_AZUL, width=2)

    # --- GRÁFICO 2: ABERTURA (CTOD*, delta local, CMOD) Y TRAYECTORIA VS TIEMPO ---
    g2x, g2y, g2w, g2h = 68, 672, 480, 185
    y_max = 9.0
    d.text((22, g2y - g2h - 26), "Abertura (CTOD*, δ local, CMOD) y trayectoria Δa (mm) vs. tiempo (s)", font=F_SUB, fill=UDEC_AZUL)
    for yv in (0, 3, 6, 9):
        yy = g2y - yv / y_max * g2h
        d.line((g2x, yy, g2x + g2w, yy), fill=(235, 237, 240), width=1)
        d.text((g2x - 8, yy), str(yv), font=F_CHICA, fill=(115, 115, 115), anchor="rm")
    for tv in range(0, int(t_max) + 1, paso_t):
        xx = g2x + tv / t_max * g2w
        d.line((xx, g2y, xx, g2y - g2h), fill=(242, 244, 247), width=1)
        d.text((xx, g2y + 5), f"{tv} s", font=F_CHICA, fill=(115, 115, 115), anchor="ma")
    d.line((g2x, g2y, g2x + g2w, g2y), fill=(90, 95, 105), width=2)
    d.line((g2x, g2y, g2x, g2y - g2h), fill=(90, 95, 105), width=2)

    def trazar_serie(ts, ys, col, w_line=3):
        seg = []
        for a, b in zip(ts, ys):
            if np.isfinite(b):
                seg.append((g2x + min(t_max, a) / t_max * g2w, g2y - min(y_max, max(0.0, b)) / y_max * g2h))
            else:
                if len(seg) > 1:
                    d.line(seg, fill=col, width=w_line)
                seg = []
        if len(seg) > 1:
            d.line(seg, fill=col, width=w_line)

    trazar_serie(t_hist, tray_hist, (175, 175, 175), 2)
    trazar_serie(t_hist, cmod_hist, COL_CMOD, 3)
    trazar_serie(t_hist, ctod_hist, COL_CTOD, 3)
    trazar_serie(t_hist, dloc_hist, COL_DLOC, 3)

    # leyenda compacta dentro de la esquina superior izquierda del gráfico 2
    lx, ly = g2x + 12, g2y - g2h + 6
    for col, txt in ((COL_CTOD, "CTOD*"), (COL_DLOC, "δ local"), (COL_CMOD, "CMOD"), ((155, 155, 155), "Δa")):
        d.line((lx, ly + 7, lx + 16, ly + 7), fill=col, width=3)
        d.text((lx + 21, ly), txt, font=F_CHICA, fill=(65, 70, 80))
        lx += 82 if "local" not in txt else 88

    return im


def procesar_probeta(arg):
    """Mide abertura + tiempo-fuerza de una probeta, exporta su CSV y renderiza video individual + malla."""
    import abertura_grieta as ag
    import trayectoria_grieta as tg
    import vision_grieta as vg

    cv2.setNumThreads(1)
    h, grupo, delta_final, carpeta_tmp = arg
    ruta = VIDEOS / (h.replace("_", "") + ".avi")
    res = ag.medir_abertura_video(ruta, XLS, h, delta_final)
    cal = res["cal"]
    mm_px = cal["mm_px"]
    d0 = res["delta"][0]
    n = len(res["delta"])

    # Guardar serie completa cuadro a cuadro (CSV reproducible)
    df_serie = pd.DataFrame(
        {
            "tiempo_s": np.round(res["tiempo_s"], 4),
            "desplazamiento_mm": np.round(res["delta"], 4),
            "fuerza_N": np.round(res["fuerza_N"], 3),
            "trayectoria_mm": np.round(res["trayectoria"], 4),
            "altura_mm": np.round(res["vertical"], 4),
            "CTOD_estrella_mm": np.round(res["ctod_mm"], 4),
            "delta_local_mm": np.round(res["dloc_mm"], 4),
            "CMOD_mm": np.round(res["cmod_mm"], 4),
            "CTOD_visible": res["ctod_vis"],
            "CMOD_visible": res["cmod_vis"],
        }
    )
    df_serie.to_csv(SERIES_DIR / f"{h}_abertura_tiempo_fuerza.csv", index=False)

    tam = (2 * MEDIO_ANCHO * ZOOM + PANEL, ALTO_REC * ZOOM)
    completo = cv2.VideoWriter(str(Path(carpeta_tmp) / f"{h}_completo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, tam)
    malla = cv2.VideoWriter(
        str(Path(carpeta_tmp) / f"{h}_malla.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (tam[0] // 2, tam[1] // 2)
    )

    i, siguiente = 0, 0.0
    ultimo_cuadro = None
    for t_vid, fr in vg.leer_video(ruta):
        if i >= n:
            break
        if t_vid < res["t"][0] - 1e-6:
            continue
        baja_px = (res["delta"][i] - d0) / mm_px
        y_ab, roi, grieta, zona = vg.frentes_region(fr, cal, int(round(baja_px)))
        puntos = None
        if grieta is not None:
            fila0 = cal["y_a0"] + baja_px - roi[2]
            m = tg.medidas_del_cuadro(grieta, fila0)
            if m["puntos"] is not None:
                puntos = m["puntos"] + [roi[0], roi[2]]

        izq = lado_izquierdo(
            fr,
            cal,
            baja_px,
            grieta,
            roi,
            puntos,
            res["puntas_xy"][i],
            res["ctod_segs"][i],
            res["dloc_segs"][i],
            res["cmod_segs"][i],
        )
        der = lado_derecho(
            h,
            grupo,
            res["tiempo_s"][i],
            res["delta"][i],
            res["fuerza_N"][i],
            res["trayectoria"][i],
            res["ctod_mm"][i],
            res["dloc_mm"][i],
            res["cmod_mm"][i],
            res["t_xls"],
            res["f_xls"],
            res["tiempo_s"][: i + 1],
            res["fuerza_N"][: i + 1],
            res["ctod_mm"][: i + 1],
            res["dloc_mm"][: i + 1],
            res["cmod_mm"][: i + 1],
            res["trayectoria"][: i + 1],
        )
        cuadro = cv2.cvtColor(np.hstack([np.asarray(izq), np.asarray(der)]), cv2.COLOR_RGB2BGR)
        completo.write(cuadro)
        ultimo_cuadro = cuadro
        while res["delta"][i] >= siguiente:
            malla.write(cv2.resize(cuadro, (tam[0] // 2, tam[1] // 2), interpolation=cv2.INTER_AREA))
            siguiente += PASO_MALLA
        i += 1

    # mantener 1 segundo detenido al final del video individual
    if ultimo_cuadro is not None:
        for _ in range(25):
            completo.write(ultimo_cuadro)
        cv2.imwrite(str(MUESTRAS_DIR / f"{h}_final.png"), ultimo_cuadro)
    completo.release()
    malla.release()

    # resumen estadístico de la probeta
    i_pk = int(np.argmax(res["fuerza_N"]))
    ctod_ok = np.where(res["ctod_vis"] & np.isfinite(res["ctod_mm"]))[0]
    cmod_ok = np.where(res["cmod_vis"] & np.isfinite(res["cmod_mm"]))[0]
    resumen = {
        "probeta": h,
        "grupo": grupo,
        "cuadros": n,
        "mm_por_px": round(mm_px, 5),
        "P_max_N": round(float(res["fuerza_N"][i_pk]), 2),
        "t_peak_s": round(float(res["tiempo_s"][i_pk]), 2),
        "delta_peak_mm": round(float(res["delta"][i_pk]), 3),
        "t_final_s": round(float(res["tiempo_s"][-1]), 2),
        "delta_final_mm": round(float(res["delta"][-1]), 3),
        "trayectoria_final_mm": round(float(res["trayectoria"][-1]), 3),
        "CTOD_peak_mm": round(float(res["ctod_mm"][i_pk]), 3) if np.isfinite(res["ctod_mm"][i_pk]) else np.nan,
        "CTOD_final_mm": round(float(res["ctod_mm"][ctod_ok[-1]]), 3) if len(ctod_ok) else np.nan,
        "CTOD_visible_hasta_s": round(float(res["tiempo_s"][ctod_ok[-1]]), 2) if len(ctod_ok) else np.nan,
        "delta_local_peak_mm": round(float(res["dloc_mm"][i_pk]), 3),
        "delta_local_final_mm": round(float(res["dloc_mm"][-1]), 3),
        "CMOD_inicial_mm": round(float(res["cmod_mm"][cmod_ok[0]]), 3) if len(cmod_ok) else np.nan,
        "CMOD_ultimo_visible_mm": round(float(res["cmod_mm"][cmod_ok[-1]]), 3) if len(cmod_ok) else np.nan,
        "CMOD_visible_hasta_s": round(float(res["tiempo_s"][cmod_ok[-1]]), 2) if len(cmod_ok) else np.nan,
    }
    return resumen


def a_h264(origen, destino):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(origen),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "22",
            "-movflags",
            "+faststart",
            str(destino),
        ],
        check=True,
    )


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    SERIES_DIR.mkdir(parents=True, exist_ok=True)
    MUESTRAS_DIR.mkdir(parents=True, exist_ok=True)

    mec = pd.read_csv(E3 / "resultados/trayectoria_12_probetas.csv", index_col=0)
    with tempfile.TemporaryDirectory() as carpeta:
        args = [(h, mec.loc[h, "grupo"], float(mec.loc[h, "delta_final_mm"]), carpeta) for h in mec.index]
        with ProcessPoolExecutor(max_workers=12) as pool:
            resumenes = list(pool.map(procesar_probeta, args))

        df_res = pd.DataFrame(resumenes)
        df_res.to_csv(RESPALDO / "abertura_12_probetas_resumen.csv", index=False)

        for h in mec.index:
            a_h264(Path(carpeta) / f"{h}_completo.mp4", SALIDA / f"{h.replace('_0', '_')}_abertura_y_desplazamiento.mp4")

        # comparativo 2x2 sincronizado por tiempo/desplazamiento
        caps = [cv2.VideoCapture(str(Path(carpeta) / f"{h}_malla.mp4")) for h in COMPARAR]
        ancho, alto = int(caps[0].get(3)), int(caps[0].get(4))
        comp_tmp = Path(carpeta) / "comparativo.mp4"
        out = cv2.VideoWriter(str(comp_tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2 * ancho, 2 * alto))
        ultimo = [np.zeros((alto, ancho, 3), np.uint8)] * 4
        while True:
            vivos = 0
            for k, cap in enumerate(caps):
                ok, fr = cap.read()
                if ok:
                    ultimo[k] = fr
                    vivos += 1
            if not vivos:
                break
            out.write(np.vstack([np.hstack(ultimo[:2]), np.hstack(ultimo[2:])]))
        for _ in range(50):
            out.write(np.vstack([np.hstack(ultimo[:2]), np.hstack(ultimo[2:])]))
        out.release()
        for cap in caps:
            cap.release()
        a_h264(comp_tmp, SALIDA / "Comparativo_4_grupos_abertura_y_desplazamiento.mp4")

    print(df_res.to_string(index=False))
    print("\nVideos y respaldo generados en:", SALIDA)
