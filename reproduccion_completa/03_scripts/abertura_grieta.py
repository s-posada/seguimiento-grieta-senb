"""Medición de abertura de grieta (CTOD*, delta local y CMOD) sincronizada con tiempo y fuerza.

Extiende sin modificar a `vision_grieta.py` y `trayectoria_grieta.py` para extraer, cuadro a cuadro:
  1. Tiempo del ensayo t (s) = delta / (10/60) y fuerza de la máquina F(t) (N) interpolada desde
     `Ensayo de flexión_correcto.xls`.
  2. CTOD* (mm): abertura entre las dos caras de la grieta a la altura de la base inicial del corte
     (a0 = 10 mm desde el borde inferior), medida sobre la máscara segmentada mientras la cota
     permanece dentro del cuadro de video (y_a0 <= H - 4 px).
  3. delta_local (mm): abertura local perpendicular a la línea central de la grieta a una distancia
     fija detrás de la punta actual (por defecto d_local = 1,0 mm a lo largo de la trayectoria; si la
     trayectoria está entre 0,3 y 1,0 mm se mide en el punto medio).
  4. CMOD (mm): abertura horizontal en la boca inferior de la entalla (borde inferior de la probeta,
     y_inf - 4 px), medida únicamente mientras el borde inferior permanece dentro del cuadro de video
     (y_inf <= H - 4 px). Cuando sale del encuadre se registra NaN (nunca se extrapola).

No modifica ningún archivo de entregas previas.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import xlrd
from scipy.signal import medfilt

AQUI = Path(__file__).parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

import trayectoria_grieta as tg
import vision_grieta as vg

D_LOCAL_MM = 1.0          # distancia fija detrás de la punta de grieta para delta_local (mm)
MARGEN_BORDE_PX = 4       # margen mínimo al borde inferior del cuadro para dar la cota por visible


def cargar_curva_xls(ruta_xls, nombre_hoja):
    """Lee (desplazamiento_mm, fuerza_N) de una probeta en `Ensayo de flexión_correcto.xls`."""
    wb = xlrd.open_workbook(str(ruta_xls))
    sh = wb.sheet_by_name(nombre_hoja)
    d, f = [], []
    for r in range(3, sh.nrows):
        v0, v1 = sh.cell_value(r, 0), sh.cell_value(r, 1)
        if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
            d.append(float(v0))
            f.append(float(v1))
    d_arr = np.asarray(d, float)
    f_arr = np.asarray(f, float)
    # asegurar orden monotónico en d para np.interp (al inicio hay puntos repetidos en 0.0)
    orden = np.argsort(d_arr, kind="mergesort")
    return d_arr[orden], f_arr[orden]


def _ancho_en_fila(mascara, fila, semi_banda=2):
    """Mediana del ancho horizontal (en píxeles) y extremos (x_izq, x_der) de una máscara en torno a `fila`."""
    h, w = mascara.shape
    y0 = int(round(fila))
    y1, y2 = max(0, y0 - semi_banda), min(h - 1, y0 + semi_banda)
    if y1 > y2:
        return None
    izqs, ders = [], []
    for y in range(y1, y2 + 1):
        xs = np.nonzero(mascara[y])[0]
        if len(xs):
            izqs.append(float(xs[0]))
            ders.append(float(xs[-1]))
    if not izqs:
        return None
    xi = float(np.median(izqs))
    xd = float(np.median(ders))
    return xi, xd, max(0.0, xd - xi)


def medir_cmod_cuadro(fr, cal, baja_px, umbrales=vg.UMBRALES):
    """Mide CMOD (en píxeles y extremos en coordenadas del cuadro) en la boca inferior de la entalla.

    Se mide a 18 px (~1,0 mm) sobre el borde inferior de la probeta para evitar que el fondo rojo inferior
    se una con la muesca al curvarse la barra, y exige píxeles de PLA sólido a ambos lados de la boca.
    Devuelve (visible, ancho_px, (x_izq, y_ref), (x_der, y_ref)).
    Si la boca ya salió del cuadro o el borde se fusionó con el fondo, devuelve (False, np.nan, None, None).
    """
    h, w = fr.shape[:2]
    y_ref = int(round(cal["y_inf"] + baja_px)) - 18
    if y_ref > h - 6 or y_ref < 6:
        return False, float("nan"), None, None
    y1, y2 = max(0, y_ref - 2), min(h, y_ref + 3)
    x1 = max(0, cal["x_m"] - 140)
    x2 = min(w, cal["x_m"] + 140)
    if y2 - y1 < 2 or x2 - x1 < 20:
        return False, float("nan"), None, None
    f = fr[y1:y2, x1:x2].astype(float)
    Bz, G, R = f[..., 0], f[..., 1], f[..., 2]
    Gr = (Bz + G + R) / 3.0
    rojo = ((R - G) > umbrales["rojo_rg"]) & (Bz < umbrales["rojo_b"])
    abierto = (rojo | (Gr < umbrales["oscuro"])).astype(np.uint8)
    n, et = cv2.connectedComponents(abierto, connectivity=8)
    xm_loc = cal["x_m"] - x1
    xs0 = slice(max(0, xm_loc - 30), min(abierto.shape[1], xm_loc + 31))
    ids = np.unique(et[:, xs0])
    ids = ids[ids > 0]
    if len(ids) == 0:
        return False, float("nan"), None, None
    mejor_id, mejor_dist = None, 1e9
    for cid in ids:
        xs = np.nonzero(et == cid)[1]
        # rechazar componentes que tocan el borde izquierdo o derecho de la ventana (fondo fusionado)
        if xs.min() <= 1 or xs.max() >= abierto.shape[1] - 2:
            continue
        dist = abs(float(np.median(xs)) - xm_loc)
        if dist < mejor_dist:
            mejor_dist, mejor_id = dist, cid
    if mejor_id is None:
        return False, float("nan"), None, None
    comp = (et == mejor_id)
    res = _ancho_en_fila(comp, (y2 - y1) // 2, semi_banda=2)
    if res is None:
        return False, float("nan"), None, None
    xi, xd, ancho = res
    return True, ancho, (x1 + xi, float(y_ref)), (x1 + xd, float(y_ref))


def medir_ctod_estrella_cuadro(grieta, roi, cal, baja_px, alto_cuadro):
    """Mide CTOD* a la altura de la base inicial del corte (a0 = 10 mm) sobre la máscara de la grieta.

    Devuelve (visible, ancho_px, (x_izq, y_a0), (x_der, y_a0)) en coordenadas del cuadro.
    """
    y_a0_c = cal["y_a0"] + baja_px
    if y_a0_c > alto_cuadro - MARGEN_BORDE_PX:
        return False, float("nan"), None, None
    if grieta is None:
        return True, 0.0, (float(cal["x_m"]), float(y_a0_c)), (float(cal["x_m"]), float(y_a0_c))
    rx1, rx2, ry1, ry2 = roi
    fila_loc = y_a0_c - ry1
    if fila_loc < 0 or fila_loc >= grieta.shape[0]:
        return True, 0.0, (float(cal["x_m"]), float(y_a0_c)), (float(cal["x_m"]), float(y_a0_c))
    res = _ancho_en_fila(grieta, fila_loc, semi_banda=2)
    if res is None:
        return True, 0.0, (float(cal["x_m"]), float(y_a0_c)), (float(cal["x_m"]), float(y_a0_c))
    xi, xd, ancho = res
    return True, ancho, (rx1 + xi, float(y_a0_c)), (rx1 + xd, float(y_a0_c))


def medir_delta_local_cuadro(grieta, roi, puntos_roi, mm_px, d_local_mm=D_LOCAL_MM):
    """Mide la abertura local perpendicular a la trayectoria a `d_local_mm` detrás de la punta de grieta.

    Si la trayectoria es menor que 0,3 mm, devuelve 0,0. Si está entre 0,3 y `d_local_mm`, mide en el punto
    medio de la trayectoria. Devuelve (ancho_px, p_izq_cuadro, p_der_cuadro, p_centro_cuadro).
    """
    if grieta is None or puntos_roi is None or len(puntos_roi) < 2:
        return 0.0, None, None, None
    pts = np.asarray(puntos_roi, float)
    segs = np.sqrt((np.diff(pts, axis=0) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(segs)])
    largo_px = float(s[-1])
    largo_mm = largo_px * mm_px
    if largo_mm < 0.30:
        return 0.0, None, None, None
    d_objetivo_px = (d_local_mm / mm_px) if largo_mm >= d_local_mm else (0.5 * largo_px)
    s_obj = max(0.0, largo_px - d_objetivo_px)

    # interpolar posición y tangente local en s_obj
    idx = int(np.searchsorted(s, s_obj, side="right")) - 1
    idx = max(0, min(len(pts) - 2, idx))
    frac = (s_obj - s[idx]) / max(1e-9, s[idx + 1] - s[idx])
    p_loc = pts[idx] + frac * (pts[idx + 1] - pts[idx])

    # tangente suavizada usando puntos a ±1 paso
    i0 = max(0, idx - 1)
    i1 = min(len(pts) - 1, idx + 2)
    tang = pts[i1] - pts[i0]
    norma = float(np.hypot(tang[0], tang[1]))
    if norma < 1e-6:
        tang = np.array([0.0, -1.0])
    else:
        tang = tang / norma
    # vector normal perpendicular a la trayectoria
    n_vec = np.array([-tang[1], tang[0]])

    h, w = grieta.shape

    def caminar(signo):
        paso = 0.5
        t_cur = 0.0
        ultimo_dentro = p_loc.copy()
        fuera_seguidos = 0
        for _ in range(300):
            t_cur += paso
            q = p_loc + signo * t_cur * n_vec
            xq, yq = int(round(q[0])), int(round(q[1]))
            if xq < 0 or xq >= w or yq < 0 or yq >= h:
                break
            if grieta[yq, xq]:
                ultimo_dentro = q
                fuera_seguidos = 0
            else:
                fuera_seguidos += 1
                if fuera_seguidos >= 2:
                    break
        return ultimo_dentro

    p1 = caminar(-1.0)
    p2 = caminar(+1.0)
    ancho_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    rx1, _, ry1, _ = roi
    off = np.array([rx1, ry1], float)
    return ancho_px, tuple(p1 + off), tuple(p2 + off), tuple(p_loc + off)


def _suavizar_con_nan(arr, k=5):
    """Aplica filtro de mediana solo en el tramo válido (sin NaN), conservando los NaN."""
    a = np.asarray(arr, float).copy()
    valid = np.isfinite(a)
    if valid.sum() >= k:
        a[valid] = medfilt(a[valid], kernel_size=k)
    return a


def medir_abertura_video(ruta_video, ruta_xls, nombre_hoja, delta_final, d_local_mm=D_LOCAL_MM):
    """Mide trayectoria, aberturas (CTOD*, delta_local, CMOD), tiempo y fuerza cuadro a cuadro."""
    ruta_video = str(ruta_video)
    d_xls, f_xls = cargar_curva_xls(ruta_xls, nombre_hoja)
    r = tg.medir_trayectoria_video(ruta_video, delta_final)
    cal = r["cal"]
    mm_px = cal["mm_px"]
    d0 = r["delta"][0]
    n = len(r["delta"])

    t_ensayo = r["delta"] / vg.V_MM_S
    fuerza_N = np.interp(r["delta"], d_xls, f_xls)

    ctod_crudo, dloc_crudo, cmod_crudo = [], [], []
    ctod_vis, cmod_vis = [], []
    ctod_segs, dloc_segs, cmod_segs = [], [], []
    puntas_xy = []

    i = 0
    for t_vid, fr in vg.leer_video(ruta_video):
        if i >= n:
            break
        if t_vid < r["t"][0] - 1e-6:
            continue
        baja_px = (r["delta"][i] - d0) / mm_px
        y_ab, roi, grieta, zona = vg.frentes_region(fr, cal, int(round(baja_px)))
        pts_roi = None
        punta_c = None
        if grieta is not None:
            fila0 = cal["y_a0"] + baja_px - roi[2]
            m = tg.medidas_del_cuadro(grieta, fila0)
            if m["puntos"] is not None:
                pts_roi = m["puntos"]
                punta_c = (float(pts_roi[-1][0] + roi[0]), float(pts_roi[-1][1] + roi[2]))

        v_ctod, w_ctod, c1, c2 = medir_ctod_estrella_cuadro(grieta, roi, cal, baja_px, fr.shape[0])
        w_dloc, l1, l2, lc = medir_delta_local_cuadro(grieta, roi, pts_roi, mm_px, d_local_mm=d_local_mm)
        v_cmod, w_cmod, m1, m2 = medir_cmod_cuadro(fr, cal, baja_px)

        ctod_vis.append(v_ctod)
        cmod_vis.append(v_cmod)
        ctod_crudo.append(w_ctod * mm_px if v_ctod else float("nan"))
        dloc_crudo.append(w_dloc * mm_px)
        cmod_crudo.append(w_cmod * mm_px if v_cmod else float("nan"))
        ctod_segs.append((c1, c2) if (v_ctod and c1 is not None) else None)
        dloc_segs.append((l1, l2) if l1 is not None else None)
        cmod_segs.append((m1, m2) if (v_cmod and m1 is not None) else None)
        puntas_xy.append(punta_c)
        i += 1

    ctod_mm = _suavizar_con_nan(ctod_crudo, 5)
    dloc_mm = _suavizar_con_nan(dloc_crudo, 5)
    cmod_mm = _suavizar_con_nan(cmod_crudo, 5)

    return dict(
        r,
        tiempo_s=t_ensayo,
        fuerza_N=fuerza_N,
        d_xls=d_xls,
        f_xls=f_xls,
        t_xls=d_xls / vg.V_MM_S,
        ctod_mm=ctod_mm,
        dloc_mm=dloc_mm,
        cmod_mm=cmod_mm,
        ctod_vis=np.asarray(ctod_vis, bool),
        cmod_vis=np.asarray(cmod_vis, bool),
        ctod_segs=ctod_segs,
        dloc_segs=dloc_segs,
        cmod_segs=cmod_segs,
        puntas_xy=puntas_xy,
        d_local_mm=d_local_mm,
    )


if __name__ == "__main__":
    import pandas as pd
    raiz = AQUI.parent
    e3 = raiz / "entregables/2026-11-25_Entrega3"
    xls = raiz / "segundo ensayo/ensayo flexión correcto/Ensayo de flexión_correcto.xls"
    mec = pd.read_csv(e3 / "resultados/trayectoria_12_probetas.csv", index_col=0)
    for h in ["B_002", "TQ_001", "TT_001", "TTQ_001"]:
        ruta = e3 / "datos/videos" / (h.replace("_", "") + ".avi")
        res = medir_abertura_video(ruta, xls, h, mec.loc[h, "delta_final_mm"])
        i_pk = int(np.argmax(res["fuerza_N"]))
        cmod_ok = np.where(res["cmod_vis"])[0]
        ctod_ok = np.where(res["ctod_vis"])[0]
        print(
            f"{h:7s} | n={len(res['tiempo_s']):3d} | t_fin={res['tiempo_s'][-1]:5.1f}s | "
            f"Pmax={res['fuerza_N'][i_pk]:5.1f}N @ t={res['tiempo_s'][i_pk]:4.1f}s | "
            f"CTOD* pk={res['ctod_mm'][i_pk]:.2f}, fin={res['ctod_mm'][ctod_ok[-1]]:.2f}mm (vis {len(ctod_ok)}/{len(res['tiempo_s'])}) | "
            f"dloc pk={res['dloc_mm'][i_pk]:.2f}, fin={res['dloc_mm'][-1]:.2f}mm | "
            f"CMOD vis hasta t={res['tiempo_s'][cmod_ok[-1]]:4.1f}s (d={res['delta'][cmod_ok[-1]]:.2f}mm, {res['cmod_mm'][cmod_ok[-1]]:.2f}mm)"
        )
