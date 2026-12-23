"""Compara nuestro largo de grieta (línea central + camino más largo) con el método publicado de Li, Yin y Zhang
(Sensors 2023, ecuación 14: contar los píxeles del esqueleto sin rebabas) sobre las mismas manchas de grieta.

Dos pruebas:
  A. 25 grietas dibujadas de largo conocido (las mismas de la Entrega 3): error de cada método contra el largo real.
  B. Los 12 videos del ensayo: los dos métodos reciben, cuadro a cuadro, la misma mancha de grieta.
Uso: python repetir_contraste_li.py [directorio_de_salida]
Si no se indica otra ruta, escribe en resultados_contraste_li/.
"""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import medfilt

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI / "programa"))
RAIZ = AQUI
VIDEOS = RAIZ / "datos/videos"
MEC = RAIZ / "datos/entregas_anteriores/resultados_12_probetas.csv"
E3 = RAIZ / "datos/entregas_anteriores/trayectoria_12_probetas.csv"
SALIDA = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else RAIZ / "resultados_contraste_li"
V_MIN = 10.0                      # mm/min, velocidad del cabezal
UMBRALES_REBABA = (5, 10, 20)
S, ALTO, ANCHO, FILA0, X0 = 8, 260, 300, 200, 150
RECORRIDOS = {"Recta": [(0, 90)], "Diagonal a 45°": [(64, 64)], "De lado y después arriba": [(45, 12), (5, 60)],
              "Zigzag": [(-22, 25), (30, 22), (-28, 26), (18, 24)], "Curva": [(8, 20), (18, 18), (24, 12), (26, 4)]}


def girar(p, centro, grados):
    a = np.deg2rad(grados)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (p - centro) @ R.T + centro


def dibujar_grieta(tramos, abertura):
    """Igual que en el notebook de la Entrega 3: línea quebrada de largo conocido, abierta como bisagra."""
    pts = [np.array([X0, FILA0 + 70.0]), np.array([X0, FILA0], float)]
    for dx, dy in tramos:
        pts.append(pts[-1] + [dx, -dy])
    pts = np.array(pts)
    real = float(np.sqrt((np.diff(pts[1:], axis=0) ** 2).sum(1)).sum())
    bisagra = pts[-1] + [0, -15]
    izq, der = girar(pts, bisagra, +abertura / 2), girar(pts, bisagra, -abertura / 2)
    fila0 = int(round(0.5 * (izq[1, 1] + der[1, 1])))
    lienzo = np.zeros((ALTO * S, ANCHO * S), np.uint8)
    cv2.fillPoly(lienzo, [np.round(np.vstack([izq, der[::-1]]) * S).astype(np.int32)], 255)
    for borde in (izq, der):
        cv2.polylines(lienzo, [np.round(borde * S).astype(np.int32)], False, 255, 2 * S)
    return cv2.resize(lienzo, (ANCHO, ALTO), interpolation=cv2.INTER_AREA) > 127, real, fila0


def medir_mancha(grieta, fila0):
    """Las medidas de un cuadro, en píxeles: la nuestra y la publicada (tal cual y con nuestro esqueleto)."""
    from seguimiento_grieta import metodo_publicado_li2023 as li
    from seguimiento_grieta import trayectoria_grieta as tg
    m = tg.medidas_del_cuadro(grieta, fila0)
    r = dict(nuestro=m["trayectoria"], puntos=m["puntos"], esq_li=None)
    arriba, esq_nuestro = li.mancha_sobre_el_corte(grieta, fila0)
    for u in UMBRALES_REBABA:
        r[f"li_{u}"] = r[f"li_prep_{u}"] = 0.0
    if arriba is not None:
        for u in UMBRALES_REBABA:
            r[f"li_{u}"], esq = li.largo_li2023(arriba, u)
            r[f"li_prep_{u}"], _ = li.largo_li2023(None, u, esqueleto=esq_nuestro)
            if u == 10:
                r["esq_li"] = esq
    return r


def prueba_dibujada():
    casos, ejemplos = [], {}
    for nombre, tramos in RECORRIDOS.items():
        for abertura in (4, 12, 25, 35, 45):
            mancha, real, fila0 = dibujar_grieta(tramos, abertura)
            r = medir_mancha(mancha[:fila0 + 30], fila0)
            casos.append(dict(recorrido=nombre, abertura_grados=abertura, largo_real_px=round(real, 1),
                              **{k: round(100 * (v - real) / real, 1) for k, v in r.items() if k not in ("puntos", "esq_li")}))
            if abertura == 12:
                ejemplos[nombre] = dict(mancha=mancha[:fila0 + 1], puntos=r["puntos"], esq_li=r["esq_li"], real=real,
                                        nuestro=r["nuestro"], li=r["li_10"], fila0=fila0)
    return pd.DataFrame(casos), ejemplos


def un_video(arg):
    from seguimiento_grieta import trayectoria_grieta as tg
    from seguimiento_grieta import vision_grieta as vg
    cv2.setNumThreads(1)
    nombre, delta_final = arg
    ruta = str(VIDEOS / (nombre.replace("_", "") + ".avi"))
    cap = cv2.VideoCapture(ruta); ok, f0 = cap.read(); cap.release()
    cal = vg.calibrar(f0)
    ts, y_cab = vg.seguir_cabezal(ruta, cal)
    sinc = vg.sincronizar(ts, y_cab, delta_final)
    delta_t = sinc["delta"]; d0 = delta_t[0]
    n_fin = int(np.searchsorted(ts, sinc["t_fin"], side="right"))
    k0 = max(0, int(np.argmax(delta_t > 0)) - 1)
    claves = ["nuestro"] + [f"li_{u}" for u in UMBRALES_REBABA] + [f"li_prep_{u}" for u in UMBRALES_REBABA]
    serie = {k: [] for k in claves}
    deltas, ultimos = [], []
    for k, (t, fr) in enumerate(vg.leer_video(ruta)):
        if k < k0:
            continue
        if k >= n_fin:
            break
        baja_px = (delta_t[k] - d0) / cal["mm_px"]
        y_ab, roi, grieta, zona = vg.frentes_region(fr, cal, int(round(baja_px)), vg.UMBRALES)
        fila0 = cal["y_a0"] + baja_px - roi[2]
        r = medir_mancha(grieta if grieta is not None else np.zeros((2, 2), bool), fila0 if grieta is not None else 1)
        for c in claves:
            serie[c].append(r[c] * cal["mm_px"])
        deltas.append(delta_t[k])
        ultimos.append(dict(cuadro=fr, roi=roi, fila0=float(fila0), puntos=r["puntos"], esq_li=r["esq_li"],
                            nuestro=r["nuestro"] * cal["mm_px"], li=r["li_10"] * cal["mm_px"]))
        ultimos = ultimos[-10:]
    crudo = {c: np.array(v) for c, v in serie.items()}
    # mismo tratamiento para los dos métodos: mediana de 5 cuadros y, después, la grieta no retrocede
    suave = {c: np.maximum.accumulate(medfilt(v, 5)) for c, v in crudo.items()}
    foto = min(ultimos, key=lambda f: abs(f["nuestro"] - suave["nuestro"][-1]))
    return nombre, dict(delta=np.array(deltas), mm_px=cal["mm_px"], foto=foto, **suave)


def pendiente(x, y):
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 5 and np.ptp(x) > 0 else np.nan


def anova2(t, col):
    """ANOVA de dos factores (vapor × recocido), 3 probetas por casilla. Devuelve los tres valores p."""
    from scipy.stats import f as F
    y = {g: t[t.grupo == g][col].to_numpy(float) for g in ("B", "TQ", "TT", "TTQ")}
    n = 3; gm = np.mean([v.mean() for v in y.values()])
    m = {g: v.mean() for g, v in y.items()}
    sin_v, con_v = (m["B"] + m["TT"]) / 2, (m["TQ"] + m["TTQ"]) / 2
    sin_r, con_r = (m["B"] + m["TQ"]) / 2, (m["TT"] + m["TTQ"]) / 2
    ss_v = 2 * n * ((sin_v - gm) ** 2 + (con_v - gm) ** 2)
    ss_r = 2 * n * ((sin_r - gm) ** 2 + (con_r - gm) ** 2)
    ss_c = n * sum((mm - gm) ** 2 for mm in m.values())
    ss_e = sum(((v - v.mean()) ** 2).sum() for v in y.values())
    ms_e = ss_e / 8
    return {k: float(F.sf(s / ms_e, 1, 8)) for k, s in (("vapor", ss_v), ("recocido", ss_r), ("interaccion", ss_c - ss_v - ss_r))}


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    prueba, ejemplos = prueba_dibujada()
    prueba.to_csv(SALIDA / "prueba_grietas_dibujadas_dos_metodos.csv", index=False)
    pd.set_option("display.width", 250)
    print(prueba.to_string(index=False))
    cols = [c for c in prueba.columns if c.startswith(("nuestro", "li"))]
    print("\nError absoluto medio (%):", prueba[cols].abs().mean().round(1).to_dict())
    print("Error absoluto máximo (%):", prueba[cols].abs().max().round(1).to_dict())
    print("Error medio con signo (%):", prueba[cols].mean().round(1).to_dict())

    mec = pd.read_csv(MEC).set_index("probeta")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=12) as grupo:
        res = dict(grupo.map(un_video, [(h, mec.loc[h, "delta_final_mm"]) for h in mec.index]))
    print(f"\n12 videos medidos en {time.time() - t0:.0f} s")
    e3 = pd.read_csv(E3).set_index("probeta")
    filas = []
    for h, r in res.items():
        minutos = r["delta"] / V_MIN; despues = minutos >= mec.loc[h, "delta_peak_mm"] / V_MIN
        f = dict(probeta=h, grupo=mec.loc[h, "grupo"], entregado_E3_mm=e3.loc[h, "trayectoria_mm"])
        for c in [k for k in r if k.startswith(("nuestro", "li"))]:
            f[f"largo_{c}_mm"] = round(float(r[c][-1]), 4)
            f[f"tasa_{c}_mm_min"] = round(pendiente(minutos[despues], r[c][despues]), 4)
            f[f"energia_mm_{c}"] = round(mec.loc[h, "U_total_mJ"] / r[c][-1], 2)
        filas.append(f)
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "doce_probetas_dos_metodos.csv", index=False)
    print("Diferencia máxima entre nuestro largo recalculado y el entregado en la Entrega 3 (mm):",
          round(float((t.largo_nuestro_mm - t.entregado_E3_mm).abs().max()), 4))
    print(t[["probeta", "grupo", "largo_nuestro_mm", "largo_li_10_mm", "largo_li_prep_10_mm", "tasa_nuestro_mm_min", "tasa_li_10_mm_min"]].to_string(index=False))
    an = []
    for medida in ("largo", "tasa", "energia_mm"):
        for c in ["nuestro"] + [f"li_{u}" for u in UMBRALES_REBABA] + [f"li_prep_{u}" for u in UMBRALES_REBABA]:
            col = f"{medida}_{c}" + {"largo": "_mm", "tasa": "_mm_min", "energia_mm": ""}[medida]
            an.append(dict(medida=medida, metodo=c, **{k: round(v, 4) for k, v in anova2(t, col).items()},
                           **{g: round(t[t.grupo == g][col].mean(), 3) for g in ("B", "TQ", "TT", "TTQ")},
                           **{g + "_s": round(t[t.grupo == g][col].std(ddof=1), 3) for g in ("B", "TQ", "TT", "TTQ")}))
    an = pd.DataFrame(an)
    an.to_csv(SALIDA / "anova_dos_factores_dos_metodos.csv", index=False)
    print(an.to_string(index=False))
    curvas = {h: dict(delta_mm=r["delta"].round(4).tolist(), nuestro_mm=r["nuestro"].round(3).tolist(),
                      li2023_mm=r["li_10"].round(3).tolist()) for h, r in res.items()}
    (SALIDA / "curvas_dos_metodos.json").write_text(json.dumps(curvas), encoding="utf-8")
    pickle.dump(dict(ejemplos=ejemplos, fotos={h: dict(mm_px=r["mm_px"], **r["foto"]) for h, r in res.items()}),
                open(SALIDA / "para_figuras.pkl", "wb"))
