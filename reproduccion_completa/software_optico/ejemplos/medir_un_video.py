"""Mide el largo de la grieta en un video de ensayo y guarda una tabla y una imagen de revisión.

Uso:
    python ejemplos/medir_un_video.py RUTA_DEL_VIDEO BAJADA_FINAL_MM [CARPETA_DE_SALIDA]

BAJADA_FINAL_MM es cuánto bajó el cabezal de la máquina al terminar el ensayo, en mm. Ese valor sale del
archivo de la máquina de ensayo y sirve para unir el reloj del video con el del ensayo.

Salidas, con el nombre del video:
    <video>_largo_de_grieta.csv   una fila por cuadro: tiempo, bajada del cabezal y las medidas en mm
    <video>_cuadro_final.png      el último cuadro ampliado, con el contorno de la grieta (verde), la línea
                                  central (amarillo), sus puntos (magenta) y una barra de 5 mm
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seguimiento_grieta import medir_trayectoria_video

MEDIDAS = ("vertical", "trayectoria", "trayectoria_puentes", "filas", "borde_izq", "borde_der", "bordes")


def dibujar(r, zoom=3):
    """Último cuadro ampliado, para comprobar que la línea central sigue la grieta."""
    im, cal = r["imagenes"][1.0], r["cal"]
    fr = im["cuadro"]
    x1, x2, y1, y2 = im["roi"]
    ya0 = int(round(im["fila_a0"]))
    yb = min(fr.shape[0], ya0 + 25)
    rec = cv2.resize(fr[y1:yb, x1:x2], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    T = lambda x, y: (int(round((x - x1 + 0.5) * zoom)), int(round((y - y1 + 0.5) * zoom)))
    if im["grieta"] is not None:
        g = cv2.resize(im["grieta"].astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rec, cs, -1, (0, 255, 0), 1)
    cv2.line(rec, T(x1, ya0), T(x2, ya0), (255, 255, 255), 1, cv2.LINE_AA)             # fila del corte inicial
    if im["puntos"] is not None:
        pts = [T(*p) for p in im["puntos"]]
        cv2.polylines(rec, [np.array(pts, np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(rec, p, 3, (255, 0, 255), -1, cv2.LINE_AA)
    L = int(round(5.0 / cal["mm_px"] * zoom))                                          # barra de escala de 5 mm
    cv2.line(rec, (15, rec.shape[0] - 15), (15 + L, rec.shape[0] - 15), (255, 255, 255), 3)
    cv2.putText(rec, "5 mm", (15, rec.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for i, txt in enumerate([f"altura {im['vertical']:.2f} mm", f"linea central {im['trayectoria']:.2f} mm"]):
        cv2.putText(rec, txt, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(rec, txt, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return rec


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    video, bajada_final = Path(sys.argv[1]), float(sys.argv[2].replace(",", "."))
    salida = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("resultados")
    if not video.is_file():
        sys.exit(f"No encuentro el video {video}")
    salida.mkdir(parents=True, exist_ok=True)
    r = medir_trayectoria_video(video, bajada_final)
    tabla = pd.DataFrame({"tiempo_s": r["t"], "bajada_cabezal_mm": r["delta"],
                          **{m + "_mm": r[m] for m in MEDIDAS},
                          "punta_x_mm": r["punta_x"], "punta_y_mm": r["punta_y"]}).round(4)
    tabla.to_csv(salida / f"{video.stem}_largo_de_grieta.csv", index=False)
    cv2.imwrite(str(salida / f"{video.stem}_cuadro_final.png"), dibujar(r))
    print(f"Escala {r['cal']['mm_px']:.4f} mm por píxel, {len(tabla)} cuadros medidos")
    print(f"Largo final por la línea central {r['trayectoria'][-1]:.2f} mm, altura {r['vertical'][-1]:.2f} mm")
    print(f"Tabla e imagen guardadas en {salida.resolve()}")


if __name__ == "__main__":
    main()
