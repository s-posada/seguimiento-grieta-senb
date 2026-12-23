"""Reproducción de Reproduccion_Entrega5.ipynb en una copia de trabajo."""

from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from IPython.display import display

parser = ArgumentParser(description=__doc__)
parser.add_argument("--salida", type=Path, help="Directorio nuevo para la copia y sus resultados.")
args = parser.parse_args()
origin = Path(__file__).resolve().parent
work = (args.salida.resolve() if args.salida else
        Path(tempfile.mkdtemp(prefix="senb-reproduccion-")) / "resultados")
if work.is_relative_to(origin) or work.exists():
    parser.error("--salida debe ser un directorio nuevo fuera de la carpeta de origen.")
shutil.copytree(origin, work, ignore=shutil.ignore_patterns("pdf_anteriores", "Para_presentar", "__pycache__"))
os.chdir(work)
os.environ.setdefault("MPLBACKEND", "Agg")
print(f"Carpeta de trabajo: {work}", flush=True)




# %% [markdown]
#  Cifras y figuras del artículo
#
# **Efecto del recocido y del vapor de diclorometano en la fractura de probetas SENB de PLA impreso, con el avance de la grieta medido en video**
#
# Sebastián Posada y Yenny Sánchez · Mecánica de Materiales, Universidad de Concepción · 9 de diciembre de 2026
#
# Este notebook respalda el artículo de la Entrega 5. Parte del archivo de la máquina de ensayos y de los 12 videos, vuelve a calcular los indicadores mecánicos y ópticos y dibuja las figuras principales. Los contrastes históricos y de literatura usan sus tablas archivadas. Así se puede comprobar de dónde sale cada número.
#
# Todo lo que lee está en la carpeta `datos`, al lado de este notebook. Lo que produce queda en `resultados` (tablas) y en `figuras`. El programa que mide la grieta en el video está en la carpeta `programa`.
#
# **Palabras que se repiten**
#
# | Palabra o símbolo | Qué es | Unidad |
# |---|---|---|
# | Probeta SENB | Probeta de flexión en tres puntos con una entalla en un borde | — |
# | Corte inicial, $a_0$ | La entalla impresa de 9 mm más 1 mm hecho con hoja. Llega a 10 mm del borde | mm |
# | Ligamento | El plástico sano que queda sobre el corte inicial, 10 mm por 10 mm | mm² |
# | Bajada del cabezal, δ | Cuánto ha bajado la pieza de la máquina que empuja la probeta | mm |
# | Peak, $P_{máx}$ | La fuerza más alta de la curva de la máquina | N |
# | Carga $P_Q$ | La carga que la norma ASTM D5045-14 usa para calcular la tenacidad. Se lee donde la curva deja de ser recta | N |
# | Tenacidad condicional, $K$ | Qué tan concentrado está el esfuerzo en la punta de la grieta. Es condicional porque no cumple todos los requisitos de la norma | MPa·√m |
# | Energía | Área bajo la curva de fuerza contra bajada del cabezal | mJ |
# | Largo de grieta | Largo del camino que sigue la grieta desde el corte inicial hasta su punta, medido por su línea central | mm |
# | Tasa de crecimiento | Cuántos milímetros crece la grieta por cada minuto de ensayo | mm/min |
# | Zona blanqueada | Parte de la probeta que se ve blanca delante de la grieta | mm² |
# | Valor p | Probabilidad, bajo la hipótesis nula del modelo, de un estadístico tan extremo como el observado o más. Se usa como evidencia exploratoria. | — |

# %% [markdown]
# # 1. Librerías, datos y colores

# %%
from pathlib import Path
import sys, json, os, time, glob
import numpy as np                       # vectores y cálculos
import pandas as pd                      # tablas
import xlrd                              # leer el Excel antiguo (.xls) que exporta la máquina
import cv2                               # OpenCV, lectura de video y tratamiento de imágenes
import matplotlib.pyplot as plt          # gráficos
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
from scipy import stats                  # pruebas estadísticas
from skimage.morphology import skeletonize           # adelgaza una mancha hasta dejar su línea central
from concurrent.futures import ThreadPoolExecutor    # medir varios videos a la vez
from PIL import Image                    # recortar las fotos del tratamiento

sys.path.insert(0, "programa")           # el programa de medición está en la carpeta programa
from seguimiento_grieta import trayectoria_grieta as tg, vision_grieta as vg

DATOS, SALIDA, FIG = Path("datos"), Path("resultados"), Path("figuras")
SALIDA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
XLS = DATOS / "Ensayo de flexión_correcto.xls"
VIDEOS = DATOS / "videos"
NUCLEOS = max(2, (os.cpu_count() or 4) // 2)
cv2.setNumThreads(1)

# Colores del Manual de normas gráficas de la Universidad de Concepción, página 15
AZUL, AMARILLO, GRIS, TINTA = "#223c6a", "#e69b0a", "#a0a0a0", "#1b1b1b"
AZUL_CLARO, AMARILLO_CLARO = "#909db4", "#f2cd84"
GRUPOS = ["B", "TQ", "TT", "TTQ"]
NOMBRE = {"B": "Blanco (B)", "TQ": "Químico (TQ)", "TT": "Térmico (TT)", "TTQ": "Combinado (TTQ)"}
CORTO = {"B": "Blanco", "TQ": "Químico", "TT": "Térmico", "TTQ": "Combinado"}
# azul = sin recocido, amarillo = con recocido; trazo continuo y relleno pleno = sin vapor, discontinuo y claro = con vapor
COLOR = {"B": AZUL, "TQ": AZUL, "TT": AMARILLO, "TTQ": AMARILLO}
CLARO = {"B": AZUL, "TQ": AZUL_CLARO, "TT": AMARILLO, "TTQ": AMARILLO_CLARO}
TRAZO = {"B": "-", "TQ": "--", "TT": "-", "TTQ": "--"}
RAYA = {"B": None, "TQ": "////", "TT": None, "TTQ": "////"}
RELLENO = {"B": AZUL, "TQ": "white", "TT": AMARILLO, "TTQ": "white"}

plt.rcParams.update({"figure.dpi": 110, "font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
                     "hatch.linewidth": 0.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
COMA = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
V_MIN = 10.0                             # velocidad del cabezal programada en la máquina, mm/min


def c(x, nd=2):
    """Número con coma decimal."""
    return f"{x:.{nd}f}".replace(".", ",")


def pm(serie, nd=2):
    """Promedio ± desviación estándar de las probetas de un grupo."""
    return f"{c(serie.mean(), nd)} ± {c(serie.std(ddof=1), nd)}"


def pv(p):
    """Valor p escrito como en el artículo."""
    return "< 0,001" if p < 0.001 else "= " + c(p, 3)


def mostrar(tabla, nd=2):
    """Muestra una tabla con coma decimal. No cambia los datos, solo cómo se ven."""
    return tabla.map(lambda v: c(v, nd) if isinstance(v, float) else v)


def guardar(fig, nombre):
    fig.savefig(FIG / (nombre + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (nombre + ".png"), dpi=200, bbox_inches="tight")


def barra(ax, x, g, valor, error=None, ancho=0.62, **kw):
    """Una barra con el estilo del grupo."""
    ax.bar(x, valor, ancho, color=CLARO[g], edgecolor=COLOR[g], hatch=RAYA[g], lw=1.0, **kw)
    if error is not None:
        ax.errorbar(x, valor + kw.get("bottom", 0), yerr=error, color=TINTA, capsize=3, lw=1.0)


def punto(ax, x, y, g, ms=5, **kw):
    """Un punto con el estilo del grupo. Lleno = sin vapor, vacío = con vapor."""
    ax.plot(x, y, "o", color=COLOR[g], mfc=RELLENO[g], mew=1.2, ms=ms, **kw)


C = {}                                   # aquí se van guardando las cifras que usa el texto del artículo
print("Videos encontrados en datos/videos =", len(list(VIDEOS.glob("*.avi"))))
print("Archivo de la máquina encontrado =", "sí" if XLS.exists() else "no")

# %% [markdown]
# # 2. La curva de la máquina
#
# El Excel de la máquina trae una hoja por probeta. La primera columna es la bajada del cabezal en milímetros y la segunda la fuerza en newton. De cada curva salen estos valores.
#
# - **Peak.** La fuerza más alta de la curva. La norma ASTM D5045-14 la llama carga máxima, $P_{máx}$ (numeral 9.1.1).
# - **Carga $P_Q$.** La norma traza una recta con 5 % más de flexibilidad que el tramo recto inicial de la curva y lee la carga donde esa recta corta la curva (numeral 9.1.1 y su figura 5). Aquí el tramo recto se ajusta entre tres ventanas pre-máximo de 20–50, 25–55 y 30–60 % del máximo. Se conserva la de mayor pendiente.
# - **Estimación de intensidad de esfuerzos.** $K = \dfrac{P}{B\sqrt{W}}\,f(a_0/W)$, del anexo A1.4.3 de la norma. $f$ es el factor de forma de la probeta SENB.
# - **Energía.** Área bajo la curva por la regla del trapecio. Como 1 N × 1 mm = 1 mJ, sale directo en milijoules. Se separa en la parte anterior y la posterior al peak.
# - **Energía por área del ligamento.** La energía total dividida por 100 mm², en kJ/m². Es una definición de este trabajo y no el $G_{IC}$ de la norma.

# %%
B_MM, W_MM, A0_MM, S_MM = 10.0, 20.0, 10.0, 80.0          # medidas de diseño de la probeta, mm
A_LIG = B_MM * (W_MM - A0_MM)                              # área del ligamento, mm²


def factor_de_forma(x):
    """f(a/W) de la probeta SENB, ASTM D5045-14, anexo A1.4.3."""
    return 6 * np.sqrt(x) * (1.99 - x * (1 - x) * (2.15 - 3.93 * x + 2.7 * x ** 2)) / ((1 + 2 * x) * (1 - x) ** 1.5)


f_05 = factor_de_forma(A0_MM / W_MM)
K_POR_N = f_05 / ((B_MM / 1000) * np.sqrt(W_MM / 1000)) / 1e6          # MPa·√m por cada newton de carga
print("Área del ligamento, B × (W − a0) = " + c(A_LIG, 0) + " mm²")
print("Fracción del alto que ocupa el corte inicial, a0/W = " + c(A0_MM / W_MM))
print("Factor de forma f(a0/W) de la norma = " + c(f_05))
print("Intensidad de esfuerzos estimada por cada newton de carga = " + c(K_POR_N, 6) + " MPa·√m")


def area_trapecio(F, d):
    """Suma de trapecios. F en N y d en mm, resultado en mJ."""
    return float(np.sum((F[:-1] + F[1:]) / 2 * (d[1:] - d[:-1])))


def carga_PQ(d, F):
    """Aproximación de P_Q inspirada en 9.1.1 y pendiente inicial en N/mm."""
    i = int(np.argmax(F)); dd, FF = d[: i + 1], F[: i + 1]
    mejor = None
    for lo, hi in [(0.2, 0.5), (0.25, 0.55), (0.3, 0.6)]:          # tramo recto inicial, como fracción del peak
        m = (FF > lo * F[i]) & (FF < hi * F[i])
        k, b = np.polyfit(dd[m], FF[m], 1)
        if mejor is None or k > mejor[0]:
            mejor = (k, b)
    k, b = mejor
    secante = (k / 1.05) * (dd + b / k)                           # recta con 5 % más de flexibilidad
    j = [x for x in np.where(FF <= secante)[0] if dd[x] > -b / k + 0.2]
    return (FF[j[0]] if j else F[i]), k


wb = xlrd.open_workbook(str(XLS))
curvas, filas = {}, []
for h in wb.sheet_names()[3:]:           # las tres primeras hojas son parámetros y resúmenes
    sh = wb.sheet_by_name(h)
    d = np.array([sh.cell_value(r, 0) for r in range(3, sh.nrows)], float)
    F = np.array([sh.cell_value(r, 1) for r in range(3, sh.nrows)], float)
    curvas[h] = (d, F)
    i = int(np.argmax(F)); U = area_trapecio(F, d); U_pre = area_trapecio(F[: i + 1], d[: i + 1])
    PQ, k = carga_PQ(d, F)
    g = h.split("_")[0]
    filas.append({"probeta": h, "grupo": g, "vapor": int(g in ("TQ", "TTQ")), "recocido": int(g in ("TT", "TTQ")),
                  "peak_N": F[i], "PQ_N": PQ, "peak_sobre_PQ": F[i] / PQ, "K_peak": F[i] * K_POR_N, "K_PQ": PQ * K_POR_N,
                  "pendiente_N_mm": k, "delta_peak_mm": d[i], "t_peak_s": d[i] / V_MIN * 60, "delta_final_mm": d[-1],
                  "U_pre_mJ": U_pre, "U_post_mJ": U - U_pre, "U_total_mJ": U, "U_area_kJ_m2": U / A_LIG,
                  "fuerza_final_pct": 100 * F[-1] / F[i], "puntos": len(d)})
mec = pd.DataFrame(filas).set_index("probeta")
mec = pd.concat([mec[mec.grupo == g] for g in GRUPOS])
print("Unidad de la columna de fuerza según el Excel =", wb.sheet_by_name("B_001").cell_value(2, 1))
print("Velocidad del cabezal que registró la máquina en las 12 probetas, mm/min =",
      sorted({wb.sheet_by_name("Resultados").cell_value(r, 11) for r in range(2, 14)}))
print("Distancia promedio entre dos puntos seguidos de la curva = " + c(np.mean([np.median(np.diff(d)) for d, F in curvas.values()]), 4) + " mm")
mostrar(mec[["grupo", "peak_N", "PQ_N", "peak_sobre_PQ", "K_peak", "K_PQ", "pendiente_N_mm", "delta_peak_mm", "delta_final_mm"]].rename(columns={
    "grupo": "Grupo", "peak_N": "Peak (N)", "PQ_N": "Carga P_Q (N)", "peak_sobre_PQ": "Peak dividido por P_Q",
    "K_peak": "Tenacidad condicional con el peak (MPa·√m)", "K_PQ": "Tenacidad condicional con P_Q (MPa·√m)",
    "pendiente_N_mm": "Pendiente inicial de la curva (N/mm)", "delta_peak_mm": "Bajada del cabezal en el peak (mm)",
    "delta_final_mm": "Bajada del cabezal al terminar (mm)"}))

# %%
mostrar(mec[["grupo", "U_pre_mJ", "U_post_mJ", "U_total_mJ", "U_area_kJ_m2", "t_peak_s", "fuerza_final_pct"]].rename(columns={
    "grupo": "Grupo", "U_pre_mJ": "Energía antes del peak (mJ)", "U_post_mJ": "Energía después del peak (mJ)",
    "U_total_mJ": "Energía total (mJ)", "U_area_kJ_m2": "Energía por área del ligamento (kJ/m²)",
    "t_peak_s": "Tiempo hasta el peak (s)", "fuerza_final_pct": "Fuerza al terminar, como % del peak"}))

# %% [markdown]
# Comprobación. Estos valores tienen que coincidir con los que entregamos el 18 de noviembre.

# %%
e2 = pd.read_csv(DATOS / "entregas_anteriores/resultados_12_probetas.csv").set_index("probeta").loc[mec.index]
for mio, antes, nombre in [("peak_N", "P_max_N", "peak (N)"), ("PQ_N", "P_Q_N", "carga P_Q (N)"), ("U_total_mJ", "U_total_mJ", "energía total (mJ)"),
                           ("U_pre_mJ", "U_pre_mJ", "energía antes del peak (mJ)")]:
    dif = (mec[mio] - e2[antes]).abs().max()
    assert dif < 0.001, nombre
    print("Diferencia más grande con lo entregado antes, " + nombre + " = " + c(dif, 5))

# %% [markdown]
# # 3. La grieta en los 12 videos
#
# El programa recorre cada video cuadro a cuadro. En cada cuadro marca la grieta abierta, que es la parte por la que se ve el fondo rojo o una hendidura oscura y que está unida al corte inicial. Después adelgaza esa mancha hasta su línea central, busca sobre ella el punto más lejano del corte inicial y suma los tramos rectos entre puntos puestos cada 5 píxeles. Esa suma es el largo de la grieta.
#
# El video se sincroniza con la máquina siguiendo el cabezal en la imagen. Con eso cada cuadro tiene su bajada del cabezal, y con la curva de la máquina, su fuerza.
#
# De cada probeta se calcula además lo siguiente.
#
# - **Largo uniendo aberturas.** El mismo largo, pero uniendo antes las aberturas separadas por menos de 9 píxeles, cerca de 0,5 mm.
# - **Tasa de crecimiento después del peak.** Pendiente de la recta de mínimos cuadrados del largo contra el tiempo, en mm/min.
# - **Energía por milímetro de grieta.** Energía total dividida por el largo final.
# - **Desvío lateral.** Distancia horizontal, sin signo, entre la punta final de la grieta y la columna de la entalla.
# - **Fuerza que queda con 1, 2 y 3 mm de grieta.** Fuerza del primer cuadro en que la grieta llega a ese largo, como porcentaje del peak.
# - **Zona blanqueada.** Área más clara que el PLA sano, pegada a la grieta, en el último cuadro del ensayo.

# %%
def medir(h):
    ruta = VIDEOS / (h.replace("_", "") + ".avi")
    r = tg.medir_trayectoria_video(ruta, mec.loc[h, "delta_final_mm"])
    z = vg.medir_video(ruta, mec.loc[h, "delta_final_mm"])
    return h, (r, float(z["area_blanca"][-1]))


t0 = time.time()
with ThreadPoolExecutor(max_workers=NUCLEOS) as hilos:
    res = dict(hilos.map(medir, mec.index))
print(f"Los 12 videos quedaron medidos en {time.time() - t0:.0f} segundos")
print("Cuadros medidos dentro del ensayo, sumando los 12 videos =", sum(len(r["delta"]) for r, z in res.values()))
print("Umbrales de color usados (niveles de 0 a 255) =", vg.UMBRALES)

# %%
def pendiente(x, y):
    """Pendiente de la recta de mínimos cuadrados. Con menos de 5 puntos no se ajusta."""
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 5 and np.ptp(x) > 0 else np.nan


def fuerza_al_llegar(largo, fuerza, meta):
    """Fuerza del primer cuadro en que la grieta llega a ese largo. Si nunca llega, no hay dato."""
    return float(fuerza[int(np.argmax(largo >= meta))]) if largo[-1] >= meta else np.nan


cuadros = {}
for h, (r, zona) in res.items():
    d, F = curvas[h]
    delta, largo, unida = r["delta"], r["trayectoria"], r["trayectoria_puentes"]
    fuerza = np.interp(delta, np.maximum.accumulate(d), F)          # fuerza de la máquina en la bajada de cada cuadro
    minutos = delta / V_MIN; t_peak = mec.loc[h, "delta_peak_mm"] / V_MIN
    k_peak = int(np.argmin(np.abs(delta - mec.loc[h, "delta_peak_mm"])))
    cuadros[h] = pd.DataFrame({"probeta": h, "grupo": mec.loc[h, "grupo"], "delta_mm": delta, "tiempo_min": minutos,
                               "largo_mm": largo, "largo_uniendo_mm": unida, "fuerza_N": fuerza})
    mec.loc[h, "mm_por_pixel"] = r["cal"]["mm_px"]
    mec.loc[h, "cuadros"] = len(delta)
    mec.loc[h, "largo_mm"] = largo[-1]
    mec.loc[h, "largo_uniendo_mm"] = unida[-1]
    mec.loc[h, "altura_mm"] = r["vertical"][-1]
    mec.loc[h, "largo_en_peak_mm"] = largo[k_peak]
    mec.loc[h, "desvio_mm"] = abs(r["camino_final"][-1][0])
    mec.loc[h, "tasa_mm_min"] = pendiente(minutos[minutos >= t_peak], largo[minutos >= t_peak])
    mec.loc[h, "tasa_antes_mm_min"] = pendiente(minutos[minutos <= t_peak], largo[minutos <= t_peak])
    mec.loc[h, "tasa_uniendo_mm_min"] = pendiente(minutos[minutos >= t_peak], unida[minutos >= t_peak])
    mec.loc[h, "energia_por_mm"] = mec.loc[h, "U_total_mJ"] / largo[-1]
    mec.loc[h, "energia_por_mm_uniendo"] = mec.loc[h, "U_total_mJ"] / unida[-1]
    for meta in (1, 2, 3):
        mec.loc[h, f"fuerza_{meta}mm_pct"] = 100 * fuerza_al_llegar(largo, fuerza, meta) / mec.loc[h, "peak_N"]
    mec.loc[h, "zona_blanca_mm2"] = zona
    saltos = np.diff(largo)
    mec.loc[h, "parte_en_saltos"] = saltos[saltos > 0.5].sum() / largo[-1] if largo[-1] > 0 else np.nan
mec["cuadros"] = mec["cuadros"].astype(int)
por_cuadro = pd.concat(cuadros.values(), ignore_index=True)
por_cuadro.round(4).to_csv(SALIDA / "medicion_por_cuadro.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
print("Un píxel mide entre " + c(mec.mm_por_pixel.min(), 4) + " y " + c(mec.mm_por_pixel.max(), 4) + " mm")
intervalos = np.concatenate([np.diff(r["t"]) for r, z in res.values()])
print("Intervalo entre cuadros guardados, del percentil 5 al 95 = " + c(np.percentile(intervalos, 5)) + " a " + c(np.percentile(intervalos, 95)) + " s")
mostrar(mec[["grupo", "largo_mm", "largo_uniendo_mm", "desvio_mm", "tasa_mm_min", "energia_por_mm", "zona_blanca_mm2", "fuerza_1mm_pct", "largo_en_peak_mm"]].rename(columns={
    "grupo": "Grupo", "largo_mm": "Largo final, grieta unida al corte (mm)", "largo_uniendo_mm": "Largo final uniendo aberturas (mm)",
    "desvio_mm": "Desvío lateral de la punta (mm)", "tasa_mm_min": "Tasa después del peak (mm/min)",
    "energia_por_mm": "Energía por mm de grieta (mJ/mm)", "zona_blanca_mm2": "Zona blanqueada al final (mm²)",
    "fuerza_1mm_pct": "Fuerza con 1 mm de grieta (% del peak)", "largo_en_peak_mm": "Largo en el cuadro del peak (mm)"}))

# %% [markdown]
# Comprobación. El largo, la tasa, el desvío, la zona blanqueada y la fuerza con 1 mm de grieta tienen que coincidir con lo entregado el 18 y el 25 de noviembre y el 2 de diciembre.

# %%
e3 = pd.read_csv(DATOS / "entregas_anteriores/trayectoria_12_probetas.csv").set_index("probeta").loc[mec.index]
e4 = pd.read_csv(DATOS / "entregas_anteriores/entrega4_12_probetas.csv", sep=";", decimal=",", encoding="utf-8-sig").set_index("probeta").loc[mec.index]
pruebas = [("largo_mm", e3["trayectoria_mm"], "largo final (mm)", 0.001), ("largo_uniendo_mm", e3["trayectoria_puentes_mm"], "largo uniendo aberturas (mm)", 0.001),
           ("tasa_mm_min", e3["tasa_despues_trayectoria"], "tasa después del peak (mm/min)", 0.001),
           ("desvio_mm", e3["punta_lado_mm"].abs(), "desvío lateral (mm)", 0.001), ("zona_blanca_mm2", e2["zona_blanca_mm2"], "zona blanqueada (mm²)", 0.001),
           ("fuerza_1mm_pct", e4["fuerza_1mm_pct"], "fuerza con 1 mm de grieta (%)", 0.01)]
for mio, antes, nombre, tol in pruebas:
    dif = (mec[mio] - antes).abs().max()
    assert dif < tol, nombre
    print("Diferencia más grande con lo entregado antes, " + nombre + " = " + c(dif, 5))

# %% [markdown]
# # 4. Resultados por grupo
#
# Cada casilla es el promedio ± la desviación estándar de las tres probetas del grupo. La desviación estándar se calcula dividiendo por $n - 1 = 2$.

# %%
COLS_MEC = {"peak_N": ("Peak (N)", 2), "K_peak": ("Tenacidad condicional con el peak (MPa·√m)", 2), "K_PQ": ("Tenacidad condicional con P_Q (MPa·√m)", 2),
            "peak_sobre_PQ": ("Peak dividido por P_Q", 2), "pendiente_N_mm": ("Pendiente inicial (N/mm)", 0),
            "delta_peak_mm": ("Bajada del cabezal en el peak (mm)", 2), "delta_final_mm": ("Bajada del cabezal al terminar (mm)", 2),
            "U_pre_mJ": ("Energía antes del peak (mJ)", 0), "U_post_mJ": ("Energía después del peak (mJ)", 0),
            "U_total_mJ": ("Energía total (mJ)", 0), "U_area_kJ_m2": ("Energía por área del ligamento (kJ/m²)", 1)}
COLS_GRI = {"largo_mm": ("Largo final, grieta unida al corte (mm)", 2), "largo_uniendo_mm": ("Largo final uniendo aberturas (mm)", 2),
            "desvio_mm": ("Desvío lateral de la punta (mm)", 1), "tasa_mm_min": ("Tasa después del peak (mm/min)", 1),
            "tasa_uniendo_mm_min": ("Tasa después del peak uniendo aberturas (mm/min)", 1),
            "energia_por_mm": ("Energía por mm de grieta (mJ/mm)", 0), "energia_por_mm_uniendo": ("Energía por mm uniendo aberturas (mJ/mm)", 0),
            "zona_blanca_mm2": ("Zona blanqueada al final (mm²)", 1), "fuerza_1mm_pct": ("Fuerza con 1 mm de grieta (% del peak)", 0),
            "fuerza_2mm_pct": ("Fuerza con 2 mm de grieta (% del peak)", 0), "fuerza_3mm_pct": ("Fuerza con 3 mm de grieta (% del peak)", 0)}


def por_grupo(cols):
    return pd.DataFrame({t: [pm(mec[mec.grupo == g][k], nd) for g in GRUPOS] for k, (t, nd) in cols.items()}, index=[NOMBRE[g] for g in GRUPOS]).T


tabla_mec, tabla_gri = por_grupo(COLS_MEC), por_grupo(COLS_GRI)
tabla_mec.to_csv(SALIDA / "tabla_mecanica_por_grupo.csv", sep=";", encoding="utf-8-sig")
tabla_gri.to_csv(SALIDA / "tabla_grieta_por_grupo.csv", sep=";", encoding="utf-8-sig")
mec.round(4).to_csv(SALIDA / "tabla_por_probeta.csv", sep=";", decimal=",", encoding="utf-8-sig")
tabla_mec

# %%
tabla_gri

# %%
def media(col, g):
    return mec[mec.grupo == g][col].mean()


def cambio(col, g, ref="B"):
    """Cambio del promedio de un grupo respecto de otro, en %."""
    return 100 * (media(col, g) / media(col, ref) - 1)


cambios = pd.DataFrame({t: [cambio(k, g) for g in GRUPOS[1:]] for k, t in [("peak_N", "Peak"), ("U_total_mJ", "Energía total"), ("U_post_mJ", "Energía después del peak"),
                                                                          ("delta_peak_mm", "Bajada en el peak"), ("tasa_mm_min", "Tasa después del peak"),
                                                                          ("zona_blanca_mm2", "Zona blanqueada"), ("largo_mm", "Largo final")]},
                       index=[NOMBRE[g] for g in GRUPOS[1:]]).T
cambios.round(1).to_csv(SALIDA / "cambio_respecto_del_blanco.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("Cambio del promedio de cada grupo respecto del blanco, en %")
mostrar(cambios, 1)

# %% [markdown]
# # 5. Análisis estadístico
#
# El diseño tiene dos factores, vapor sí o no y recocido sí o no, con tres probetas por casilla. El análisis principal es un análisis de varianza (ANOVA) de dos factores con interacción. Responde tres preguntas por separado. Si el vapor cambia el resultado, si el recocido lo cambia y si el efecto de uno depende del otro, que es la interacción.
#
# La cuenta está escrita abajo. El cuadrado medio de cada factor se divide por el cuadrado medio del error, que tiene 8 grados de libertad (12 probetas menos 4 casillas), y el valor p sale de la distribución F con 1 y 8 grados de libertad.

# %%
def anova2(tabla, col, bloque=None):
    """ANOVA de dos factores con interacción para un diseño balanceado. Con `bloque`, además descuenta ese bloque."""
    y = tabla[col]; gm = y.mean(); n = len(tabla) // 4
    cel = tabla.groupby(["vapor", "recocido"])[col].mean()
    mv, mh = tabla.groupby("vapor")[col].mean(), tabla.groupby("recocido")[col].mean()
    ss = {"vapor": 2 * n * ((mv - gm) ** 2).sum(), "recocido": 2 * n * ((mh - gm) ** 2).sum(),
          "interaccion": sum(n * (cel[(v, h)] - mv[v] - mh[h] + gm) ** 2 for v in (0, 1) for h in (0, 1))}
    sse = sum(((tabla[(tabla.vapor == v) & (tabla.recocido == h)][col] - cel[(v, h)]) ** 2).sum() for v in (0, 1) for h in (0, 1))
    gl = 4 * n - 4
    if bloque is not None:
        mb = tabla.groupby(bloque)[col].mean()
        ssb = 4 * ((mb - gm) ** 2).sum(); sse -= ssb; gl -= len(mb) - 1
        ss[bloque] = ssb
    out = {"p_" + k: float(stats.f.sf(s / (sse / gl), 1 if k != bloque else len(mb) - 1, gl)) for k, s in ss.items()}
    out["efecto_vapor"] = float(mv[1] - mv[0]); out["efecto_recocido"] = float(mh[1] - mh[0]); out["gl_error"] = gl
    return out


RESP = {"peak_N": "Peak (N)", "K_PQ": "Tenacidad condicional con P_Q (MPa·√m)", "pendiente_N_mm": "Pendiente inicial (N/mm)",
        "delta_peak_mm": "Bajada del cabezal en el peak (mm)", "U_pre_mJ": "Energía antes del peak (mJ)",
        "U_post_mJ": "Energía después del peak (mJ)", "U_total_mJ": "Energía total (mJ)",
        "tasa_mm_min": "Tasa después del peak (mm/min)", "tasa_uniendo_mm_min": "Tasa uniendo aberturas (mm/min)",
        "largo_mm": "Largo final (mm)", "largo_uniendo_mm": "Largo final uniendo aberturas (mm)",
        "zona_blanca_mm2": "Zona blanqueada (mm²)", "energia_por_mm": "Energía por mm de grieta (mJ/mm)",
        "energia_por_mm_uniendo": "Energía por mm uniendo aberturas (mJ/mm)", "desvio_mm": "Desvío lateral (mm)",
        "fuerza_1mm_pct": "Fuerza con 1 mm de grieta (% del peak)"}
A = {k: anova2(mec, k) for k in RESP}
anova = pd.DataFrame(A).T
anova.index = [RESP[k] for k in anova.index]
anova.to_csv(SALIDA / "anova_dos_factores.csv", sep=";", decimal=",", encoding="utf-8-sig")
vista = anova[["p_vapor", "p_recocido", "p_interaccion", "efecto_vapor", "efecto_recocido"]].rename(columns={
    "p_vapor": "Valor p del vapor", "p_recocido": "Valor p del recocido", "p_interaccion": "Valor p de la interacción",
    "efecto_vapor": "Con vapor menos sin vapor", "efecto_recocido": "Con recocido menos sin recocido"})
mostrar(vista, 3)

# %% [markdown]
# Comprobación con los valores p que ya estaban en el borrador del 2 de diciembre.

# %%
previo = pd.read_csv(DATOS / "entregas_anteriores/anova_dos_factores_articulo.csv", sep=";", decimal=",", index_col=0)
pares = {"peak_N": "P_max_N", "U_total_mJ": "U_total_mJ", "tasa_mm_min": "tasa_despues_trayectoria", "tasa_uniendo_mm_min": "tasa_despues_puentes",
         "largo_mm": "trayectoria_mm", "largo_uniendo_mm": "trayectoria_puentes_mm", "zona_blanca_mm2": "zona_blanca_mm2",
         "energia_por_mm": "energia_mm_trayectoria", "energia_por_mm_uniendo": "energia_mm_puentes", "desvio_mm": "desvio_mm"}
dif = max(abs(A[k]["p_" + f] - previo.loc[v, f]) for k, v in pares.items() for f in ("vapor", "recocido", "interaccion"))
assert dif < 5e-5, dif  # la tabla anterior se calculó desde CSV previamente redondeados
print("Diferencia más grande entre estos valores p y los del borrador anterior = " + f"{dif:.1e}")

# %% [markdown]
# Para comparar un grupo con otro usamos la prueba t de Welch, que no supone varianzas iguales. No lleva corrección por comparaciones múltiples, así que los valores p se interpretan como exploratorios, sin una categoría de tendencia.

# %%
def welch(col, g, ref="B"):
    return float(stats.ttest_ind(mec[mec.grupo == g][col], mec[mec.grupo == ref][col], equal_var=False).pvalue)


W_COLS = ["peak_N", "U_total_mJ", "delta_peak_mm", "tasa_mm_min", "largo_mm", "largo_uniendo_mm", "zona_blanca_mm2", "desvio_mm", "energia_por_mm"]
tabla_w = pd.DataFrame({"Químico contra blanco": [welch(k, "TQ") for k in W_COLS], "Térmico contra blanco": [welch(k, "TT") for k in W_COLS],
                        "Combinado contra blanco": [welch(k, "TTQ") for k in W_COLS], "Combinado contra térmico": [welch(k, "TTQ", "TT") for k in W_COLS]},
                       index=[RESP.get(k, k) for k in W_COLS])
tabla_w.to_csv(SALIDA / "welch_entre_grupos.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("Valor p de la prueba t de Welch entre dos grupos, n = 3 por grupo")
mostrar(tabla_w, 3)

# %% [markdown]
# Relación entre la energía total y las otras medidas, con las 12 probetas. El coeficiente r de Pearson vale 1 o −1 cuando dos medidas cambian juntas en línea recta y 0 cuando no tienen relación.

# %%
corr = {}
for k in ["peak_N", "tasa_mm_min", "zona_blanca_mm2", "delta_final_mm", "largo_mm"]:
    r_, p_ = stats.pearsonr(mec["U_total_mJ"], mec[k]); corr[k] = (float(r_), float(p_))
tabla_c = pd.DataFrame(corr, index=["r de Pearson con la energía total", "valor p"]).T
tabla_c.index = [RESP.get(k, "Bajada del cabezal al terminar (mm)") for k in tabla_c.index]
tabla_c.to_csv(SALIDA / "correlacion_con_la_energia.csv", sep=";", decimal=",", encoding="utf-8-sig")
s_tt, s_ttq = mec[mec.grupo == "TT"].U_total_mJ.std(ddof=1), mec[mec.grupo == "TTQ"].U_total_mJ.std(ddof=1)
p_var = float(2 * stats.f.sf((s_tt / s_ttq) ** 2, 2, 2))
print("Desviación estándar de la energía, térmico = " + c(s_tt, 1) + " mJ y combinado = " + c(s_ttq, 1) + " mJ. Valor p de la razón de varianzas = " + c(p_var, 2))
mostrar(tabla_c, 3)

# %% [markdown]
# # 6. Cuánto confiar en el largo medido
#
# Tres pruebas, hechas antes y entregadas el 25 de noviembre y el 2 de diciembre. Aquí se leen sus tablas y se resumen.
#
# 1. **Grietas dibujadas.** 25 grietas de largo conocido, con cinco recorridos y cinco aberturas. El error es la diferencia entre el largo medido y el real, en %.
# 2. **Método publicado.** El mismo largo medido con el método de Li, Yin y Zhang (Sensors 23, 2023, 9161, sección 4.3), que cuenta los píxeles de la línea central después de borrar las ramas más cortas que un umbral.
# 3. **Trazo de referencia.** Trazado asistido sobre el último cuadro en Autodesk Inventor, sin superponer la marca del programa y con la misma escala. No es una referencia metrológica independiente.

# %%
dib = pd.read_csv(DATOS / "validacion/prueba_grietas_dibujadas_dos_metodos.csv")
resumen_dib = pd.DataFrame({"Error medio sin signo (%)": [dib.nuestro.abs().mean(), dib.li_10.abs().mean(), dib.li_5.abs().mean(), dib.li_20.abs().mean()],
                            "Error más alto sin signo (%)": [dib.nuestro.abs().max(), dib.li_10.abs().max(), dib.li_5.abs().max(), dib.li_20.abs().max()],
                            "Error medio con signo (%)": [dib.nuestro.mean(), dib.li_10.mean(), dib.li_5.mean(), dib.li_20.mean()]},
                           index=["Línea central y camino más largo (este trabajo)", "Publicado, umbral de 10 píxeles", "Publicado, umbral de 5 píxeles", "Publicado, umbral de 20 píxeles"])
mas_cerca = int((dib.nuestro.abs() < dib.li_10.abs()).sum())
print("Casos de 25 en que nuestra medida queda más cerca del largo real que la del método publicado con umbral 10 =", mas_cerca)
mostrar(resumen_dib, 1)

# %%
dm = pd.read_csv(DATOS / "validacion/doce_probetas_dos_metodos.csv").set_index("probeta").loc[mec.index]
assert (dm["largo_nuestro_mm"] - mec["largo_mm"]).abs().max() < 0.001
dm["razon_10"] = 100 * (dm["largo_li_10_mm"] / dm["largo_nuestro_mm"] - 1)
rango_pub = pd.DataFrame({"Más bajo (%)": dm.groupby(mec.grupo)["razon_10"].min(), "Más alto (%)": dm.groupby(mec.grupo)["razon_10"].max()}).loc[GRUPOS]
rango_pub.index = [NOMBRE[g] for g in GRUPOS]
print("Cuánto más mide el método publicado (umbral 10) que el nuestro, en cada probeta del grupo")
display(mostrar(rango_pub, 0))
filas_p = []
for u in (5, 10, 20):
    t = mec[["vapor", "recocido", "U_total_mJ"]].copy()
    t["largo"] = dm[f"largo_li_{u}_mm"]; t["tasa"] = dm[f"tasa_li_{u}_mm_min"]; t["emm"] = dm[f"energia_mm_li_{u}"]
    filas_p.append({"umbral": u, "tasa_p_recocido": anova2(t, "tasa")["p_recocido"], "tasa_p_vapor": anova2(t, "tasa")["p_vapor"],
                    "largo_p_vapor": anova2(t, "largo")["p_vapor"], "energia_mm_p_vapor": anova2(t, "emm")["p_vapor"],
                    "orden_por_tasa": ", ".join(t.assign(g=mec.grupo).groupby("g")["tasa"].mean().sort_values().index)})
anova_pub = pd.DataFrame(filas_p).set_index("umbral")
anova_pub.to_csv(SALIDA / "anova_con_el_metodo_publicado.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("ANOVA de dos factores con el largo del método publicado, según el umbral de las ramas (píxeles)")
print("Orden de los grupos por tasa con nuestra medida =", ", ".join(mec.groupby("grupo")["tasa_mm_min"].mean().sort_values().index))
mostrar(anova_pub, 3)

# %%
inv = pd.read_csv(DATOS / "validacion/inventor_contra_programa.csv").set_index("probeta").loc[mec.index]
alt = pd.read_csv(DATOS / "validacion/altura_alcanzada.csv").set_index("probeta").loc[mec.index]
dentro = inv.diferencia_pct.abs() <= 10
print("Probetas en que el programa queda a 10 % o menos del trazo de referencia =", int(dentro.sum()), "de 12")
print("Diferencia de las otras, en % =", ", ".join(f"{h.replace('_0', ' ')} {c(v, 0)}" for h, v in inv[~dentro].diferencia_pct.items()))
print("Diferencia promedio con signo = " + c(inv.diferencia_pct.mean(), 1) + " %. Sin signo = " + c(inv.diferencia_pct.abs().mean(), 1)
      + " % o " + c(inv.diferencia_mm.abs().mean()) + " mm")
print("En las probetas fuera del 10 %, el trazo llega entre " + c(alt[~dentro].falta_mm.min(), 1) + " y " + c(alt[~dentro].falta_mm.max(), 1) + " mm más arriba que el programa")
inv_g = pd.DataFrame({"Trazo de referencia (mm)": inv.groupby("grupo").inventor_mm.mean(), "Programa, mismo cuadro (mm)": inv.groupby("grupo").programa_mm.mean()}).loc[GRUPOS]
inv_g["Diferencia (mm)"] = inv_g.iloc[:, 1] - inv_g.iloc[:, 0]
inv_g.index = [NOMBRE[g] for g in GRUPOS]
print("Orden de los grupos por largo, trazo =", ", ".join(inv.groupby("grupo").inventor_mm.mean().sort_values(ascending=False).index),
      "| programa =", ", ".join(inv.groupby("grupo").programa_mm.mean().sort_values(ascending=False).index))
mostrar(inv_g)

# %% [markdown]
# # 7. Serie preliminar de octubre
#
# Antes de esta serie ensayamos 20 probetas más grandes, de 123,2 × 28 × 14 mm con 112 mm entre apoyos, cinco por condición y una de cada condición en cada placa de impresión. El vapor duró 7,5 min por probeta. La grieta inicial se hizo golpeando una hoja y no quedó pareja, y ninguna probeta se separó en dos. Por eso rediseñamos la probeta. Aquí se resumen sus cargas, con las medidas de diseño.
#
# El análisis es el mismo ANOVA de dos factores, que además descuenta la placa de impresión como bloque.

# %%
s1 = pd.read_csv(DATOS / "serie_preliminar/resultados.csv", sep=";", decimal=",")
G1 = ["B", "Q", "T", "TQ"]; N1 = {"B": "Blanco", "Q": "Químico (7,5 min)", "T": "Térmico", "TQ": "Combinado"}
EST1 = {"B": "B", "Q": "TQ", "T": "TT", "TQ": "TTQ"}       # mismo estilo de dibujo que la serie principal
t1 = pd.DataFrame({"Peak (N)": [pm(s1[s1.grupo == g].Pmax, 0) for g in G1], "Carga P_Q (N)": [pm(s1[s1.grupo == g].PQ, 0) for g in G1],
                   "Peak dividido por P_Q": [pm(s1[s1.grupo == g].razon, 2) for g in G1],
                   "Tenacidad condicional con P_Q (MPa·√m)": [pm(s1[s1.grupo == g].KQ, 2) for g in G1],
                   "Tenacidad condicional con el peak (MPa·√m)": [pm(s1[s1.grupo == g].Kmax, 2) for g in G1]}, index=[N1[g] for g in G1]).T
A1 = {k: anova2(s1, k, bloque="placa") for k in ["Pmax", "PQ", "KQ", "Kmax", "razon"]}
t1.to_csv(SALIDA / "serie_preliminar_por_grupo.csv", sep=";", encoding="utf-8-sig")
pd.DataFrame(A1).T.to_csv(SALIDA / "serie_preliminar_anova.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("Probetas =", len(s1), "| por grupo =", dict(s1.grupo.value_counts()))
print("Probetas con peak dividido por P_Q de 1,10 o menos =", int((s1.razon <= 1.10).sum()), "de 20 →", ", ".join(s1[s1.razon <= 1.10].probeta))
display(t1)
mostrar(pd.DataFrame(A1).T[["p_vapor", "p_recocido", "p_interaccion", "p_placa", "efecto_vapor", "efecto_recocido"]].rename(
    index={"Pmax": "Peak (N)", "PQ": "Carga P_Q (N)", "KQ": "Tenacidad con P_Q", "Kmax": "Tenacidad con el peak", "razon": "Peak dividido por P_Q"}), 3)

# %% [markdown]
# # 8. Las búsquedas de literatura
#
# Conteos de Scopus y Web of Science por título, resumen y palabras clave. Las ecuaciones completas están en las tablas de la carpeta `datos/busquedas`.

# %%
mat = pd.read_csv(DATOS / "busquedas/2026-12-02_matriz_cobertura.csv"); assert mat.error.isna().all()
kf = mat[mat.propiedad == "Fractura (K_IC, SENB, J)"].pivot(index="tratamiento", columns="motor", values="n")
P = json.load(open(DATOS / "busquedas/prisma_conteos.json", encoding="utf8"))
SY = json.load(open(DATOS / "busquedas/sintesis_resumen.json", encoding="utf8"))
RM = json.load(open(DATOS / "busquedas/resumen_medicion.json", encoding="utf8"))
print("Registros con un ensayo de fractura, consulta del", mat.fecha.iloc[0])
display(kf)
print("Búsqueda del material, 10 de octubre de 2026. Identificados", P["total_identificados"], "| sin duplicados", P["unicos"], "| cribados", P["cribados"], "| incluidos", P["incluidos"])
print("   por tratamiento =", SY["por_tratamiento"], "| recocido con fractura =", len(SY["recocido_con_fractura"]), "| solvente con fractura =", len(SY["vapor_con_fractura"]))
print("Búsqueda de la medición, 25 de noviembre de 2026. Identificados", RM["total_identificados"], "| sin duplicados", RM["unicos"], "| incluidos", RM["incluidos"],
      "| en ensayos de laboratorio", RM["incluidos_ensayo"], "| en inspección de estructuras", RM["incluidos_estructura"])
print("   ensayos en polímero o pieza impresa =", len(RM["ensayo_polimero"]), "| ensayos que usan línea central =", len(RM["ensayo_con_esqueleto"]),
      "| inspección con línea central =", RM["estructura_con_esqueleto"])

# %% [markdown]
# # 9. Figuras del artículo
#
# En las figuras comparativas de resultados el color indica si hubo recocido y el trazo si hubo vapor. Azul es sin recocido y amarillo con recocido. Trazo continuo, relleno pleno y punto lleno es sin vapor. Trazo discontinuo, relleno rayado y punto vacío es con vapor.

# %%
# Figura. Probeta, plano de la grieta y diseño de dos factores
fig = plt.figure(figsize=(7.3, 4.6))
ax = fig.add_axes([0.0, 0.47, 0.66, 0.53]); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((-44, 0), 88, 20, fc="#f0f0f0", ec=TINTA, lw=1.1))
ax.add_patch(Rectangle((-0.5, 10), 1.0, 10, fc=AZUL_CLARO, ec="none", alpha=0.0))
ax.add_patch(Rectangle((-5, 10), 10, 10, fc=AZUL_CLARO, ec=AZUL, lw=0.6, ls="--", alpha=0.55))
ax.add_patch(Polygon([(-0.5, 0), (-0.5, 8.5), (0, 9), (0.5, 8.5), (0.5, 0)], fc="white", ec=TINTA, lw=0.9))
ax.plot([0, 0], [9, 10], color=AMARILLO, lw=2.2, solid_capstyle="butt")
for x in (-40, 40):
    ax.add_patch(Circle((x, -2), 2, fc="white", ec=TINTA, lw=1.0))
ax.add_patch(Circle((0, 22), 2, fc="white", ec=TINTA, lw=1.0))
ax.annotate("", (0, 24.3), (0, 31), arrowprops=dict(arrowstyle="-|>", color=TINTA, lw=1.4))
ax.text(2.5, 28.5, "el cabezal baja a 10 mm/min", fontsize=8, va="center")


def cota(ax, p, q, texto, dx=0, dy=0, **kw):
    ax.annotate("", p, q, arrowprops=dict(arrowstyle="<->", color=kw.get("color", TINTA), lw=0.9, shrinkA=0, shrinkB=0))
    ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, texto, fontsize=8, ha=kw.get("ha", "center"), va=kw.get("va", "center"), color=kw.get("color", TINTA))


cota(ax, (-48, 0), (-48, 20), "W = 20 mm", dx=-1.5, ha="right")
cota(ax, (-40, -8), (40, -8), "S = 80 mm entre apoyos", dy=-2.8)
cota(ax, (-44, -15), (44, -15), "largo 88 mm", dy=-2.8)
cota(ax, (-8, 0), (-8, 10), "a$_0$ = 10 mm\n9 impresos + 1 con hoja", dx=-1.5, ha="right", color=AMARILLO)
cota(ax, (8, 10), (8, 20), "ligamento\nW − a$_0$ = 10 mm", dx=1.5, ha="left", color=AZUL)
ax.set_xlim(-66, 52); ax.set_ylim(-20, 33)
ax.text(-66, 32, "a) Probeta SENB, vista de frente", fontsize=9, fontweight="bold", color=AZUL, va="top")

bx = fig.add_axes([0.70, 0.47, 0.30, 0.53]); bx.set_aspect("equal"); bx.axis("off")
bx.add_patch(Rectangle((0, 0), 10, 9, fc="white", ec=TINTA, lw=0.9, hatch="////"))
bx.add_patch(Rectangle((0, 9), 10, 1, fc=AMARILLO, ec=TINTA, lw=0.9))
bx.add_patch(Rectangle((0, 10), 10, 10, fc=AZUL_CLARO, ec=TINTA, lw=0.9, alpha=0.75))
bx.text(5, 15, "ligamento\n10 × 10 mm\n= 100 mm²", ha="center", va="center", fontsize=8, color=AZUL, fontweight="bold")
bx.text(5, 4.5, "entalla\nimpresa", ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=1.5))
bx.text(11, 9.5, "corte con hoja, 1 mm", fontsize=8, va="center", color=AMARILLO)
cota(bx, (0, -3), (10, -3), "B = 10 mm", dy=-2.6)
bx.set_xlim(-3, 30); bx.set_ylim(-9.2, 25)
bx.text(-3, 24.4, "b) Plano de la grieta", fontsize=9, fontweight="bold", color=AZUL, va="top")

cx = fig.add_axes([0.0, 0.0, 1.0, 0.43]); cx.axis("off"); cx.set_xlim(0, 100); cx.set_ylim(0, 40)
cx.text(0, 39, "c) Diseño de dos factores, tres probetas por casilla", fontsize=9, fontweight="bold", color=AZUL, va="top")
X0, Y0, AN, AL = 22, 2, 17, 12
cx.text(X0 + AN / 2, Y0 + 2 * AL + 2.2, "sin vapor", ha="center", fontsize=8.5)
cx.text(X0 + AN * 1.5, Y0 + 2 * AL + 2.2, "con vapor, 45 min", ha="center", fontsize=8.5)
cx.text(X0 - 1.5, Y0 + AL * 1.5, "sin recocido", ha="right", va="center", fontsize=8.5)
cx.text(X0 - 1.5, Y0 + AL * 0.5, "con recocido\n1 h a 85 °C", ha="right", va="center", fontsize=8.5)
for g, (i, j) in {"B": (0, 1), "TQ": (1, 1), "TT": (0, 0), "TTQ": (1, 0)}.items():
    cx.add_patch(Rectangle((X0 + i * AN + 0.5, Y0 + j * AL + 0.5), AN - 1, AL - 1, fc=CLARO[g], ec=COLOR[g], hatch=RAYA[g], lw=1.2, ls=TRAZO[g]))
    cx.text(X0 + i * AN + AN / 2, Y0 + j * AL + AL / 2, NOMBRE[g] + "\nn = 3", ha="center", va="center", fontsize=8.5,
            color="white" if g == "B" else TINTA, fontweight="bold", bbox=None if g in ("B", "TT") else dict(fc="white", ec="none", pad=1.5))
pasos = ["Impresión", "Recocido\n(TT y TTQ)", "Vapor\n(TQ y TTQ)", "Corte de 1 mm\ncon hoja", "Ensayo de flexión\ncon video"]
for k, t in enumerate(pasos):
    y = 33 - k * 7.2
    cx.text(66, y, f"{k + 1}", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold", bbox=dict(boxstyle="circle,pad=0.25", fc=AZUL, ec="none"))
    cx.text(69.5, y, t.replace("\n", " "), va="center", fontsize=8.5)
    if k < len(pasos) - 1:
        cx.annotate("", (66, y - 5.3), (66, y - 2.2), arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.1))
cx.text(62.5, 39, "Orden de la preparación", fontsize=8.5, color=TINTA, va="top", fontweight="bold")
guardar(fig, "A5_03_probeta_y_diseno"); plt.show()

# %%
# Figura. Fotos del tratamiento con vapor
fotos = [("foto_vapor_canto.jpeg", (0.03, 0.28, 0.88, 0.96), "a) Vista lateral del montaje"),
         ("foto_vapor_cara.jpeg", (0.03, 0.20, 0.94, 0.92), "b) Vista superior del montaje"),
         ("foto_vapor_marca.jpeg", (0.05, 0.02, 1.0, 0.93), "c) Marca superficial tras la exposición")]
fig, ejes = plt.subplots(1, 3, figsize=(7.3, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1.62, 0.93], wspace=0.04))
for ax, (nombre, (x1, y1, x2, y2), titulo) in zip(ejes, fotos):
    im = Image.open(DATOS / "fotos_tratamiento" / nombre); w, h = im.size
    ax.imshow(im.crop((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titulo, loc="left", fontsize=8.5, fontweight="bold", color=AZUL)
    for s in ax.spines.values():
        s.set_visible(False)
guardar(fig, "A5_04_tratamiento_con_vapor"); plt.show()

# %%
# Figura. Cómo se mide el largo de la grieta en un cuadro
r = res["TT_001"][0]; im = r["imagenes"][0.75]; mm = r["cal"]["mm_px"]
x1, x2, y1, y2 = im["roi"]; ya0 = im["fila_a0"]; cx_ = r["cal"]["x_m"]
xa, xb, yb = cx_ - 95, cx_ + 60, int(ya0 + 14); ya = yb - 125
foto = cv2.cvtColor(im["cuadro"][ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
linea = skeletonize(im["grieta"]); ly, lx = np.nonzero(linea); sobre = (ly + y1) <= ya0
p = im["puntos"] + 0.5
tramos_mm = np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1)) * mm
fig, ejes = plt.subplots(1, 3, figsize=(7.3, 2.35), gridspec_kw=dict(wspace=0.04))
titulos = ["1. Abertura conectada", "2. Línea central", "3. Suma de tramos"]
for k, ax in enumerate(ejes):
    ax.imshow(foto, extent=(xa, xb, yb, ya), interpolation="bicubic")
    ax.contour(np.arange(x1, x2) + 0.5, np.arange(y1, y2) + 0.5, im["grieta"].astype(float), levels=[0.5], colors="white", linewidths=0.9)
    ax.plot([xa, xb], [ya0, ya0], color="white", lw=0.9, ls="--")
    if k == 1:
        ax.plot(lx[sobre] + x1 + 0.5, ly[sobre] + y1 + 0.5, "s", color=AMARILLO, ms=1.1)
    if k == 2:
        ax.plot(p[:, 0], p[:, 1], "-", color=AMARILLO, lw=1.6); ax.plot(p[:, 0], p[:, 1], "o", color="white", mec=AMARILLO, mew=0.8, ms=3)
        ax.text(xa + 4, ya + 5, "suma de " + str(len(tramos_mm)) + " tramos\n= " + c(im["trayectoria"], 2) + " mm", color="white", fontsize=8.5, va="top", linespacing=1.4)
    ax.text(xb - 3, ya0 - 2, "corte inicial", color="white", fontsize=7.5, ha="right", va="bottom")
    ax.set_xlim(xa, xb); ax.set_ylim(yb, ya); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titulos[k], loc="left", fontsize=8.5, fontweight="bold", color=AZUL)
    for s in ax.spines.values():
        s.set_visible(False)
guardar(fig, "A5_05_como_se_mide"); plt.show()
C["ejemplo_tramos"] = len(tramos_mm); C["ejemplo_largo"] = c(im["trayectoria"], 2)
print("Probeta TT 01 al 75 % del ensayo. Tramos =", len(tramos_mm), "| largo de cada tramo, entre " + c(tramos_mm.min()) + " y " + c(tramos_mm.max()) + " mm | suma = " + c(tramos_mm.sum()) + " mm")

# %%
# Figura. Curvas de la máquina, energía y peak
fig, ejes = plt.subplots(1, 3, figsize=(7.3, 2.9), gridspec_kw=dict(width_ratios=[1.55, 1, 0.95], wspace=0.42))
ax = ejes[0]
for h in mec.index:
    g = mec.loc[h, "grupo"]; d, F = curvas[h]
    ax.plot(d, F, TRAZO[g], color=COLOR[g], lw=1.0, alpha=0.9)
for g in GRUPOS:
    ax.plot([], [], TRAZO[g], color=COLOR[g], lw=1.4, label=NOMBRE[g])
ax.set_xlabel("Bajada del cabezal (mm)"); ax.set_ylabel("Fuerza (N)"); ax.set_xlim(0, 13.5); ax.set_ylim(0, 620)
ax.legend(frameon=False, loc="upper right", handlelength=2.6)
ax.set_title("a) Las 12 curvas", loc="left", fontweight="bold", color=AZUL)
ax = ejes[1]
for i, g in enumerate(GRUPOS):
    s = mec[mec.grupo == g]
    ax.bar(i, s.U_pre_mJ.mean(), 0.62, color=CLARO[g], edgecolor=COLOR[g], hatch=RAYA[g], lw=1.0, alpha=0.45)
    ax.bar(i, s.U_post_mJ.mean(), 0.62, bottom=s.U_pre_mJ.mean(), color=CLARO[g], edgecolor=COLOR[g], hatch=RAYA[g], lw=1.0)
    ax.errorbar(i, s.U_total_mJ.mean(), yerr=s.U_total_mJ.std(ddof=1), color=TINTA, capsize=3, lw=1.0)
    ax.text(i, s.U_total_mJ.mean() + s.U_total_mJ.std(ddof=1) + 60, c(s.U_total_mJ.mean(), 0), ha="center", fontsize=8)
ax.set_xticks(range(4), GRUPOS); ax.set_ylabel("Energía (mJ)"); ax.set_ylim(0, 3500)
ax.set_title("b) Energía absorbida", loc="left", fontweight="bold", color=AZUL)
ax = ejes[2]
for i, g in enumerate(GRUPOS):
    s = mec[mec.grupo == g]
    punto(ax, i + np.array([-0.16, 0, 0.16]), s.peak_N.to_numpy(), g, ms=4.5)
    ax.plot([i - 0.28, i + 0.28], [s.peak_N.mean()] * 2, color=TINTA, lw=1.2)
ax.set_xticks(range(4), GRUPOS); ax.set_ylabel("Fuerza máxima (N)"); ax.set_ylim(480, 575); ax.set_xlim(-0.6, 3.6)
ax2 = ax.secondary_yaxis("right", functions=(lambda v: v * K_POR_N, lambda v: v / K_POR_N))
ax2.set_ylabel("K estimada a fuerza máxima (MPa·√m)"); ax2.yaxis.set_major_formatter(COMA)
ax.set_title("c) Máximo por probeta", loc="left", fontweight="bold", color=AZUL)
guardar(fig, "A5_06_curvas_energia_y_peak"); plt.show()

# %%
# Figura. Último cuadro medido de las 12 probetas
def panel(ax, h):
    r = res[h][0]; im = r["imagenes"][1.0]; mm = r["cal"]["mm_px"]; g = mec.loc[h, "grupo"]
    x1, x2, y1, y2 = im["roi"]; ya0 = im["fila_a0"]; cx_ = r["cal"]["x_m"]
    xa, xb = max(0, cx_ - 105), min(640, cx_ + 105)
    yb = int(min(480, ya0 + 22)); ya = int(max(0, yb - 150))
    ax.imshow(cv2.cvtColor(im["cuadro"][ya:yb, xa:xb], cv2.COLOR_BGR2RGB), extent=(xa, xb, yb, ya), interpolation="bicubic")
    if im["grieta"] is not None:
        ax.contour(np.arange(x1, x2) + 0.5, np.arange(y1, y2) + 0.5, im["grieta"].astype(float), levels=[0.5], colors="white", linewidths=0.7)
    ax.plot([xa, xb], [ya0, ya0], color="white", lw=0.8, ls="--")
    if im["puntos"] is not None:
        p = im["puntos"] + 0.5
        ax.plot(p[:, 0], p[:, 1], "-", color=AMARILLO, lw=1.4); ax.plot(p[:, 0], p[:, 1], "o", color="white", mec=AMARILLO, mew=0.6, ms=2.0)
    if ya0 > yb - 3:
        ax.text(xb - 5, yb - 5, "el corte inicial quedó\nbajo el borde del video", color="white", fontsize=6.5, ha="right", va="bottom")
    L = 5.0 / mm
    ax.plot([xa + 8, xa + 8 + L], [ya + 15, ya + 15], color="white", lw=2.2, solid_capstyle="butt")
    ax.text(xa + 8 + L / 2, ya + 11, "5 mm", color="white", fontsize=7, ha="center", va="bottom")
    ax.set_xlim(xa, xb); ax.set_ylim(yb, ya); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(COLOR[g]); s.set_linewidth(2.0); s.set_visible(True); s.set_linestyle(TRAZO[g])
    nota = "" if abs(im["trayectoria"] - mec.loc[h, "largo_mm"]) <= 0.3 else " (en este cuadro " + c(im["trayectoria"], 1) + ")"
    ax.set_title(h.replace("_0", " ") + ", largo " + c(mec.loc[h, "largo_mm"], 1) + " mm" + nota, fontsize=8, loc="left", color=TINTA)


fig, ejes = plt.subplots(4, 3, figsize=(7.3, 7.25))
for i, g in enumerate(GRUPOS):
    for j, h in enumerate(mec[mec.grupo == g].index):
        panel(ejes[i, j], h)
    ejes[i, 0].set_ylabel(NOMBRE[g], fontsize=9, color=COLOR[g], fontweight="bold")
fig.tight_layout(h_pad=0.8, w_pad=0.5)
guardar(fig, "A5_07_ultimo_cuadro_12_probetas"); plt.show()

# %%
# Figura. Fuerza contra largo de grieta
fig, ejes = plt.subplots(2, 2, figsize=(7.3, 5.0), sharex=True, sharey=True)
ESTILO3 = ["-", "--", ":"]
for ax, g in zip(ejes.ravel(), GRUPOS):
    for k, h in enumerate(mec[mec.grupo == g].index):
        t = cuadros[h]
        ax.plot(t.largo_mm, t.fuerza_N, ESTILO3[k], color=COLOR[g], lw=1.4, label=h.replace("_0", " "))
        ax.plot(mec.loc[h, "largo_en_peak_mm"], mec.loc[h, "peak_N"], "v", color="white", mec=COLOR[g], ms=6, mew=1.3, zorder=5)
    ax.plot([], [], "v", color="white", mec=COLOR[g], ms=6, mew=1.3, label="peak")
    ax.set_title(NOMBRE[g], loc="left", fontweight="bold", color=COLOR[g])
    ax.legend(frameon=False, loc="upper right"); ax.grid(True, color="#eeeeee", lw=0.6)
    ax.xaxis.set_major_formatter(COMA)
ejes[0, 0].set_xlim(-0.35, 9.0); ejes[0, 0].set_ylim(0, 620)
for ax in ejes[1]:
    ax.set_xlabel("Largo de grieta (mm)")
for ax in ejes[:, 0]:
    ax.set_ylabel("Fuerza (N)")
fig.tight_layout()
guardar(fig, "A5_08_fuerza_contra_largo"); plt.show()

# %%
# Figura. Avance de la grieta en el tiempo, tasa, zona blanqueada y fuerza que queda
fig, ejes = plt.subplots(1, 4, figsize=(7.3, 2.75), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1], wspace=0.62))
ax = ejes[0]
for h in mec.index:
    g = mec.loc[h, "grupo"]; t = cuadros[h]
    seg = (t.tiempo_min - mec.loc[h, "delta_peak_mm"] / V_MIN) * 60
    ax.plot(seg, t.largo_mm, TRAZO[g], color=COLOR[g], lw=1.0)
for g in GRUPOS:
    ax.plot([], [], TRAZO[g], color=COLOR[g], lw=1.4, label=CORTO[g])
ax.axvline(0, color=GRIS, lw=0.8, ls=":"); ax.text(1, 8.9, "peak", fontsize=7.5, color="#666666", va="top")
ax.set_xlabel("Tiempo desde el peak (s)"); ax.set_ylabel("Largo de grieta (mm)"); ax.set_xlim(-12, 68); ax.set_ylim(0, 9)
ax.legend(frameon=False, loc="lower right", handlelength=2.4, fontsize=7.5)
ax.set_title("a) Largo en el tiempo", loc="left", fontweight="bold", color=AZUL)
for ax, col, yl, tit, nd in [(ejes[1], "tasa_mm_min", "Tasa después del peak (mm/min)", "b) Tasa", 1),
                             (ejes[2], "zona_blanca_mm2", "Zona blanqueada al final (mm²)", "c) Zona blanqueada", 1),
                             (ejes[3], "fuerza_1mm_pct", "Fuerza con 1 mm de grieta (% del peak)", "d) Fuerza que queda", 0)]:
    for i, g in enumerate(GRUPOS):
        s = mec[mec.grupo == g][col]
        barra(ax, i, g, s.mean(), s.std(ddof=1))
        ax.text(i, s.mean() + s.std(ddof=1) + 0.03 * mec[col].max(), c(s.mean(), nd), ha="center", fontsize=7.5)
    ax.set_xticks(range(4), GRUPOS, fontsize=7.5); ax.set_ylabel(yl); ax.set_ylim(0, 1.22 * (mec.groupby("grupo")[col].mean() + mec.groupby("grupo")[col].std()).max())
    ax.set_title(tit, loc="left", fontweight="bold", color=AZUL)
guardar(fig, "A5_09_avance_de_la_grieta"); plt.show()

# %%
# Figura. Efecto de cada factor, con los valores p del ANOVA
PANELES = [("peak_N", "Peak (N)"), ("U_total_mJ", "Energía total (mJ)"), ("tasa_mm_min", "Tasa después del peak (mm/min)"),
           ("largo_mm", "Largo final de la grieta (mm)"), ("zona_blanca_mm2", "Zona blanqueada (mm²)"), ("desvio_mm", "Desvío lateral de la punta (mm)")]
fig, ejes = plt.subplots(2, 3, figsize=(7.3, 5.0), gridspec_kw=dict(wspace=0.42, hspace=0.62))
for n_, (ax, (col, yl)) in enumerate(zip(ejes.ravel(), PANELES)):
    for hh, col_linea, nombre in [(0, AZUL, "sin recocido"), (1, AMARILLO, "con recocido")]:
        ms_, ss_ = [], []
        for v in (0, 1):
            s = mec[(mec.vapor == v) & (mec.recocido == hh)][col]
            g = s.index[0].split("_")[0]
            punto(ax, v + np.array([-0.07, 0, 0.07]) + (0.0 if hh == 0 else 0.0), s.to_numpy(), g, ms=3.6, alpha=0.9)
            ms_.append(s.mean()); ss_.append(s.std(ddof=1))
        ax.plot([0, 1], ms_, "-", color=col_linea, lw=1.6, label=nombre if n_ == 0 else None)
    lo, hi = mec[col].min(), mec[col].max()
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.set_xticks([0, 1], ["sin vapor", "con vapor"]); ax.set_xlim(-0.35, 1.35); ax.set_ylabel(yl)
    ax.yaxis.set_major_formatter(COMA)
    ax.set_title("vapor p " + pv(A[col]["p_vapor"]) + "\nrecocido p " + pv(A[col]["p_recocido"]) + "\ninteracción p " + pv(A[col]["p_interaccion"]),
                 loc="left", fontsize=7.5, color=TINTA, linespacing=1.35)
ejes[0, 0].legend(frameon=False, loc="center right", fontsize=7.5)
guardar(fig, "A5_10_efecto_de_cada_factor"); plt.show()

# %%
# Figura. Las tres comprobaciones del largo medido
fig, ejes = plt.subplots(1, 2, figsize=(7.3, 3.2), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.3))
ax = ejes[0]
recorridos = list(dict.fromkeys(dib.recorrido))
for k, (_, f) in enumerate(dib.iterrows()):
    x = recorridos.index(f.recorrido) * 6 + sorted(dib.abertura_grados.unique()).index(f.abertura_grados)
    ax.plot([x, x], [f.nuestro, f.li_10], color="#dddddd", lw=0.8, zorder=1)
    ax.plot(x, f.li_10, "s", color="white", mec=GRIS, mew=1.2, ms=4.5, zorder=2, label="método publicado, umbral 10 px" if k == 0 else None)
    ax.plot(x, f.nuestro, "o", color=AZUL, ms=4.5, zorder=3, label="este trabajo" if k == 0 else None)
ax.axhline(0, color=TINTA, lw=0.7)
ax.set_xticks([i * 6 + 2 for i in range(len(recorridos))], [r_.replace(" ", "\n", 1) for r_ in recorridos], fontsize=7.5)
ax.set_ylabel("Error del largo medido (%)"); ax.legend(frameon=False, loc="upper left", fontsize=7.5)
ax.set_title("a) 25 grietas dibujadas de largo conocido", loc="left", fontweight="bold", color=AZUL)
ax.text(0.99, 0.02, "en cada recorrido, la abertura crece de 4° a 45° hacia la derecha", transform=ax.transAxes, fontsize=7, color="#666666", ha="right")
ax = ejes[1]
lim = (2, 10)
xs = np.array(lim)
ax.fill_between(xs, 0.9 * xs, 1.1 * xs, color="#e6e6e6", lw=0, label="±10 %")
ax.plot(xs, xs, color=TINTA, lw=0.8)
for h in mec.index:
    g = mec.loc[h, "grupo"]
    punto(ax, inv.loc[h, "inventor_mm"], inv.loc[h, "programa_mm"], g, ms=5.5)
    if abs(inv.loc[h, "diferencia_pct"]) > 10:
        ax.annotate(h.replace("_0", " ") + "  " + c(inv.loc[h, "diferencia_pct"], 0) + " %", (inv.loc[h, "inventor_mm"], inv.loc[h, "programa_mm"]),
                    xytext=(5, -9), textcoords="offset points", fontsize=7)
ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
ax.set_xlabel("Largo del trazo de referencia (mm)"); ax.set_ylabel("Largo medido por el programa (mm)")
ax.legend(frameon=False, loc="upper left", fontsize=7.5)
ax.set_title("b) Programa contra trazo, 12 probetas", loc="left", fontweight="bold", color=AZUL)
guardar(fig, "A5_11_comprobaciones_del_largo"); plt.show()
print("Recorridos de la prueba =", recorridos, "| aberturas en grados =", sorted(dib.abertura_grados.unique()))

# %%
# Figura. Nuestra tenacidad condicional junto a la publicada para PLA impreso sin tratar
V = pd.read_csv(DATOS / "literatura/valores_fractura_PLA.csv", sep=";")
zh, ma = V[V.doi == "10.1111/ffe.14161"], V[V.doi == "10.1016/j.engfracmech.2022.108766"]
assert len(zh) == 3 and len(ma) == 5
fig, ax = plt.subplots(figsize=(7.3, 2.9))
Y = {"zh": 4, "ma": 3, "pk": 1.75, "pq": 0.75}
ax.plot(zh.K_MPa_m05, [Y["zh"]] * 3, "o", color=GRIS, ms=7)
for et, k in zip(["0°", "45°", "90°, entre capas"], zh.K_MPa_m05):
    ax.annotate(et, (k, Y["zh"]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color="#555555")
ax.plot(ma.K_MPa_m05, [Y["ma"]] * 5, "s", color=GRIS, ms=6.5)
ax.annotate("cinco combinaciones de impresora, capa, entalla y espesor", (ma.K_MPa_m05.min(), Y["ma"]), xytext=(0, 7), textcoords="offset points", fontsize=7.5, color="#555555")
for g, dy in zip(GRUPOS, (0.24, 0.08, -0.08, -0.24)):
    s = mec[mec.grupo == g]
    for col, y0 in (("K_peak", Y["pk"]), ("K_PQ", Y["pq"])):
        ax.errorbar(s[col].mean(), y0 + dy, xerr=s[col].std(ddof=1), fmt="o", color=COLOR[g], mfc=RELLENO[g], mew=1.2, ms=5.5, capsize=2.5, lw=1.0,
                    label=NOMBRE[g] if col == "K_peak" else None)
ax.set_yticks([Y["zh"], Y["ma"], Y["pk"], Y["pq"]],
              ["Zhang et al. 2023\nSENB en 3 puntos, 1 mm/min\ncarga máxima", "Marșavina et al. 2022\nSENB en 4 puntos, 2 mm/min\ncarga máxima",
               "Este trabajo\ncon la carga peak", "Este trabajo\ncon la carga $P_Q$"], fontsize=8)
ax.axhspan(0.25, 2.25, color=AZUL, alpha=0.05, lw=0)
ax.set_xlim(0, 7); ax.set_ylim(0.25, 4.6); ax.xaxis.set_major_formatter(COMA)
ax.set_xlabel("Intensidad de esfuerzos en modo I (MPa·√m)")
ax.legend(frameon=False, loc="center right", fontsize=7.5, title="Promedio ± desviación, n = 3", title_fontsize=7.5)
guardar(fig, "A5_12_tenacidad_y_literatura"); plt.show()
print("Zhang et al. 2023, tabla 1 =", list(zh.K_MPa_m05), "| Marșavina et al. 2022, tabla 3 =", list(ma.K_MPa_m05))

# %%
# Figura del anexo. Serie preliminar de 20 probetas
fig, ejes = plt.subplots(1, 2, figsize=(7.3, 2.9), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.3))
ax = ejes[0]
for _, f in s1.iterrows():
    g = EST1[f.grupo]
    cu = pd.read_csv(DATOS / "serie_preliminar/curvas" / (f.probeta + ".csv"), sep=";")
    ax.plot(cu.iloc[:, 0], cu.iloc[:, 1], TRAZO[g], color=COLOR[g], lw=0.8, alpha=0.85)
for g1 in G1:
    ax.plot([], [], TRAZO[EST1[g1]], color=COLOR[EST1[g1]], lw=1.4, label=N1[g1])
ax.set_xlabel("Bajada del cabezal (mm)"); ax.set_ylabel("Fuerza (N)"); ax.set_xlim(0, 20); ax.set_ylim(0, 1250)
ax.legend(frameon=False, loc="upper right", handlelength=2.6, fontsize=7.5)
ax.set_title("a) Las 20 curvas", loc="left", fontweight="bold", color=AZUL)
ax = ejes[1]
for i, g1 in enumerate(G1):
    s = s1[s1.grupo == g1].Pmax
    punto(ax, i + np.linspace(-0.2, 0.2, len(s)), s.to_numpy(), EST1[g1], ms=4.5)
    ax.plot([i - 0.3, i + 0.3], [s.mean()] * 2, color=TINTA, lw=1.2)
ax.set_xticks(range(4), ["Blanco", "Químico", "Térmico", "Combinado"], fontsize=7.5); ax.set_ylabel("Peak (N)"); ax.set_xlim(-0.6, 3.6)
ax.set_title("b) Peak por probeta", loc="left", fontweight="bold", color=AZUL)
guardar(fig, "A5_A1_serie_preliminar"); plt.show()

# %% [markdown]
# ## Apéndice estadístico para la entrega conjunta
#
# Esta celda convierte las tablas recién calculadas en filas para LaTeX. Se preservan la dirección de los efectos, las unidades y los valores de origen en CSV.

# %%
from generar_apendice_estadistico import escribir_apendice
escribir_apendice()


# Los mapas y la lámina de fotografías usan datos archivados del respaldo.
for filename in ("tablas_latex.py", "generar_mapas_bibliograficos.py",
                 "generar_registro_fotografico.py", "verificar_resultados.py"):
    subprocess.run([sys.executable, str(work / filename)], check=True)




# Apéndice B, figura del trazado de referencia. Conserva la captura de
# Inventor como insumo y reconstruye las etiquetas a partir de sus registros.
plt.style.use("default")
plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})
carpeta_inventor = DATOS / "medicion_inventor"
captura = plt.imread(carpeta_inventor / "vista_inventor.png")
puntos = pd.read_csv(carpeta_inventor / "trazo_manual_puntos.csv")
longitudes = pd.read_csv(carpeta_inventor / "largos_inventor.csv").set_index("probeta")
cuadros = json.loads((carpeta_inventor / "cuadros.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(9.6, 6.0))
ax.imshow(captura)
ax.axis("off")
altura, ancho = captura.shape[:2]
for posicion, probeta in enumerate(puntos.probeta.drop_duplicates()):
    inventor = longitudes.at[probeta, "inventor_mm"]
    automatico = cuadros[probeta]["programa_cuadro_mm"]
    linea = f"{probeta.replace('_', ' ')}    {inventor:.2f} mm  |  {automatico:.2f} mm".replace(".", ",")
    ax.text((0.027 + 0.2465 * (posicion % 4)) * ancho,
            (0.062 + 0.307 * (posicion // 4)) * altura, linea,
            color="white", fontsize=7, va="bottom")
ax.set_title("Las 12 grietas trazadas a mano en Inventor sobre el último cuadro de cada video",
             loc="left", fontweight="bold", fontsize=11)
for formato in ("pdf", "png"):
    fig.savefig(FIG / f"F6_01_trazo_manual_en_inventor.{formato}", dpi=220, bbox_inches="tight")
plt.close(fig)

print(f"Figuras y tablas guardadas en: {work}")
