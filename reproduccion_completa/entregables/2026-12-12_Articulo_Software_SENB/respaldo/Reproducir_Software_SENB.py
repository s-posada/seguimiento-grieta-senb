"""Reproducción de Reproduccion_Software_SENB.ipynb en una copia de trabajo."""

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



# Rehacemos la comparación óptica desde las 25 máscaras y los 12 videos.
fractura = work / "fractura"
recalculados = work / "contraste_reproducido"
subprocess.run([sys.executable, str(fractura / "repetir_contraste_li.py"), str(recalculados)], check=True)
for name in ("prueba_grietas_dibujadas_dos_metodos.csv", "doce_probetas_dos_metodos.csv", "curvas_dos_metodos.json"):
    shutil.copy2(recalculados / name, work / "datos" / name)
# La figura 2 usa las imágenes de la misma campaña ya reducidas en fractura.
shutil.copy2(fractura / "figuras/A5_05_como_se_mide.pdf", work / "figuras/A5_05_como_se_mide.pdf")


# %% [markdown]
# Seguimiento de grietas en probetas SENB de PLA
# Este cuaderno reproduce las tablas y figuras nuevas del manuscrito a partir de las reducciones de la Entrega 5. Identifica cada comparación por probeta y distingue los datos por cuadro de los datos finales filtrados. El archivo LEEME explica cómo obtener las reducciones desde los registros de origen.

# %%
from pathlib import Path  # Rutas locales del respaldo.
import json  # Metadatos de fotogramas y curvas de los dos estimadores.
import matplotlib.pyplot as plt  # Figuras reproducibles.
from matplotlib.colors import LinearSegmentedColormap  # Escala de error con signo.
from matplotlib.ticker import FuncFormatter  # Coma decimal en los ejes.
import numpy as np  # Distancias de polilíneas y operaciones por muestra.
import pandas as pd  # Lectura de CSV y reducción por probeta.
from scipy.stats import f  # Cola superior de la distribución F del ANOVA.

base = Path.cwd()
datos, figuras, resultados = [base / nombre for nombre in ('datos', 'figuras', 'resultados')]
for carpeta in (figuras, resultados):
    carpeta.mkdir(exist_ok=True)

azul, amarillo, gris = '#223c6a', '#e69b0a', '#a0a0a0'
grupos = ['B', 'TQ', 'TT', 'TTQ']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 115,
    'pdf.fonttype': 42, 'axes.titlecolor': azul,
})
coma = FuncFormatter(lambda valor, _: f'{valor:g}'.replace('.', ','))

def tabla_archivada(nombre):
    return pd.read_csv(datos / nombre, sep=';', decimal=',')

def guardar(fig, nombre):
    fig.savefig(figuras / f'{nombre}.pdf', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(figuras / f'{nombre}.png', dpi=180, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)

def decimal(valor, cifras=2):
    return f'{valor:.{cifras}f}'.replace('.', ',')

# %% [markdown]
# ## Literatura de partida y consulta acotada
# El mapa usa el cribado archivado del 25 de noviembre. El reconteo del 12 de diciembre usa la consulta I archivada, sin reinterpretar el total como una medida de prioridad.

# %%
cribado = json.loads((datos / 'resumen_medicion.json').read_text(encoding='utf-8'))
focal = pd.read_csv(datos / 'busqueda_focal_conteos.csv')
recuperados = pd.read_csv(datos / 'busqueda_focal_registros_unicos.csv')
assert focal['error'].isna().all() and not focal.truncado.any()
assert len(recuperados) == focal.recuperados.sum() == 1
assert recuperados.iloc[0].doi == '10.1007/s40194-025-02308-8'

fig, ax = plt.subplots(figsize=(7.1, 2.6), layout='constrained')
etiquetas = ['Registros únicos', 'Incluidos', 'Ensayos de laboratorio',
             'Ensayos con línea central o esqueleto', 'Ensayos que usan el esqueleto para longitud']
valores = [cribado['unicos'], cribado['incluidos'], cribado['incluidos_ensayo'],
           len(cribado['ensayo_con_esqueleto']), len(cribado['ensayo_esqueleto_largo'])]
ax.barh(etiquetas, valores, height=.55, color=[gris, gris, azul, azul, amarillo])
for i, valor in enumerate(valores):
    ax.text(valor + 7, i, str(valor), va='center', color=azul)
ax.invert_yaxis()
ax.set_xlim(0, max(valores) * 1.13)
ax.set_xlabel('Registros del corpus del 25 de noviembre de 2026')
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
guardar(fig, 'F1_literatura')
print(focal[['motor', 'total_informado', 'recuperados']].to_string(index=False))
print(recuperados[['doi', 'titulo']].to_string(index=False))

# %% [markdown]
# ## Longitud conocida en máscaras dibujadas
# Cada celda resume un único caso. Los errores con signo ya están expresados en porcentaje del largo de la polilínea generadora. Las variantes de Li cambian el umbral de poda. La variante con esqueleto común mantiene la poda y el recuento, pero recibe el esqueleto usado por el estimador principal.

# %%
sinteticas = pd.read_csv(datos / 'prueba_grietas_dibujadas_dos_metodos.csv')
assert len(sinteticas) == 25 and sinteticas.groupby('recorrido').size().eq(5).all()
metodos = ['nuestro', 'li_5', 'li_10', 'li_20', 'li_prep_5', 'li_prep_10', 'li_prep_20']
errores = sinteticas[metodos]
resumen_sintetico = pd.DataFrame({
    'error_abs_medio_pct': errores.abs().mean(),
    'error_abs_max_pct': errores.abs().max(),
    'error_medio_con_signo_pct': errores.mean(),
    'casos_con_mas_error_que_linea': errores.abs().gt(errores.nuestro.abs(), axis=0).sum(),
})
resumen_sintetico.to_csv(resultados / 'errores_mascaras.csv')
print(resumen_sintetico.round(2).to_string())

fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.66), layout='constrained')
mapa = LinearSegmentedColormap.from_list('errores', [azul, '#ffffff', amarillo])
orden = list(sinteticas.recorrido.unique())
rotulos = ['Recta', 'Diagonal', 'Quiebre', 'Zigzag', 'Curva']
titulos = ['Línea central', 'Li · 10 px', 'Li · esqueleto común']
for idx, (ax, col, titulo) in enumerate(zip(axs, ['nuestro', 'li_10', 'li_prep_10'], titulos)):
    t = sinteticas.pivot(index='recorrido', columns='abertura_grados', values=col).loc[orden]
    img = ax.imshow(t, cmap=mapa, vmin=-50, vmax=50)
    ax.set_xticks(range(5), [f'{a}°' for a in t.columns])
    ax.set_yticks(range(5), rotulos if idx == 0 else [])
    ax.set_title(titulo, loc='center', fontsize=10)
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(5):
        for col_idx in range(5):
            value = t.iloc[row, col_idx]
            ax.text(col_idx, row, f'{value:.0f}', ha='center', va='center', fontsize=8,
                    color='white' if value < -28 else '#162332')
cbar = fig.colorbar(img, ax=axs, orientation='horizontal', shrink=.58, aspect=32, pad=.04)
cbar.set_label('Error con signo (%)')
guardar(fig, 'F3_mascaras')

# %% [markdown]
# ## Pares sobre el fotograma seleccionado para trazado
# La comparación usa la longitud del programa calculada en el cuadro seleccionado, sin el máximo acumulado del video. Se reconstruye la longitud de Inventor por suma euclidiana de los puntos en milímetros y se contrasta con la exportación del programa de dibujo. El porcentaje usa como denominador la longitud de Inventor.

# %%
meta = json.loads((datos / 'cuadros.json').read_text(encoding='utf-8'))
trazos = pd.read_csv(datos / 'trazo_manual_puntos.csv').sort_values(['probeta', 'punto'])
inv = pd.read_csv(datos / 'largos_inventor.csv').set_index('probeta')
inventario = pd.DataFrame.from_dict(meta, orient='index')
inventario.index.name = 'probeta'
por_probeta = tabla_archivada('tabla_por_probeta.csv').set_index('probeta')
li = pd.read_csv(datos / 'doce_probetas_dos_metodos.csv').set_index('probeta')
assert len(por_probeta) == 12 and por_probeta.groupby('grupo').size().eq(3).all()
assert set(inventario.index) == set(inv.index) == set(li.index) == set(por_probeta.index)
reconstruido = pd.Series({
    probeta: np.hypot(*np.diff(t[['x_mm', 'y_mm']].to_numpy(), axis=0).T).sum()
    for probeta, t in trazos.groupby('probeta')
})
assert (reconstruido - inv.inventor_mm).abs().max() < .001
assert np.allclose(inventario.programa_final_mm, por_probeta.largo_mm.reindex(inventario.index), atol=.00006)

pares = inventario[['grupo', 'programa_cuadro_mm', 'programa_final_mm', 'alto_px', 'fila_a0']].join(inv.inventor_mm)
pares['dif_mm'] = pares.programa_cuadro_mm - pares.inventor_mm
pares['dif_pct'] = 100 * pares.dif_mm / pares.inventor_mm
pares['abs_dif_mm'] = pares.dif_mm.abs()
pares['abs_dif_pct'] = pares.dif_pct.abs()
pares['media_par_mm'] = (pares.programa_cuadro_mm + pares.inventor_mm) / 2
pares['fuera_cuadro'] = pares.fila_a0 >= pares.alto_px
pares['dentro_banda'] = pares.abs_dif_pct <= 10
pares.to_csv(resultados / 'pares_inventor.csv')
print(pares.round(3).to_string())

fig, axs = plt.subplots(1, 2, figsize=(7.45, 3.06), layout='constrained', width_ratios=[1.15, 1])
ax = axs[0]
ax.axhline(0, color=gris, lw=1)
ax.axhline(pares.dif_mm.mean(), color=azul, ls='--', lw=1.1, label='Media de diferencias')
ax.scatter(pares.media_par_mm, pares.dif_mm, c=[azul if ok else amarillo for ok in pares.dentro_banda], s=39)
ax.annotate('TQ 01', (pares.loc['TQ_001', 'media_par_mm'], pares.loc['TQ_001', 'dif_mm']),
            xytext=(8, 1), textcoords='offset points', fontsize=9)
ax.set(xlabel='Media del par (mm)', ylabel='Programa − Inventor (mm)', title='a) Diferencias por probeta')
ax.legend(loc='upper left', fontsize=8, frameon=False)
ax.xaxis.set_major_formatter(coma)
ax.yaxis.set_major_formatter(coma)

ax = axs[1]
foto = plt.imread(datos / 'TQ_001.png')
registro = meta['TQ_001']
ruta_manual = trazos.query("probeta == 'TQ_001'")[['x_px','y_px']].to_numpy()
ruta_auto = np.asarray(registro['programa_puntos_px'])
ax.imshow(foto)
ax.plot(*ruta_manual.T, color=amarillo, lw=1.9, label='Trazo en Inventor')
ax.plot(*ruta_auto.T, color=azul, lw=2, label='Línea central')
rutas = np.vstack((ruta_manual, ruta_auto))
x_centro = (rutas[:, 0].min() + rutas[:, 0].max()) / 2
ax.set_xlim(x_centro - 65, x_centro + 65)
ax.set_ylim(min(foto.shape[0] - 1, rutas[:, 1].max() + 13), rutas[:, 1].min() - 16)
ax.set_title('b) Cuadro seleccionado de TQ 01', fontsize=10)
ax.axis('off')
ax.legend(loc='upper center', bbox_to_anchor=(.5, .01), ncol=1, fontsize=8, frameon=False)
guardar(fig, 'F4_pares')

# %% [markdown]
# ## Resultados por video y sensibilidad factorial
# Usamos una longitud final y una pendiente posterior a la carga máxima por cada probeta. Para el ANOVA balanceado, cada factor tiene un grado de libertad y quedan ocho residuales. El efecto es la diferencia marginal entre las medias con y sin tratamiento. Varios contrastes comparten los mismos datos.

# %%
def contrastes(columna):
    celdas = [columna[por_probeta.grupo == grupo].to_numpy() for grupo in grupos]
    b, tq, tt, ttq = [celda.mean() for celda in celdas]
    dif_vapor = ((tq + ttq) - (b + tt)) / 2
    dif_recocido = ((tt + ttq) - (b + tq)) / 2
    dif_interaccion = (ttq - tt) - (tq - b)
    error = sum(((c - c.mean()) ** 2).sum() for c in celdas) / 8
    sumas = 3 * np.array([dif_vapor, dif_recocido, dif_interaccion / 2]) ** 2
    return dict(zip(['p_vapor','p_recocido','p_interaccion'], f.sf(sumas / error, 1, 8)),
                efecto_vapor=dif_vapor, efecto_recocido=dif_recocido)

variantes = [('Línea central', por_probeta.largo_mm, por_probeta.tasa_mm_min),
             ('Línea central con cierre', por_probeta.largo_uniendo_mm, por_probeta.tasa_uniendo_mm_min)]
for umbral in (5, 10, 20):
    variantes.append((f'Li, {umbral} px', li[f'largo_li_{umbral}_mm'], li[f'tasa_li_{umbral}_mm_min']))
variantes.append(('Li, esqueleto común, 10 px', li.largo_li_prep_10_mm, li.tasa_li_prep_10_mm_min))
t_anova = pd.DataFrame([
    dict(metodo=nombre, salida=salida, **contrastes(serie))
    for nombre, largo, tasa in variantes
    for salida, serie in [('longitud', largo), ('tasa', tasa)]
])
t_anova.to_csv(resultados / 'sensibilidad_anova.csv', index=False)
original = tabla_archivada('anova_dos_factores.csv').set_index('Unnamed: 0')
assert abs(t_anova.iloc[0].p_vapor - original.loc['Largo final (mm)', 'p_vapor']) < .00001
assert abs(t_anova.iloc[1].p_recocido - original.loc['Tasa después del peak (mm/min)', 'p_recocido']) < .00001
print(t_anova.round(4).to_string(index=False))

por_grupo = pd.DataFrame([
    dict(grupo=g, metodo=nombre, largo=largo[por_probeta.grupo == g].mean(), sd_largo=largo[por_probeta.grupo == g].std(),
         tasa=tasa[por_probeta.grupo == g].mean(), sd_tasa=tasa[por_probeta.grupo == g].std())
    for g in grupos for nombre, largo, tasa in variantes
])
por_grupo.to_csv(resultados / 'longitud_y_tasa.csv', index=False)
assert all(por_grupo[por_grupo.metodo == nombre].sort_values('tasa').grupo.tolist() == ['TQ', 'B', 'TTQ', 'TT']
           for nombre, _, _ in variantes)

fig, axs = plt.subplots(1, 2, figsize=(7.25, 2.75), layout='constrained')
for ax, medida, ylabel in zip(axs, ('largo', 'tasa'), ('Longitud final (mm)', 'Tasa posmáximo (mm/min)')):
    for i, (nombre, color, marca) in enumerate([('Línea central', azul, 'o'),
                                               ('Línea central con cierre', gris, 's'), ('Li, 10 px', amarillo, '^')]):
        t = por_grupo[por_grupo.metodo == nombre].set_index('grupo').loc[grupos]
        ax.errorbar(np.arange(4) + (i - 1) * .18, t[medida], yerr=t[f'sd_{medida}'],
                    fmt=marca, color=color, capsize=3, label=nombre)
    ax.set_xticks(range(4), grupos)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(coma)
axs[0].legend(fontsize=8, frameon=False, loc='lower left')
guardar(fig, 'F5_sensibilidad')

# %% [markdown]
# ## Fuerza asociada al avance visible
# Se usan las curvas sincronizadas de B 01 y TQ 01 para mostrar la sensibilidad a la unión de aberturas. Se conservan las mesetas de longitud y no se interpola una fuerza única para mesetas enteras.

# %%
curvas = tabla_archivada('medicion_por_cuadro.csv')
fig, axs = plt.subplots(1, 2, sharey=True, figsize=(7.25, 2.8), layout='constrained')
for ax, probeta in zip(axs, ['B_001','TQ_001']):
    t = curvas.query('probeta == @probeta')
    for col, nombre, color, estilo in [('largo_mm','Abertura conectada',azul,'-'),
                                       ('largo_uniendo_mm','Con cierre',amarillo,'--')]:
        ax.plot(t[col], t.fuerza_N, label=nombre, color=color, lw=1.4, ls=estilo)
    ax.set(title=probeta.replace('_00',' 0'), xlabel='Avance visible (mm)', xlim=(-.15, 8))
    ax.xaxis.set_major_formatter(coma)
axs[0].set_ylabel('Fuerza de máquina asignada (N)')
axs[0].legend(fontsize=8, frameon=False, loc='upper right')
guardar(fig, 'F6_fuerza')

# %% [markdown]
# ## Cifras y tablas para LaTeX
# Los macros impiden transcribir a mano valores de resumen. Los CSV de esta carpeta conservan las diferencias por espécimen y todos los términos del ANOVA.

# %%
cifras = {
    'nsint': len(sinteticas), 'nvid': len(pares), 'nbanda': pares.dentro_banda.sum(),
    'maesint': decimal(resumen_sintetico.loc['nuestro','error_abs_medio_pct'], 1),
    'maxsint': decimal(resumen_sintetico.loc['nuestro','error_abs_max_pct'], 1),
    'maeli': decimal(resumen_sintetico.loc['li_10','error_abs_medio_pct'], 1),
    'maxli': decimal(resumen_sintetico.loc['li_10','error_abs_max_pct'], 1),
    'maelicomun': decimal(resumen_sintetico.loc['li_prep_10','error_abs_medio_pct'], 1),
    'mejor': resumen_sintetico.loc['li_10','casos_con_mas_error_que_linea'],
    'maepares': decimal(pares.abs_dif_mm.mean(), 2),
    'mediapares': decimal(pares.dif_mm.mean(), 2),
    'maepct': decimal(pares.abs_dif_pct.mean(), 1),
    'mediapct': decimal(pares.dif_pct.mean(), 1),
    'minpares': decimal(pares.dif_mm.min(), 2), 'maxpares': decimal(pares.dif_mm.max(), 2),
    'escmin': decimal(por_probeta.mm_por_pixel.min(), 4),
    'escmax': decimal(por_probeta.mm_por_pixel.max(), 4),
    'tqunoauto': decimal(pares.loc['TQ_001','programa_cuadro_mm'], 2),
    'tqunoinv': decimal(pares.loc['TQ_001','inventor_mm'], 2),
    'tqtrescuadro': decimal(pares.loc['TQ_003','programa_cuadro_mm'], 2),
    'tqtresfinal': decimal(pares.loc['TQ_003','programa_final_mm'], 2),
}
bs = chr(92)
def ptexto(p):
    return fr'\({ "<" if p < .001 else ""}{decimal(max(p, .001), 3)}\)'
filas = []
for idx, (nombre, _, _) in enumerate(variantes):
    t = t_anova.iloc[2*idx:2*idx + 2]
    filas.append(' & '.join([nombre, ptexto(t.iloc[0].p_vapor), ptexto(t.iloc[1].p_vapor),
                            ptexto(t.iloc[1].p_recocido)]) + bs * 2)
latex = [f'{bs}newcommand{{{bs}{clave}}}{{{valor}}}' for clave, valor in cifras.items()]
latex.append(f'{bs}newcommand{{{bs}filassens}}{{' + '\n'.join(filas) + '}')
(base / 'cifras.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')
print(cifras)



leyendas = ['Línea central', 'Li, 5 px', 'Li, 10 px', 'Li, 20 px',
            'Li, esqueleto común, 5 px', 'Li, esqueleto común, 10 px', 'Li, esqueleto común, 20 px']
filas_sinteticas = []
for nombre, (_, fila) in zip(leyendas, resumen_sintetico.iterrows()):
    valores = [decimal(fila[col], 1) for col in
               ('error_abs_medio_pct', 'error_abs_max_pct', 'error_medio_con_signo_pct')]
    filas_sinteticas.append(' & '.join([nombre, *valores]) + bs * 2)

filas_pares = []
for grupo in grupos:
    for probeta, fila in pares[pares.grupo == grupo].sort_index().iterrows():
        medida = [decimal(fila[col]) for col in ('programa_cuadro_mm', 'inventor_mm', 'dif_mm')]
        pct = decimal(fila.dif_pct, 1)
        etiqueta = probeta.replace('_00', ' 0')
        if fila.fuera_cuadro:
            etiqueta += r'\textsuperscript{a}'
        filas_pares.append(' & '.join([etiqueta, *medida, pct]) + bs * 2)
for nombre, filas_tabla in [('filassinteticas', filas_sinteticas), ('filaspares', filas_pares)]:
    latex.append(f'{bs}newcommand{{{bs}{nombre}}}{{' + '\n'.join(filas_tabla) + '}')
(base / 'cifras.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')





# La medición de ejemplo reutiliza el desplazamiento de la hoja de máquina
# reducido en la tabla por probeta del artículo de fractura.
import csv

with (work / "datos/tabla_por_probeta.csv").open(encoding="utf-8-sig") as file:
    registros = csv.DictReader(file, delimiter=";")
    b01 = next(record for record in registros if record["probeta"] == "B_001")
subprocess.run([
    sys.executable, str(work / "programa/ejemplos/medir_un_video.py"),
    str(work / "datos/B001.avi"), b01["delta_final_mm"], str(work / "resultados")
], check=True)

print(f"Figuras y tablas guardadas en: {work}")
