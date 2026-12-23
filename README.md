# Seguimiento de grieta en video para probetas SENB

## Código completo de los artículos

El [paquete de reproducción](reproduccion_completa/README.md) reúne el análisis de fractura, el seguimiento óptico, la medición de abertura y el cuaderno ejecutado de ambos artículos. El [índice de archivos](reproduccion_completa/INDICE_ARCHIVOS.md) describe el contenido. Para repetir todos los análisis se requieren los insumos de ensayo indicados en esa carpeta.


Programa en Python que mide cuánto crece una grieta durante un ensayo de flexión en tres puntos, a partir del video del ensayo. Mide el largo por el recorrido de la grieta y no solo por su altura, así que sirve también cuando la grieta avanza en diagonal o en zigzag.

Lo escribimos para probetas SENB (viga con una muesca en un borde) de PLA impreso en 3D, en el curso Mecánica de Materiales de la Universidad de Concepción.

## Qué hace

1. **Calibra.** En el primer cuadro busca los bordes de la probeta y calcula la escala en mm por píxel a partir de su alto.
2. **Sincroniza.** Sigue el cabezal de la máquina en el video y une el reloj del video con la bajada del cabezal que registra la máquina de ensayo.
3. **Separa la grieta.** En cada cuadro marca por color los píxeles de grieta abierta (se ve el fondo rojo o una hendidura oscura).
4. **Saca la línea central.** Adelgaza la mancha de la grieta hasta dejar una línea de un píxel de ancho, el esqueleto.
5. **Mide el recorrido.** Sobre ese esqueleto busca con el algoritmo de Dijkstra el camino más largo desde el corte inicial. Ese camino llega a la punta de la grieta, y su largo es el largo de la grieta.

No usa redes neuronales ni necesita entrenamiento.

Además del recorrido por la línea central, entrega otras tres medidas del mismo cuadro para compararlas. Son la altura de la grieta, el recorrido por el punto medio de cada fila y el largo de los dos bordes.

## Instalación

Necesita Python 3.10 o más nuevo. Lo probamos con Python 3.12.

```
git clone https://github.com/s-posada/seguimiento-grieta-senb.git
cd seguimiento-grieta-senb
pip install -r requirements.txt
```

## Uso

Para medir un video hacen falta dos datos, el archivo de video y cuánto bajó el cabezal al terminar el ensayo, en mm. El segundo sale del archivo de la máquina de ensayo.

```
python ejemplos/medir_un_video.py mi_video.avi 10.44
```

El programa deja dos archivos en la carpeta `resultados`.

| Archivo | Contenido |
|---|---|
| `mi_video_largo_de_grieta.csv` | Una fila por cuadro, con el tiempo, la bajada del cabezal y las medidas de la grieta en mm |
| `mi_video_cuadro_final.png` | El último cuadro ampliado, con el contorno de la grieta en verde y la línea central en amarillo |

La imagen sirve para comprobar que la línea amarilla sigue de verdad la grieta.

También se puede usar desde otro programa.

```python
from seguimiento_grieta import medir_trayectoria_video

r = medir_trayectoria_video("mi_video.avi", 10.44)
print(r["trayectoria"][-1])   # largo final de la grieta en mm
```

Para medir una sola imagen ya separada en grieta y fondo se usa `medidas_del_cuadro(mascara, fila_origen)`, que devuelve las medidas en píxeles.

## Cómo tiene que ser el video

Esta versión está ajustada a nuestro montaje. Para otro montaje hay que cambiar las constantes que están al comienzo de `seguimiento_grieta/vision_grieta.py`.

| Condición | Valor en esta versión |
|---|---|
| Tamaño del cuadro | 640 × 480 px |
| Posición de la probeta | Horizontal, con la muesca abajo y al centro del cuadro |
| Fondo | Rojo, detrás de la probeta |
| Alto de la probeta (W) | 20 mm |
| Corte inicial (a0) | 10 mm desde el borde con muesca |
| Velocidad del cabezal | 10 mm/min |
| Cámara | Fija durante todo el ensayo |

## Prueba con grietas dibujadas

La prueba dibuja 15 grietas de largo conocido (recta, diagonal, con quiebre, zigzag y curva, cada una con tres aberturas) y compara lo que mide el programa con el largo real.

```
python pruebas/test_grietas_dibujadas.py
```

| Medida | Error medio | Error máximo |
|---|---|---|
| Recorrido por la línea central | 3,8 % | 16,9 % |
| Promedio de los dos bordes | 2,5 % | 5,1 % |
| Punto medio por filas | 4,7 % | 22,2 % |
| Altura de la grieta | 27,5 % | 45,1 % |

El error máximo de la línea central aparece en el zigzag más abierto, donde el esqueleto corta las esquinas.

Con `pytest pruebas` la misma prueba se corre de forma automática.

## Límites

- El error solo está medido con grietas dibujadas. Falta compararlo con grietas reales medidas con microscopio.
- Cuando quedan hilos de plástico cruzando la grieta, la mancha se parte y la medida se corta antes de la punta. La columna `trayectoria_puentes_mm` une las aberturas separadas por menos de 0,5 mm, pero no resuelve todos los casos.
- Los umbrales de color están fijados para PLA sobre fondo rojo. Con otro material u otra luz hay que ajustarlos.
- Mide la grieta en la cara que ve la cámara, no en el interior de la probeta.

## Método publicado para comparar

`seguimiento_grieta/metodo_publicado_li2023.py` contiene nuestra programación del cálculo de largo de Li, Yin y Zhang (2023), que cuenta los píxeles del esqueleto después de quitarle las rebabas. Los autores no publicaron su código. Lo incluimos para poder medir la misma grieta con los dos métodos.

## Referencias

- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, 1, 269-271. https://doi.org/10.1007/BF01386390
- Zhang, T. Y. y Suen, C. Y. (1984). A fast parallel algorithm for thinning digital patterns. *Communications of the ACM*, 27(3), 236-239. https://doi.org/10.1145/357994.358023
- Li, Z., Yin, C. y Zhang, X. (2023). Crack segmentation extraction and parameter calculation of asphalt pavement based on image processing. *Sensors*, 23(22), 9161. https://doi.org/10.3390/s23229161

El esqueleto se calcula con `skimage.morphology.skeletonize` de scikit-image y el camino con `scipy.sparse.csgraph.dijkstra` de SciPy.

## Autores

Sebastián Posada y Yenny Sánchez, Universidad de Concepción, 2026.

## Licencia

La licencia MIT corresponde al programa de seguimiento óptico. El texto completo está en el archivo `LICENSE`.


## Medición de abertura en la versión 0.2.0

Instala las dependencias con `python -m pip install -r requirements.txt`.
Para procesar una probeta se necesita su video lateral y el registro de la máquina de ensayo en formato `.xls`.
Indica la hoja correspondiente a la probeta. Después de las tres filas iniciales, la primera columna
contiene el desplazamiento en mm y la segunda la fuerza en N.

```text
python ejemplos/medir_abertura.py VIDEO.avi REGISTRO.xls B_001 resultados/B_001.csv
```

Si tienes el desplazamiento terminal archivado para el análisis, pásalo con la opción `--desplazamiento-final` en mm. Para B_001 en el estudio, el valor fue 10,4419 mm (escribe `10.4419` en el comando).

La salida contiene tiempo, desplazamiento del travesaño, fuerza asignada, recorrido visible,
abertura en la base del corte, abertura local y abertura de la boca de la entalla (CMOD).
Los valores fuera del encuadre se representan como `nan`. El código conserva la geometría
y la calibración nominales del montaje SENB del estudio. El archivo de publicación contiene
el código fuente, sus dependencias y ejemplos de uso.
