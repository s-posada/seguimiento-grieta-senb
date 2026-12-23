# Código de análisis de fractura y seguimiento de grietas en PLA

El código Python incluye el análisis de flexión y fractura, seguimiento óptico, medición de abertura
y generación de figuras de los estudios SENB de PLA de Sebastián Posada y Yenny Sánchez,
Universidad de Concepción.

- Notebook_Completo_Fractura_y_Software_SENB.ipynb reúne los análisis de ambos manuscritos
  y conserva las salidas de la ejecución del estudio.
- 03_scripts contiene el procesamiento óptico, la abertura, los videos y las figuras.
- El árbol entregables conserva la estructura de los scripts de reproducción y sus rutinas auxiliares.
- software_optico contiene la versión 0.2.0 de medición en video, con ejemplos, metadatos y licencia MIT.
- requirements.txt registra las dependencias del entorno Python.
- INDICE_ARCHIVOS.md identifica los archivos del ZIP y su función.

## Entradas para repetir la ejecución

Para repetir todos los resultados, el cuaderno requiere los registros de la Zwick, los videos originales,
las tablas y curvas preliminares, los trazados de Inventor, las consultas bibliográficas archivadas,
las fotografías del montaje y las series de abertura. Estas entradas se leen desde la estructura original
del proyecto. Los scripts de video requieren FFmpeg para generar MP4. Los insumos de los ensayos se
conservan en el respaldo del estudio. El ZIP contiene el código y las salidas visibles del cuaderno.
