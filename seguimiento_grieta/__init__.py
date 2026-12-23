"""Medición del largo de una grieta por su recorrido en videos de ensayos de flexión en probetas SENB."""
from .trayectoria_grieta import medidas_del_cuadro, medir_trayectoria_video

__version__ = "0.2.0"
__all__ = ["medidas_del_cuadro", "medir_trayectoria_video"]
