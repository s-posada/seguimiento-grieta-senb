"""Exporta el seguimiento óptico en unidades de ensayo para un video SENB."""
import argparse
import csv
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seguimiento_grieta.abertura_grieta import cargar_curva_xls, medir_abertura_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("planilla", type=Path, help="Registro .xls de desplazamiento y fuerza")
    parser.add_argument("hoja", help="Nombre de la hoja que corresponde a la probeta")
    parser.add_argument("salida", type=Path)
    parser.add_argument("--desplazamiento-final", type=float, help="Desplazamiento terminal de referencia, en mm")
    args = parser.parse_args()
    d, _ = cargar_curva_xls(args.planilla, args.hoja)
    if len(d) < 2 or d[-1] <= 0:
        parser.error("La hoja debe contener una serie válida de desplazamiento y fuerza.")
    final = float(d[-1]) if args.desplazamiento_final is None else args.desplazamiento_final
    if not math.isfinite(final) or final <= 0:
        parser.error("El desplazamiento terminal debe ser positivo y finito.")
    result = medir_abertura_video(args.video, args.planilla, args.hoja, final)
    columns = {
        "tiempo_s": "tiempo_s",
        "travesano_mm": "delta",
        "fuerza_N": "fuerza_N",
        "trayectoria_mm": "trayectoria",
        "abertura_base_mm": "ctod_mm",
        "abertura_local_mm": "dloc_mm",
        "cmod_mm": "cmod_mm",
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*(result[name] for name in columns.values()), strict=True))


if __name__ == "__main__":
    main()
