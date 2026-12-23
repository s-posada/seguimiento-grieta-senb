"""Genera el esquema técnico en blanco y negro de la probeta SENB (Figura 1 del artículo de fractura),
siguiendo las indicaciones del Prof. Ángelo Oñate (clase del 16-12-2026):
  - Todo en blanco y negro (sin colores de acento).
  - Ninguna cota ni texto de ligamento dentro de la probeta: toda acotación va afuera.
  - Región del ligamento / plano de avance delimitada con línea segmentada.
  - Sin los recuadros de diseño factorial ni secuencia de preparación (van redactados en párrafo).
  - Terminología correcta: 'Punzón de carga (travesaño, 10 mm/min)' en lugar de 'cabezal'.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "entregables/2026-12-12_Articulo_Software_SENB/respaldo/fractura/figuras"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
})


def generar():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [2.25, 1.0], "wspace": 0.20}
    )

    # --- PANEL (a): Vista frontal SENB en blanco y negro ---
    ax1.set_xlim(-22, 108)
    ax1.set_ylim(-16, 36)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("a) Probeta SENB, vista frontal", fontsize=10.2, fontweight="bold", color="#111111", loc="left", pad=4)

    # Barra principal (88 x 20 mm, de x=0 a 88, y=0 a 20)
    barra = patches.Rectangle((0, 0), 88, 20, linewidth=1.5, edgecolor="#111111", facecolor="#f4f4f4", zorder=2)
    ax1.add_patch(barra)

    # Entalla impresa centrada en x=44: ancho 1 mm (43.5 a 44.5), alto 9 mm
    entalla = patches.Rectangle((43.4, 0), 1.2, 9.0, linewidth=1.1, edgecolor="#111111", facecolor="white", zorder=3)
    ax1.add_patch(entalla)
    # Pregrieta con bisturí (1 mm adicional: y=9 a 10)
    ax1.plot([44, 44], [9.0, 10.0], color="#111111", lw=1.4, zorder=4)

    # Región del ligamento / frente de fractura únicamente con línea segmentada (sin relleno de color ni texto adentro)
    lig_box = patches.Rectangle((39, 10.0), 10, 10.0, linewidth=1.1, linestyle="--", edgecolor="#333333", facecolor="none", zorder=4)
    ax1.add_patch(lig_box)
    ax1.plot([44, 44], [10.0, 20.0], color="#444444", lw=0.9, ls=":", zorder=4)

    # Apoyos inferiores (S = 80 mm -> x = 4 y x = 84) y punzón de carga superior (x = 44)
    r_rod = 2.0
    for xr in (4, 84):
        ax1.add_patch(patches.Circle((xr, -r_rod), r_rod, linewidth=1.3, edgecolor="#111111", facecolor="white", zorder=5))
    ax1.add_patch(patches.Circle((44, 20 + r_rod), r_rod, linewidth=1.3, edgecolor="#111111", facecolor="white", zorder=5))

    # Flecha del punzón de carga (travesaño)
    ax1.annotate("", xy=(44, 24.4), xytext=(44, 33.5), arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.5))
    ax1.text(46.5, 29.8, "Punzón de carga\n(travesaño, 10 mm/min)", fontsize=8.6, color="#111111", va="center")

    # Cotas EXTERIORES (todas fuera de la probeta)
    # W = 20 mm a la izquierda
    ax1.annotate("", xy=(-5, 0), xytext=(-5, 20), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax1.text(-7.5, 10, "$W = 20$ mm", fontsize=8.8, color="#111111", ha="right", va="center")

    # a0 = 10 mm y ligamento W - a0 = 10 mm a la derecha (afuera de la barra)
    ax1.plot([88, 93], [0, 0], color="#666666", lw=0.7, ls=":")
    ax1.plot([49, 93], [10, 10], color="#666666", lw=0.7, ls=":")
    ax1.plot([88, 93], [20, 20], color="#666666", lw=0.7, ls=":")

    ax1.annotate("", xy=(91.5, 0), xytext=(91.5, 10), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax1.text(93.8, 5, "$a_0 = 10$ mm\n(9 + 1 mm)", fontsize=8.2, color="#111111", ha="left", va="center")

    ax1.annotate("", xy=(91.5, 10), xytext=(91.5, 20), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax1.text(93.8, 15, "$W - a_0$\n$= 10$ mm", fontsize=8.2, color="#111111", ha="left", va="center")

    # S = 80 mm entre apoyos
    ax1.annotate("", xy=(4, -7.2), xytext=(84, -7.2), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax1.text(44, -9.8, "$S = 80$ mm (luz entre apoyos)", fontsize=8.6, color="#111111", ha="center", va="top")

    # L = 88 mm largo total
    ax1.annotate("", xy=(0, -13.5), xytext=(88, -13.5), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax1.text(44, -15.5, "$L = 88$ mm", fontsize=8.6, color="#111111", ha="center", va="top")

    # --- PANEL (b): Sección transversal en el plano de la entalla (blanco y negro, cotas afuera) ---
    ax2.set_xlim(-12, 34)
    ax2.set_ylim(-10, 26)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("b) Sección del plano de grieta", fontsize=10.2, fontweight="bold", color="#111111", loc="left", pad=4)

    # Entalla impresa (0 a 9 mm) achurada en blanco y negro
    ax2.add_patch(patches.Rectangle((0, 0), 10, 9, linewidth=1.3, edgecolor="#111111", facecolor="white", hatch="///", zorder=2))
    # Pregrieta con hoja (9 a 10 mm) gris oscuro
    ax2.add_patch(patches.Rectangle((0, 9), 10, 1, linewidth=1.2, edgecolor="#111111", facecolor="#444444", zorder=3))
    # Ligamento intacto (10 a 20 mm) contorno segmentado, fondo claro sin texto encima
    ax2.add_patch(patches.Rectangle((0, 10), 10, 10, linewidth=1.2, linestyle="--", edgecolor="#111111", facecolor="#ededed", zorder=2))

    # Cotas y rótulos EXTERIORES (a la derecha y abajo)
    ax2.annotate("Ligamento\n($10 \\times 10$ mm)", xy=(10.2, 15.0), xytext=(15.0, 15.0),
                 arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9), fontsize=8.4, color="#111111", va="center")
    ax2.annotate("Pregrieta (1 mm)", xy=(10.2, 9.5), xytext=(15.0, 9.5),
                 arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9), fontsize=8.4, color="#111111", va="center")
    ax2.annotate("Entalla impresa\n(9 mm)", xy=(10.2, 4.5), xytext=(15.0, 4.5),
                 arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9), fontsize=8.4, color="#111111", va="center")

    ax2.annotate("", xy=(0, -3.5), xytext=(10, -3.5), arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.0))
    ax2.text(5, -5.8, "$B = 10$ mm", fontsize=8.6, color="#111111", ha="center", va="top")

    fig.savefig(OUT / "A5_03_probeta_bn.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT / "A5_03_probeta_bn.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Generado:", OUT / "A5_03_probeta_bn.png")


if __name__ == "__main__":
    generar()
