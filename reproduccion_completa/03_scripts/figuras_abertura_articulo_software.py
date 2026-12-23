"""Genera las figuras F7, F8 y F9 del módulo de abertura (CTOD*, delta local, CMOD) y tiempo-fuerza
para la versión actualizada del Artículo de Software SENB.

Lee exclusivamente los CSV y muestras verificadas de:
    entregables/2026-12-17_Videos_Abertura_y_Desplazamiento/respaldo/
Guarda PDF vectorial y PNG 300 dpi en:
    entregables/2026-12-12_Articulo_Software_SENB/respaldo/figuras/
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
RESP_AB = RAIZ / "entregables/2026-12-17_Videos_Abertura_y_Desplazamiento/respaldo"
SERIES_DIR = RESP_AB / "series_abertura_tiempo_fuerza"
MUESTRAS_DIR = RESP_AB / "muestras_revision"
OUT_DIR = RAIZ / "entregables/2026-12-12_Articulo_Software_SENB/respaldo/figuras"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta institucional UdeC + esquema de vectores del profesor
UDEC_AZUL = "#223c6a"
UDEC_AMARILLO = "#e69b0a"
UDEC_GRIS = "#8a8f98"
COL_CTOD = "#009460"
COL_DLOC = "#cd2626"
COL_CMOD = "#2260b9"

GRUPOS = [("B", "Control (B)"), ("TQ", "Vapor (TQ)"), ("TT", "Recocido (TT)"), ("TTQ", "Recocido + vapor (TTQ)")]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})


def fmt_coma(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def guardar(fig, nombre):
    fig.savefig(OUT_DIR / f"{nombre}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / f"{nombre}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_f7_esquema_y_reales():
    """F7: (a) Esquema geométrico de CMOD, CTOD* y delta local; (b-e) 4 probetas reales con vectores."""
    fig = plt.figure(figsize=(11.6, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.02, 1.0, 1.0], wspace=0.14, hspace=0.16)

    # Panel (a): esquema geométrico limpio
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("a) Esquema de abertura", fontsize=10.2, fontweight="bold", color=UDEC_AZUL, loc="left", pad=6)

    # bloque de probeta SENB
    rect = patches.Rectangle((0.6, 1.2), 8.8, 7.6, linewidth=1.2, edgecolor="#444444", facecolor="#f5f6f8")
    ax0.add_patch(rect)
    # polígono de abertura en V (muesca + grieta)
    crack_x = [3.2, 4.6, 6.0]
    crack_y = [1.2, 7.6, 1.2]
    ax0.fill(crack_x, crack_y, color="#fae8e8", zorder=2)
    ax0.plot([3.2, 4.6, 6.0], [1.2, 7.6, 1.2], color="#222222", lw=1.6, zorder=3)

    # cota base a0 = 10 mm
    y_a0 = 4.2
    ax0.plot([0.6, 9.4], [y_a0, y_a0], ls="--", lw=1.0, color="#888888", zorder=2)
    ax0.text(0.75, y_a0 + 0.18, "Base $a_0 = 10$ mm", fontsize=8.1, color="#555555")

    # trayectoria central
    ax0.plot([4.6, 4.6], [y_a0, 7.6], color=UDEC_AMARILLO, lw=2.4, zorder=4)
    ax0.text(4.82, 5.25, "Trayectoria", fontsize=7.9, color="#b37400", rotation=90, va="center")

    # CMOD (azul) en boca inferior
    ax0.annotate("", xy=(3.28, 1.65), xytext=(5.92, 1.65), arrowprops=dict(arrowstyle="|-|", color=COL_CMOD, lw=2.2), zorder=5)
    ax0.text(6.25, 1.72, "CMOD\n(boca)", fontsize=8.6, fontweight="bold", color=COL_CMOD, va="center")

    # CTOD* (verde) en base a0
    dx_a0 = 1.4 * (7.6 - y_a0) / (7.6 - 1.2)
    ax0.annotate("", xy=(4.6 - dx_a0, y_a0), xytext=(4.6 + dx_a0, y_a0), arrowprops=dict(arrowstyle="|-|", color=COL_CTOD, lw=2.4), zorder=5)
    ax0.text(4.6 + dx_a0 + 0.35, y_a0, "CTOD*\n(base $a_0$)", fontsize=8.6, fontweight="bold", color=COL_CTOD, va="center")

    # delta local (rojo) 1 mm detrás de punta
    y_loc = 6.35
    dx_loc = 1.4 * (7.6 - y_loc) / (7.6 - 1.2)
    ax0.annotate("", xy=(4.6 - dx_loc, y_loc), xytext=(4.6 + dx_loc, y_loc), arrowprops=dict(arrowstyle="|-|", color=COL_DLOC, lw=2.4), zorder=5)
    ax0.text(4.6 + dx_loc + 0.35, y_loc, "$\\delta$ local\n(1 mm de punta)", fontsize=8.6, fontweight="bold", color=COL_DLOC, va="center")

    # punta de grieta
    ax0.scatter([4.6], [7.6], s=55, facecolor=COL_DLOC, edgecolor="white", linewidth=1.2, zorder=6)
    ax0.annotate("Punta de grieta", xy=(4.52, 7.65), xytext=(0.95, 8.2),
                 arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0), fontsize=8.5, fontweight="bold", color="#222222")

    ax0.text(5.0, 0.45, "Escala óptica: 0,058 mm/px (W = 20 mm)", fontsize=8.0, color="#666666", ha="center")

    # Paneles (b-e): recortes reales de los 4 grupos (solo lado izquierdo del fotograma final)
    ejemplos = [
        ("B_002", "b) B 02 · Control (CTOD* = 4,83 mm)", gs[0, 1]),
        ("TQ_001", "c) TQ 01 · Vapor (CTOD* = 4,58 mm)", gs[0, 2]),
        ("TT_001", "d) TT 01 · Recocido (CTOD* = 2,22 mm)", gs[1, 1]),
        ("TTQ_001", "e) TTQ 01 · Combinado (CTOD* = 2,50 mm)", gs[1, 2]),
    ]
    for code, tit, slot in ejemplos:
        ax = fig.add_subplot(slot)
        im = Image.open(MUESTRAS_DIR / f"{code}_final.png")
        crop = im.crop((0, 0, 840, 560))
        ax.imshow(crop)
        ax.axis("off")
        ax.set_title(tit, fontsize=9.1, fontweight="bold", color=UDEC_AZUL, loc="left", pad=4)

    guardar(fig, "F7_esquema_y_vectores_abertura")


def fig_f8_tiempo_fuerza_y_abertura():
    """F8: 4 grupos x 2 filas: arriba tiempo-fuerza; abajo CTOD*, delta local y CMOD vs tiempo."""
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.6), sharey="row", gridspec_kw={"hspace": 0.28, "wspace": 0.14})
    resumen = pd.read_csv(RESP_AB / "abertura_12_probetas_resumen.csv").set_index("probeta")

    for col_i, (g, g_nom) in enumerate(GRUPOS):
        ax_f = axes[0, col_i]
        ax_a = axes[1, col_i]
        probetas = [p for p in resumen.index if resumen.loc[p, "grupo"] == g]
        t_max_g = max(resumen.loc[p, "t_final_s"] for p in probetas)
        x_lim = 80 if g in ("B", "TQ") else 36

        # curvas individuales
        t_peaks = []
        cmod_ends = []
        for idx_p, p in enumerate(probetas):
            df = pd.read_csv(SERIES_DIR / f"{p}_abertura_tiempo_fuerza.csv")
            t = df["tiempo_s"].values
            f = df["fuerza_N"].values
            ctod = df["CTOD_estrella_mm"].values
            dloc = df["delta_local_mm"].values
            cmod = df["CMOD_mm"].values

            lw_ind = 1.6 if idx_p == 0 else 1.0
            alpha_ind = 0.95 if idx_p == 0 else 0.45
            ax_f.plot(t, f, color=UDEC_AZUL, lw=lw_ind, alpha=alpha_ind)
            ax_a.plot(t, ctod, color=COL_CTOD, lw=lw_ind, alpha=alpha_ind, label="CTOD* (base $a_0$)" if (col_i == 0 and idx_p == 0) else None)
            ax_a.plot(t, dloc, color=COL_DLOC, lw=lw_ind, alpha=alpha_ind, label="$\\delta$ local (1 mm)" if (col_i == 0 and idx_p == 0) else None)
            ax_a.plot(t, cmod, color=COL_CMOD, lw=lw_ind, alpha=alpha_ind, label="CMOD (boca visible)" if (col_i == 0 and idx_p == 0) else None)

            t_peaks.append(resumen.loc[p, "t_peak_s"])
            cmod_ends.append(resumen.loc[p, "CMOD_visible_hasta_s"])

        tp_m = float(np.mean(t_peaks))
        ce_m = float(np.mean(cmod_ends))

        # zona donde CMOD es visible
        ax_a.axvspan(0, ce_m, color=COL_CMOD, alpha=0.06)
        ax_f.axvline(tp_m, color=UDEC_AMARILLO, ls="--", lw=1.1)
        ax_a.axvline(tp_m, color=UDEC_AMARILLO, ls="--", lw=1.1)
        ax_f.text(tp_m + 0.03 * x_lim, 555, f"peak\n{fmt_coma(tp_m, 1)} s", fontsize=7.6, color="#9e6600", va="top")

        ax_f.set_title(g_nom, fontsize=10.0, fontweight="bold", color=UDEC_AZUL, pad=6)
        ax_f.set_xlim(0, x_lim)
        ax_f.set_ylim(0, 610)
        ax_a.set_xlim(0, x_lim)
        ax_a.set_ylim(0, 5.6)
        ax_a.set_xlabel("Tiempo (s)", fontsize=8.8)
        ax_f.grid(axis="y", color="#e6e8ec", lw=0.6)
        ax_a.grid(axis="y", color="#e6e8ec", lw=0.6)

        if col_i == 0:
            ax_f.set_ylabel("Fuerza (N)", fontsize=9.2, fontweight="bold", color=UDEC_AZUL)
            ax_a.set_ylabel("Abertura (mm)", fontsize=9.2, fontweight="bold", color=UDEC_AZUL)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=9.2)
    guardar(fig, "F8_curvas_tiempo_fuerza_y_abertura")


def fig_f9_resumen_abertura():
    """F9: (a) CTOD* final y delta local final por grupo (puntos + media ± s); (b) Fuerza vs CTOD*."""
    resumen = pd.read_csv(RESP_AB / "abertura_12_probetas_resumen.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.25})

    # Panel (a): barras/puntos de CTOD* y delta local
    x = np.arange(len(GRUPOS))
    w = 0.32
    for gi, (g, _) in enumerate(GRUPOS):
        sub = resumen[resumen["grupo"] == g]
        ct = sub["CTOD_final_mm"].values
        dl = sub["delta_local_final_mm"].values

        ax1.bar(gi - w / 2, ct.mean(), width=w, color=COL_CTOD, alpha=0.22, edgecolor=COL_CTOD, lw=1.2,
                label="CTOD* final (base $a_0$)" if gi == 0 else None)
        ax1.errorbar(gi - w / 2, ct.mean(), yerr=ct.std(ddof=1), fmt="none", ecolor=COL_CTOD, capsize=4, lw=1.4)
        ax1.scatter(np.full(len(ct), gi - w / 2) + np.linspace(-0.05, 0.05, len(ct)), ct, color=COL_CTOD, s=28, zorder=5)
        ax1.text(gi - w / 2, ct.mean() + ct.std(ddof=1) + 0.16, fmt_coma(ct.mean(), 2), ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=COL_CTOD)

        ax1.bar(gi + w / 2, dl.mean(), width=w, color=COL_DLOC, alpha=0.20, edgecolor=COL_DLOC, lw=1.2,
                label="$\\delta$ local final (1 mm de punta)" if gi == 0 else None)
        ax1.errorbar(gi + w / 2, dl.mean(), yerr=dl.std(ddof=1), fmt="none", ecolor=COL_DLOC, capsize=4, lw=1.4)
        ax1.scatter(np.full(len(dl), gi + w / 2) + np.linspace(-0.05, 0.05, len(dl)), dl, color=COL_DLOC, s=28, zorder=5)
        ax1.text(gi + w / 2, dl.mean() + dl.std(ddof=1) + 0.16, fmt_coma(dl.mean(), 2), ha="center", va="bottom",
                 fontsize=8.0, color=COL_DLOC)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["B\nControl", "TQ\nVapor", "TT\nRecocido", "TTQ\nCombinado"], fontsize=8.8)
    ax1.set_ylabel("Abertura final (mm)", fontsize=9.2, fontweight="bold", color=UDEC_AZUL)
    ax1.set_ylim(0, 5.8)
    ax1.grid(axis="y", color="#e6e8ec", lw=0.6)
    ax1.legend(frameon=False, fontsize=8.4, loc="upper right")
    ax1.set_title("a) Abertura final por condición (media ± s, n = 3)", fontsize=10.0, fontweight="bold", color=UDEC_AZUL, loc="left", pad=8)

    # Panel (b): Fuerza vs CTOD* para las 4 probetas representativas
    col_rep = {"B_002": ("#555555", "B 02 (Control)"), "TQ_001": (UDEC_AZUL, "TQ 01 (Vapor)"),
               "TT_001": (UDEC_AMARILLO, "TT 01 (Recocido)"), "TTQ_001": (COL_CTOD, "TTQ 01 (Combinado)")}
    for code, (col, lab) in col_rep.items():
        df = pd.read_csv(SERIES_DIR / f"{code}_abertura_tiempo_fuerza.csv")
        ok = np.isfinite(df["CTOD_estrella_mm"])
        ax2.plot(df.loc[ok, "CTOD_estrella_mm"], df.loc[ok, "fuerza_N"], color=col, lw=2.0, label=lab)
        # marcar punto final
        ax2.scatter([df.loc[ok, "CTOD_estrella_mm"].iloc[-1]], [df.loc[ok, "fuerza_N"].iloc[-1]], color=col, s=36, zorder=5)

    ax2.set_xlabel("CTOD* en base inicial $a_0$ (mm)", fontsize=9.2, fontweight="bold", color=UDEC_AZUL)
    ax2.set_ylabel("Fuerza (N)", fontsize=9.2, fontweight="bold", color=UDEC_AZUL)
    ax2.set_xlim(-0.08, 5.2)
    ax2.set_ylim(0, 600)
    ax2.grid(color="#e6e8ec", lw=0.6)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper right")
    ax2.set_title("b) Descarga de fuerza frente a CTOD* (una probeta por grupo)", fontsize=10.0, fontweight="bold", color=UDEC_AZUL, loc="left", pad=8)

    guardar(fig, "F9_resumen_abertura_por_grupo")


if __name__ == "__main__":
    fig_f7_esquema_y_reales()
    fig_f8_tiempo_fuerza_y_abertura()
    fig_f9_resumen_abertura()
    print("Figuras F7, F8 y F9 generadas en:", OUT_DIR)
