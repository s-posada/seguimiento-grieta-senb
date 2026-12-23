from pathlib import Path

import pandas as pd  # Tablas del ANOVA, Welch y Pearson calculadas por el cuaderno.


def decimal(valor, lugares=3):
    return f"{valor:.{lugares}f}".replace(".", ",")


def valor_p(valor):
    if valor < 0.001:
        return r"\(<0{,}001\)"
    return decimal(valor)


def tabla_csv(nombre, cantidad):
    tabla = pd.read_csv(Path("resultados") / nombre, sep=";", decimal=",", index_col=0)
    if len(tabla) != cantidad or tabla.isna().any().any():
        raise ValueError(f"No coincide la tabla {nombre}")
    return tabla


def escribir_apendice():
    anova = tabla_csv("anova_dos_factores.csv", 16)
    welch = tabla_csv("welch_entre_grupos.csv", 9)
    pearson = tabla_csv("correlacion_con_la_energia.csv", 5)
    bloques = tabla_csv("serie_preliminar_anova.csv", 5)

    etiquetas = {
        "Peak (N)": "Carga máxima (N)",
        "Tenacidad condicional con P_Q (MPa·√m)": r"\(\widehat K(P_Q)\) (\Kunit{})",
        "Pendiente inicial (N/mm)": "Pendiente inicial (N/mm)",
        "Bajada del cabezal en el peak (mm)": "Desplazamiento a carga máxima (mm)",
        "Energía antes del peak (mJ)": "Trabajo previo al máximo (mJ)",
        "Energía después del peak (mJ)": "Trabajo posterior al máximo (mJ)",
        "Energía total (mJ)": "Trabajo total (mJ)",
        "Tasa después del peak (mm/min)": "Tasa posterior al máximo (mm/min)",
        "Tasa uniendo aberturas (mm/min)": "Tasa con cierre (mm/min)",
        "Largo final (mm)": "Longitud final (mm)",
        "Largo final uniendo aberturas (mm)": "Longitud final con cierre (mm)",
        "Zona blanqueada (mm²)": r"Zona blanqueada (mm\(^2\))",
        "Energía por mm de grieta (mJ/mm)": "Trabajo por longitud (mJ/mm)",
        "Energía por mm uniendo aberturas (mJ/mm)": "Trabajo por longitud con cierre (mJ/mm)",
        "Desvío lateral (mm)": "Desvío lateral (mm)",
        "Fuerza con 1 mm de grieta (% del peak)": r"Fuerza a 1 mm (\% de la máxima)",
        "Bajada del cabezal al terminar (mm)": "Desplazamiento al terminar (mm)",
        "Pmax": r"\(P_{\max}\) (N)", "PQ": r"\(P_Q\) (N)",
        "KQ": r"\(\widehat K(P_Q)\) (\Kunit{})",
        "Kmax": r"\(\widehat K(P_{\max})\) (\Kunit{})",
        "razon": r"\(P_{\max}/P_Q\)",
    }

    def linea(nombre, numeros):
        return " & ".join([etiquetas[nombre], *numeros]) + r" \\"

    a = [linea(nombre, [*(valor_p(r[k]) for k in ("p_vapor", "p_recocido", "p_interaccion")),
                        decimal(r.efecto_vapor, 3), decimal(r.efecto_recocido, 3)])
         for nombre, r in anova.iterrows()]
    w = [linea(nombre, [valor_p(v) for v in r]) for nombre, r in welch.iterrows()]
    p = [linea(nombre, [decimal(r.iloc[0]), valor_p(r.iloc[1])])
         for nombre, r in pearson.iterrows()]
    b = [linea(nombre, [valor_p(r[k]) for k in ("p_vapor", "p_recocido", "p_interaccion", "p_placa")])
         for nombre, r in bloques.iterrows()]
    macros = {"filasAnovaCompleto": a, "filasWelch": w, "filasPearson": p, "filasBloques": b}
    tex = "\n".join(r"\newcommand{\%s}{%s}" % (nombre, "\n".join(filas))
                    for nombre, filas in macros.items())
    Path("cifras_apendice.tex").write_text(tex + "\n", encoding="utf-8")
    return {nombre: len(filas) for nombre, filas in macros.items()}


if __name__ == "__main__":
    print(escribir_apendice())
