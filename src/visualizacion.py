"""
Funciones de visualización para las seis figuras del paper.

Estilo: blanco/gris + un único color de acento, fuente y elaboración propia
al pie. PNG con DPI ≥150.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACENTO = "#1f4e79"
ACENTO_2 = "#c0504d"
ACENTO_3 = "#7f7f7f"
PALETA = [ACENTO, ACENTO_2, ACENTO_3, "#9bbb59", "#8064a2", "#4bacc6"]


def aplicar_estilo() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": plt.cycler("color", PALETA),
    })


def pie_de_figura(ax, texto: str = "Fuente: ECV (INE). Elaboración propia.") -> None:
    ax.figure.text(0.01, 0.005, texto, fontsize=8, color="#444", ha="left")


# ---------------------------------------------------------------------------
def fig_1_evolucion_cobertura(df_ev: pd.DataFrame, salida: Path) -> None:
    """fig_1: tasa de recepción del BSE (HS022) por año."""
    aplicar_estilo()
    fig, ax = plt.subplots()
    ax.plot(df_ev["anio_datos"], df_ev["tasa_recibe_bono"] * 100,
            marker="o", color=ACENTO, label="Tasa de recepción BSE")
    ax.plot(df_ev["anio_datos"], df_ev["tasa_vulnerable"] * 100,
            marker="s", color=ACENTO_2, label="Tasa de hogares vulnerables (renta_eq < P30)")
    ax.set_xlabel("Año (datos)")
    ax.set_ylabel("Tasa (%)")
    ax.set_title("Evolución de la cobertura del BSE y de la población vulnerable")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", frameon=False)
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()


def fig_2_errores_focalizacion(df_resumen: pd.DataFrame, salida: Path) -> None:
    """fig_2: barras agrupadas EI/EE por escenario."""
    aplicar_estilo()
    fig, ax = plt.subplots()
    escenarios = df_resumen["escenario"].tolist()
    x = np.arange(len(escenarios))
    w = 0.4
    ax.bar(x - w / 2, df_resumen["error_inclusion"] * 100, w,
           label="Error de inclusión", color=ACENTO)
    ax.bar(x + w / 2, df_resumen["error_exclusion"] * 100, w,
           label="Error de exclusión", color=ACENTO_2)
    ax.set_xticks(x)
    ax.set_xticklabels(escenarios, rotation=20, ha="right")
    ax.set_ylabel("%")
    ax.set_title("Errores de focalización por escenario")
    ax.legend(frameon=False)
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()


def fig_3_curva_eficiencia(curvas: dict[str, pd.DataFrame], salida: Path) -> None:
    """fig_3: curva de eficiencia (gráfico estrella). 5 escenarios."""
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (nombre, df) in enumerate(curvas.items()):
        ax.plot(
            df["pct_presupuesto"] * 100,
            df["cobertura_vulnerables"] * 100,
            marker="o", markersize=4,
            label=nombre, color=PALETA[i % len(PALETA)],
        )
    ax.set_xlabel("% del presupuesto agregado")
    ax.set_ylabel("Cobertura acumulada de vulnerables (%)")
    ax.set_title("Curva de eficiencia del targeting")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(frameon=False, loc="lower right")
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()


def fig_4_distribucion_decil(df_decil: pd.DataFrame, salida: Path) -> None:
    """fig_4: % beneficio por decil de renta, escenarios agrupados."""
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(9, 5))
    escenarios = df_decil["escenario"].unique().tolist()
    deciles = sorted(df_decil["decil"].unique())
    w = 0.8 / len(escenarios)
    for i, esc in enumerate(escenarios):
        sub = df_decil[df_decil["escenario"] == esc].sort_values("decil")
        offset = (i - (len(escenarios) - 1) / 2) * w
        ax.bar(
            np.array(deciles) + offset,
            sub["pct_beneficio_total"] * 100, w,
            label=esc, color=PALETA[i % len(PALETA)],
        )
    ax.set_xticks(deciles)
    ax.set_xlabel("Decil de renta equivalente")
    ax.set_ylabel("% del beneficio total")
    ax.set_title("Distribución del beneficio por decil")
    ax.legend(frameon=False)
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()


def fig_5_mapa_ccaa_cobertura(df_ccaa: pd.DataFrame, salida: Path) -> None:
    """fig_5: barras por CCAA (alternativa al mapa cuando no hay shapefiles)."""
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(8, 7))
    df_ord = df_ccaa.sort_values("cobertura", ascending=True)
    ax.barh(df_ord["ccaa"], df_ord["cobertura"] * 100, color=ACENTO)
    ax.set_xlabel("Tasa de cobertura del BSE (%)")
    ax.set_title("Cobertura del bono social eléctrico por CCAA")
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()


def fig_6_radar(df_resumen: pd.DataFrame, salida: Path) -> None:
    """fig_6: radar plot (cobertura, 1−EI, 1−EE)."""
    aplicar_estilo()
    cats = ["Cobertura", "1 − EI", "1 − EE"]
    angulos = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
    angulos += angulos[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    for i, (_, fila) in enumerate(df_resumen.iterrows()):
        valores = [
            float(fila.get("cobertura_vulnerables", 0)),
            1 - float(fila.get("error_inclusion", 0)),
            1 - float(fila.get("error_exclusion", 0)),
        ]
        valores = [max(0.0, min(1.0, v if v == v else 0.0)) for v in valores]
        valores += valores[:1]
        ax.plot(angulos, valores, label=fila["escenario"], color=PALETA[i % len(PALETA)])
        ax.fill(angulos, valores, alpha=0.10, color=PALETA[i % len(PALETA)])
    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(cats)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"])
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.05), frameon=False)
    pie_de_figura(ax)
    plt.tight_layout()
    plt.savefig(salida, bbox_inches="tight")
    plt.close()
