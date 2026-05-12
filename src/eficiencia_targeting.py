"""
Curva de eficiencia del targeting (gráfico estrella del paper).

Para cada escenario, traza la cobertura acumulada de vulnerables como
función del % de presupuesto utilizado. Se ordenan los hogares por la
prioridad del escenario (renta ascendente, probabilidad PMT descendente,
etc.) y se va sumando coste hasta cubrir cada % de presupuesto.

También calcula la distribución del beneficio por decil de renta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.presupuesto import _subsidio_serie


def curva_eficiencia(
    df: pd.DataFrame,
    score: pd.Series,
    presupuesto_total_eur: float,
    anio: int,
    n_puntos: int = 20,
) -> pd.DataFrame:
    """
    Construye la curva de eficiencia para un escenario.

    Args:
        df: panel hogar (todos los años; filtramos por `anio`).
        score: prioridad de asignación por hogar (mayor → primero asignado).
        presupuesto_total_eur: presupuesto agregado del statu quo en `anio`.
        anio: año a evaluar.
        n_puntos: número de puntos de la curva (5%, 10%, ..., 100%).

    Returns:
        DataFrame [pct_presupuesto, n_beneficiarios, cobertura_vulnerables,
        coste_acumulado_eur].
    """
    sub = df[df["HB010"] == anio].copy()
    pesos = sub["DB090"]
    vuln = sub["vulnerable"].astype(bool)

    subsidio = _subsidio_serie(sub, anio)
    sub["_subsidio_"] = subsidio.values
    sub["_coste_"] = sub["_subsidio_"] * pesos
    sub["_score_"] = score.reindex(sub.index).fillna(-np.inf).values

    df_ord = sub.sort_values("_score_", ascending=False, kind="mergesort").reset_index(drop=True)
    df_ord["_coste_acum_"] = df_ord["_coste_"].cumsum()
    df_ord["_n_acum_"] = df_ord["DB090"].cumsum()
    # cobertura acumulada: (vulnerables ponderados con score top-k) / (vulnerables totales)
    vuln_total = (vuln.astype(float) * pesos).sum()
    df_ord["_vuln_pesado_acum_"] = (
        (df_ord["vulnerable"].astype(float) * df_ord["DB090"]).cumsum()
    )

    pcts = np.linspace(1.0 / n_puntos, 1.0, n_puntos)
    filas = []
    for pct in pcts:
        presup = presupuesto_total_eur * pct
        # Buscamos el último índice cuyo coste acumulado ≤ presup
        mask = df_ord["_coste_acum_"] <= presup
        if mask.any():
            idx_max = mask[::-1].idxmax()
        else:
            idx_max = -1

        if idx_max >= 0:
            n_benef = float(df_ord.at[idx_max, "_n_acum_"])
            vuln_acum = float(df_ord.at[idx_max, "_vuln_pesado_acum_"])
            coste_real = float(df_ord.at[idx_max, "_coste_acum_"])
        else:
            n_benef = 0.0
            vuln_acum = 0.0
            coste_real = 0.0

        cobertura = vuln_acum / vuln_total if vuln_total > 0 else float("nan")
        filas.append({
            "pct_presupuesto": pct,
            "n_beneficiarios": n_benef,
            "cobertura_vulnerables": cobertura,
            "coste_acumulado_eur": coste_real,
        })
    return pd.DataFrame(filas)


def distribucion_beneficio_decil(
    df: pd.DataFrame, df_escenario: pd.DataFrame, anio: int
) -> pd.DataFrame:
    """
    % del presupuesto total que recibe cada decil de renta.

    Returns:
        DataFrame [decil, beneficio_total_eur, pct_beneficio_total,
        n_beneficiarios].
    """
    sub_panel = df[df["HB010"] == anio].copy()
    sub_esc = df_escenario[df_escenario["HB010"] == anio]
    merged = sub_panel.merge(
        sub_esc[["HB030", "recibe_bono_simulado", "descuento_anual"]],
        on="HB030", how="left",
    )
    merged["recibe_bono_simulado"] = merged["recibe_bono_simulado"].fillna(0).astype(int)
    merged["descuento_anual"] = merged["descuento_anual"].fillna(0.0)
    merged["coste_total_hogar"] = merged["descuento_anual"] * merged["DB090"]
    total = merged["coste_total_hogar"].sum()

    filas = []
    for d, g in merged.groupby("decil_renta", dropna=True):
        if pd.isna(d):
            continue
        coste = float(g["coste_total_hogar"].sum())
        n_b = float((g["recibe_bono_simulado"] * g["DB090"]).sum())
        filas.append({
            "decil": int(d),
            "beneficio_total_eur": coste,
            "pct_beneficio_total": coste / total if total > 0 else float("nan"),
            "n_beneficiarios": n_b,
        })
    return pd.DataFrame(filas).sort_values("decil").reset_index(drop=True)
