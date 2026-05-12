"""
Errores de focalización del BSE.

Definiciones (ponderadas por DB090):
    - Vulnerable: renta_equivalente < P30 ponderado por año (ya construido en
      el panel como columna `vulnerable`).
    - Cobertura de vulnerables: % de vulnerables que reciben el BSE.
    - Error de inclusión (EI): % de beneficiarios que NO son vulnerables.
    - Error de exclusión (EE): % de vulnerables que NO reciben el BSE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _suma_ponderada(mask: pd.Series, pesos: pd.Series) -> float:
    return float((mask.astype(float) * pesos).sum())


def cobertura_vulnerables(
    beneficiarios: pd.Series,
    vulnerables: pd.Series,
    pesos: pd.Series,
) -> float:
    """Cobertura: vulnerables que reciben / vulnerables totales (ponderado)."""
    vuln = vulnerables.astype(bool)
    benef = beneficiarios.astype(int) == 1
    total = _suma_ponderada(vuln, pesos)
    if total <= 0:
        return float("nan")
    return _suma_ponderada(vuln & benef, pesos) / total


def error_inclusion(
    beneficiarios: pd.Series,
    vulnerables: pd.Series,
    pesos: pd.Series,
) -> float:
    """EI: beneficiarios no vulnerables / beneficiarios totales (ponderado)."""
    benef = beneficiarios.astype(int) == 1
    no_vuln = ~vulnerables.astype(bool)
    total = _suma_ponderada(benef, pesos)
    if total <= 0:
        return float("nan")
    return _suma_ponderada(benef & no_vuln, pesos) / total


def error_exclusion(
    beneficiarios: pd.Series,
    vulnerables: pd.Series,
    pesos: pd.Series,
) -> float:
    """EE: vulnerables no beneficiarios / vulnerables totales (ponderado)."""
    vuln = vulnerables.astype(bool)
    no_benef = beneficiarios.astype(int) != 1
    total = _suma_ponderada(vuln, pesos)
    if total <= 0:
        return float("nan")
    return _suma_ponderada(vuln & no_benef, pesos) / total


def comparar_escenarios(
    df_panel: pd.DataFrame,
    escenarios: dict[str, pd.DataFrame],
    anio: int,
) -> pd.DataFrame:
    """
    Tabla resumen por escenario para `anio`.

    Args:
        df_panel: panel hogar con columnas `vulnerable`, `DB090`, `HB030`,
            `HB010`.
        escenarios: dict {nombre_escenario: DataFrame con HB030, HB010,
            recibe_bono_simulado, descuento_anual}.
        anio: año a evaluar (HB010).

    Returns:
        DataFrame [escenario, anio, cobertura_vulnerables, error_inclusion,
        error_exclusion, n_beneficiarios, presupuesto_eur].
    """
    sub_panel = df_panel[df_panel["HB010"] == anio].copy()

    filas = []
    for nombre, df_esc in escenarios.items():
        df_esc_a = df_esc[df_esc["HB010"] == anio]
        merged = sub_panel.merge(
            df_esc_a[["HB030", "recibe_bono_simulado", "descuento_anual"]],
            on="HB030", how="left",
        )
        merged["recibe_bono_simulado"] = merged["recibe_bono_simulado"].fillna(0).astype(int)
        merged["descuento_anual"] = merged["descuento_anual"].fillna(0.0)

        pesos = merged["DB090"]
        vuln = merged["vulnerable"].astype(bool)
        benef = merged["recibe_bono_simulado"]

        cob = cobertura_vulnerables(benef, vuln, pesos)
        ei = error_inclusion(benef, vuln, pesos)
        ee = error_exclusion(benef, vuln, pesos)
        presupuesto = float((merged["descuento_anual"] * pesos).sum())
        n_benef = float((merged["recibe_bono_simulado"] * pesos).sum())

        filas.append({
            "escenario": nombre,
            "anio": anio,
            "cobertura_vulnerables": cob,
            "error_inclusion": ei,
            "error_exclusion": ee,
            "n_beneficiarios": n_benef,
            "presupuesto_eur": presupuesto,
        })

    return pd.DataFrame(filas)
