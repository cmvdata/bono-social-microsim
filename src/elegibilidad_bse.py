"""
Calibración del umbral de elegibilidad del BSE.

La ECV no permite aplicar la regla legal exacta del BSE (renta equivalente
< K × IPREM ajustado por composición), porque la elegibilidad legal usa
renta del año previo al de la solicitud, decisiones administrativas y
multiplicadores variables. En su lugar, calibramos un umbral por percentil
de renta equivalente + factor de escalado por tamaño del hogar, de modo que
la cobertura simulada iguale la cobertura nacional observada por
Collado-Martínez (2024) ± 2pp.

Esta es la lógica de la "regla proxy calibrada" que se documenta en el paper.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.estadistica_ponderada import percentil_ponderado

log = logging.getLogger(__name__)


def calibrar_umbral_elegibilidad(
    df: pd.DataFrame,
    cobertura_objetivo: float,
    anio: int,
    rango_percentiles: tuple[int, int] = (15, 35),
    factor_tamano: float = 0.0,
) -> dict:
    """
    Calibra el umbral por percentil de renta equivalente, buscando igualar
    `cobertura_objetivo`.

    El umbral efectivo de cada hogar es:

        umbral_eficaz_i = umbral_base × (1 + factor_tamano × (HX040_i - 1))

    NOTA METODOLÓGICA. La renta equivalente (HY020/HX240) ya está
    normalizada por unidades de consumo OECD. Aplicar un `factor_tamano > 0`
    sobre ella sería doble corrección por tamaño y produce sobrecobertura
    sistemática (≈+16 pp respecto a Collado-Martínez). Por eso el default
    es `factor_tamano = 0.0` y la regla proxy queda como
    `renta_equivalente < Pn ponderado por año`. Si se quisiera respetar la
    regla legal del BSE (K × IPREM sobre renta total), habría que aplicarla
    a HY020 directamente, no a la renta equivalente.

    Args:
        df: panel hogar con renta_equivalente, DB090, HX040, HB010.
        cobertura_objetivo: cobertura nacional (proporción) a igualar.
        anio: año del análisis (HB010).
        rango_percentiles: percentiles base a probar (inclusive).
        factor_tamano: incremento del umbral por miembro adicional.

    Returns:
        dict con percentil_optimo, umbral_base_eur, cobertura_simulada,
        diferencia_pp y la tabla completa de iteraciones.
    """
    df_anio = df[df["HB010"] == anio].copy()
    if df_anio.empty:
        raise ValueError(f"No hay observaciones para anio={anio}")

    resultados = []
    for p in range(rango_percentiles[0], rango_percentiles[1] + 1):
        umbral_base = percentil_ponderado(
            df_anio["renta_equivalente"], df_anio["DB090"], q=p / 100
        )
        umbral_efectivo = umbral_base * (
            1 + factor_tamano * (df_anio["HX040"].astype(float) - 1)
        )
        elegible = df_anio["renta_equivalente"] < umbral_efectivo
        cobertura = float(
            (elegible.astype(float) * df_anio["DB090"]).sum() / df_anio["DB090"].sum()
        )
        resultados.append({
            "percentil": p,
            "umbral_base_eur": float(umbral_base),
            "cobertura_simulada": cobertura,
            "diferencia_pp": (cobertura - cobertura_objetivo) * 100,
        })

    df_res = pd.DataFrame(resultados)
    optimo_idx = df_res["diferencia_pp"].abs().idxmin()
    fila = df_res.loc[optimo_idx]

    return {
        "anio": anio,
        "percentil_optimo": int(fila["percentil"]),
        "umbral_base_eur": float(fila["umbral_base_eur"]),
        "cobertura_objetivo": cobertura_objetivo,
        "cobertura_simulada": float(fila["cobertura_simulada"]),
        "diferencia_pp": float(fila["diferencia_pp"]),
        "factor_tamano": factor_tamano,
        "tabla_completa": df_res,
    }


def aplicar_umbral_calibrado(
    df: pd.DataFrame, percentil: int, factor_tamano: float = 0.0
) -> pd.Series:
    """
    Aplica el umbral calibrado año a año, devolviendo serie booleana.

    Args:
        df: panel hogar con renta_equivalente, DB090, HX040, HB010.
        percentil: percentil base (1-99).
        factor_tamano: incremento del umbral por miembro adicional.

    Returns:
        Serie booleana indexada como `df` (True = elegible por la regla
        proxy calibrada).
    """
    res = pd.Series(False, index=df.index)
    for anio, idx in df.groupby("HB010").groups.items():
        sub = df.loc[idx]
        umbral_base = percentil_ponderado(
            sub["renta_equivalente"], sub["DB090"], q=percentil / 100
        )
        umbral_eficaz = umbral_base * (
            1 + factor_tamano * (sub["HX040"].astype(float) - 1)
        )
        res.loc[idx] = (sub["renta_equivalente"] < umbral_eficaz).values
    return res
