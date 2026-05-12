"""
Microsimulación de los cinco escenarios de focalización del BSE:

    1. Statu quo (HS022 = 1).
    2. Renta pura: top N por menor renta_equivalente.
    3a. PMT-A: top N por mayor probabilidad PMT-A (sin renta).
    3b. PMT-X: top N por mayor probabilidad PMT-X (con decil renta).
    4. Híbrido: criterios actuales + tope renta P50 para familia numerosa.

Cada función devuelve un DataFrame con:
    [HB030, HB010, recibe_bono_simulado, descuento_anual, escenario].

Regla de cierre operativa: ordenar candidatos por la prioridad del escenario
y asignar hogares hasta agotar el presupuesto observado del statu quo.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.elegibilidad_bse import aplicar_umbral_calibrado
from src.estadistica_ponderada import percentil_ponderado
from src.presupuesto import (
    _subsidio_serie,
    presupuesto_agregado_statu_quo,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regla de cierre presupuestaria
# ---------------------------------------------------------------------------
def _aplicar_regla_cierre(
    df_anio: pd.DataFrame,
    score: pd.Series,
    presupuesto_eur: float,
    subsidio: pd.Series,
) -> pd.Series:
    """
    Asigna recibe=1 a los hogares con mayor `score` hasta agotar
    `presupuesto_eur`. Devuelve serie booleana indexada como `df_anio`.

    El coste del hogar i en el presupuesto es subsidio_i × DB090_i.
    """
    df = df_anio.copy()
    df["_score_"] = pd.to_numeric(score.reindex(df.index), errors="coerce").fillna(-np.inf).values
    df["_subsidio_"] = subsidio.reindex(df.index).values
    df["_coste_"] = df["_subsidio_"] * df["DB090"]

    df_ord = df.sort_values("_score_", ascending=False, kind="mergesort")
    acumulado = df_ord["_coste_"].cumsum()
    sel_estrictos = (acumulado <= presupuesto_eur)
    # Permitir un hogar adicional para no quedarse muy corto
    if not sel_estrictos.iloc[-1]:
        primer_no_seleccionado = (~sel_estrictos).idxmax()
        sel_estrictos.loc[primer_no_seleccionado] = True
    res = pd.Series(False, index=df.index)
    res.loc[df_ord.index] = sel_estrictos.values
    return res


# ---------------------------------------------------------------------------
# Escenarios
# ---------------------------------------------------------------------------
def escenario_statu_quo(df: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Statu quo: beneficiarios = HS022 = 1."""
    sub = df[df["HB010"] == anio].copy()
    subsidio = _subsidio_serie(sub, anio)
    recibe = sub["recibe_bono"].fillna(0).astype(int).to_numpy()
    return pd.DataFrame({
        "HB030": sub["HB030"].values,
        "HB010": anio,
        "recibe_bono_simulado": recibe,
        "descuento_anual": np.where(recibe == 1, subsidio.values, 0.0),
        "escenario": "statu_quo",
    })


def escenario_renta_pura(
    df: pd.DataFrame, anio: int, presupuesto_eur: float
) -> pd.DataFrame:
    """Top N por menor renta equivalente."""
    sub = df[df["HB010"] == anio].copy()
    subsidio = _subsidio_serie(sub, anio)
    score = -sub["renta_equivalente"].fillna(np.inf)
    sel = _aplicar_regla_cierre(sub, score, presupuesto_eur, subsidio)
    recibe = sel.astype(int).to_numpy()
    return pd.DataFrame({
        "HB030": sub["HB030"].values,
        "HB010": anio,
        "recibe_bono_simulado": recibe,
        "descuento_anual": np.where(recibe == 1, subsidio.values, 0.0),
        "escenario": "renta_pura",
    })


def escenario_pmt(
    df: pd.DataFrame,
    anio: int,
    score_pmt: pd.Series,
    presupuesto_eur: float,
    nombre: str,
) -> pd.DataFrame:
    """Top N por mayor probabilidad PMT (PMT-A o PMT-X)."""
    sub = df[df["HB010"] == anio].copy()
    subsidio = _subsidio_serie(sub, anio)
    sel = _aplicar_regla_cierre(sub, score_pmt, presupuesto_eur, subsidio)
    recibe = sel.astype(int).to_numpy()
    return pd.DataFrame({
        "HB030": sub["HB030"].values,
        "HB010": anio,
        "recibe_bono_simulado": recibe,
        "descuento_anual": np.where(recibe == 1, subsidio.values, 0.0),
        "escenario": nombre,
    })


def escenario_hibrido(
    df: pd.DataFrame, anio: int, percentil_calibrado: int = 25
) -> pd.DataFrame:
    """
    Escenario híbrido (Collado-Martínez 2024):
        elegibles del BSE actual + tope de renta P50 para familia numerosa.

    Operativamente:
        - elegibles_calibrados (regla proxy del gate, percentil_calibrado).
        - familia_numerosa SOLO si renta_equivalente <= P50 nacional.
        - pensionista_minimo (sin filtro extra).

    Asignación dentro del presupuesto del statu quo, ordenando por menor
    renta_equivalente entre los elegibles.
    """
    sub = df[df["HB010"] == anio].copy()
    subsidio = _subsidio_serie(sub, anio)

    elegible_renta = aplicar_umbral_calibrado(sub, percentil_calibrado, factor_tamano=0.0)
    p50 = percentil_ponderado(sub["renta_equivalente"], sub["DB090"], q=0.50)
    fn_capada = (sub.get("familia_numerosa", 0).astype(bool)) & (sub["renta_equivalente"] <= p50)
    pens = sub.get("pensionista_minimo", 0).astype(bool)

    elegible = elegible_renta | fn_capada | pens
    score = pd.Series(
        np.where(elegible, -sub["renta_equivalente"].fillna(np.inf), -np.inf),
        index=sub.index,
    )
    presupuesto_sq = presupuesto_agregado_statu_quo(df, anio)["presupuesto_eur"]
    sel = _aplicar_regla_cierre(sub, score, presupuesto_sq, subsidio)
    recibe = sel.astype(int).to_numpy()
    return pd.DataFrame({
        "HB030": sub["HB030"].values,
        "HB010": anio,
        "recibe_bono_simulado": recibe,
        "descuento_anual": np.where(recibe == 1, subsidio.values, 0.0),
        "escenario": "hibrido",
    })


# ---------------------------------------------------------------------------
# Orquestador
# ---------------------------------------------------------------------------
def simular_todos_escenarios(
    df: pd.DataFrame,
    anio: int,
    score_pmt_a: pd.Series | None = None,
    score_pmt_x: pd.Series | None = None,
    percentil_calibrado: int = 25,
) -> dict[str, pd.DataFrame]:
    """
    Ejecuta los cinco escenarios para `anio` y devuelve dict.
    El presupuesto se calibra al observado del statu quo.
    """
    info = presupuesto_agregado_statu_quo(df, anio)
    presupuesto = info["presupuesto_eur"]
    log.info(
        "Año %d → presupuesto statu quo: %.0f € (%.0f beneficiarios ponderados)",
        anio, presupuesto, info["n_beneficiarios"],
    )

    out: dict[str, pd.DataFrame] = {}
    out["statu_quo"] = escenario_statu_quo(df, anio)
    out["renta_pura"] = escenario_renta_pura(df, anio, presupuesto)
    out["hibrido"] = escenario_hibrido(df, anio, percentil_calibrado)
    if score_pmt_a is not None:
        out["pmt_administrativo"] = escenario_pmt(
            df, anio, score_pmt_a, presupuesto, "pmt_administrativo"
        )
    if score_pmt_x is not None:
        out["pmt_ampliado"] = escenario_pmt(
            df, anio, score_pmt_x, presupuesto, "pmt_ampliado"
        )
    return out
