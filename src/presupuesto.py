"""
Calibración del presupuesto del Bono Social Eléctrico.

A diferencia de la versión anterior, NO usa gasto eléctrico observado
(la ECV no lo contiene), sino una estimación operativa del consumo
eléctrico residencial:

    consumo_kwh_estimado = CONSUMO_BASE_KWH + CONSUMO_INCREMENTO_POR_MIEMBRO_KWH × (HX040 - 1)

con CONSUMO_BASE = 1.500 kWh y INCREMENTO = 600 kWh/miembro adicional.
Fuente: balance energético MITECO; consumo residencial medio ≈ 3.000 kWh/año
hogar tipo de 4 personas. Esta es la única aproximación posible sin gasto
eléctrico real, y se documenta explícitamente en el paper.

Funciones:
    descuento_por_categoria(categoria, anio) → float
    consumo_estimado_kwh(n_miembros) → float
    precio_pvpc_anual(anio) → float
    consumo_tope_subvencionable(categoria, n_menores=0) → float
    subsidio_anual_hogar(consumo, descuento, tope, precio) → float
    presupuesto_agregado_statu_quo(df, anio) → dict
    n_beneficiarios_dado_presupuesto(presupuesto, subsidio_medio) → int
    cargar_presupuesto_oficial(ruta) → DataFrame
    comparar_con_oficial(calculado, anio, oficial_df) → dict
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.constantes import (
    CONSUMO_BASE_KWH,
    CONSUMO_INCREMENTO_POR_MIEMBRO_KWH,
    CONSUMO_TOPE_KWH,
    DESCUENTO_BSE,
    PRECIO_KWH_PVPC,
    TOLERANCIA_DIVERGENCIA_PRESUPUESTO,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Descuentos y consumos
# ---------------------------------------------------------------------------
def descuento_por_categoria(categoria: str, anio: int) -> float:
    """Descuento del BSE para `categoria` en `anio`. RD 897/2017 y reformas."""
    if categoria not in DESCUENTO_BSE:
        raise KeyError(f"Categoría no soportada: {categoria}")
    if anio not in DESCUENTO_BSE[categoria]:
        raise KeyError(f"Año {anio} no registrado para {categoria}")
    return float(DESCUENTO_BSE[categoria][anio])


def consumo_estimado_kwh(n_miembros: int | float) -> float:
    """
    Estimación operativa del consumo eléctrico residencial anual.

    Consumo = CONSUMO_BASE + INCREMENTO_POR_MIEMBRO × (n_miembros - 1).

    Fuente: balance energético MITECO; consumo residencial medio ≈ 3.000
    kWh/año en hogar tipo de 4 personas, ≈1.500 kWh para hogar de 1 persona.
    """
    n = max(1.0, float(n_miembros) if pd.notna(n_miembros) else 1.0)
    return CONSUMO_BASE_KWH + CONSUMO_INCREMENTO_POR_MIEMBRO_KWH * (n - 1)


def precio_pvpc_anual(anio: int) -> float:
    """Precio medio anual del PVPC (€/kWh) — fuente OMIE/CNMC."""
    if anio not in PRECIO_KWH_PVPC:
        raise KeyError(f"Año {anio} no registrado en PRECIO_KWH_PVPC")
    return float(PRECIO_KWH_PVPC[anio])


def consumo_tope_subvencionable(categoria: str, n_menores: int = 0) -> float:
    """Tope (kWh/año) según RD 897/2017 Anexo I."""
    if categoria == "familia_numerosa":
        return float(CONSUMO_TOPE_KWH["familia_numerosa"])
    if categoria == "pensionista_min":
        return float(CONSUMO_TOPE_KWH["pensionista_min"])
    if categoria not in CONSUMO_TOPE_KWH:
        raise KeyError(f"Categoría no soportada: {categoria}")
    sub = CONSUMO_TOPE_KWH[categoria]
    if n_menores >= 2:
        return float(sub["2_menores"])
    if n_menores == 1:
        return float(sub["1_menor"])
    return float(sub["sin_menores"])


def subsidio_anual_hogar(
    consumo_kwh: float, descuento_pct: float, tope_kwh: float, precio_kwh: float
) -> float:
    """
    Subsidio anual: descuento × min(consumo, tope) × precio.
    """
    if any(pd.isna(x) for x in (consumo_kwh, descuento_pct, tope_kwh, precio_kwh)):
        return 0.0
    consumo_efectivo = min(max(consumo_kwh, 0.0), max(tope_kwh, 0.0))
    return float(descuento_pct * consumo_efectivo * precio_kwh)


# ---------------------------------------------------------------------------
# Categoría operativa (para asignar tope y descuento al hogar)
# ---------------------------------------------------------------------------
def _categoria_operativa(row: pd.Series) -> str:
    """Devuelve la categoría operativa más beneficiosa que cumple el hogar."""
    if row.get("pensionista_minimo", 0) == 1:
        return "pensionista_min"
    if row.get("familia_numerosa", 0) == 1:
        return "familia_numerosa"
    return "vulnerable"


def _subsidio_serie(df: pd.DataFrame, anio: int) -> pd.Series:
    """Subsidio anual aplicable a cada hogar si recibiera el bono ese año."""
    precio = precio_pvpc_anual(anio)
    descuento = descuento_por_categoria("vulnerable", anio)  # baseline operativo
    consumo = df["HX040"].fillna(1).apply(consumo_estimado_kwh).to_numpy()
    cat = df.apply(_categoria_operativa, axis=1)
    n_men = df.get("n_menores", pd.Series(0, index=df.index)).fillna(0).astype(int)
    topes = np.array([
        consumo_tope_subvencionable(c, m) for c, m in zip(cat, n_men)
    ])
    return pd.Series(
        np.minimum(consumo, topes) * descuento * precio,
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Presupuesto agregado statu quo
# ---------------------------------------------------------------------------
def presupuesto_agregado_statu_quo(df: pd.DataFrame, anio: int) -> dict:
    """
    Presupuesto del BSE en `anio` bajo el statu quo: suma ponderada de los
    subsidios sobre los hogares con `recibe_bono = 1`.

    Returns:
        dict con presupuesto_eur, n_beneficiarios, subsidio_medio.
    """
    sub = df[df["HB010"] == anio].copy()
    if sub.empty:
        raise ValueError(f"No hay datos del año {anio}")

    benef = sub[sub.get("recibe_bono", 0) == 1].copy()
    if benef.empty:
        return {"presupuesto_eur": 0.0, "n_beneficiarios": 0.0, "subsidio_medio": 0.0}

    subsidios = _subsidio_serie(benef, anio)
    pesos = benef["DB090"].to_numpy()

    presupuesto = float((subsidios.to_numpy() * pesos).sum())
    n_benef = float(pesos.sum())
    subsidio_medio = presupuesto / n_benef if n_benef > 0 else 0.0
    return {
        "presupuesto_eur": presupuesto,
        "n_beneficiarios": n_benef,
        "subsidio_medio": subsidio_medio,
    }


def n_beneficiarios_dado_presupuesto(
    presupuesto_eur: float, subsidio_medio: float
) -> int:
    """Estimación: nº de hogares que cabe en `presupuesto_eur` si subsidio medio es `subsidio_medio`."""
    if subsidio_medio <= 0:
        return 0
    return int(presupuesto_eur / subsidio_medio)


# ---------------------------------------------------------------------------
# Comparación con cifra oficial CNMC
# ---------------------------------------------------------------------------
def cargar_presupuesto_oficial(ruta: Path) -> pd.DataFrame:
    """Carga `data/external/presupuesto_oficial_anual.csv`."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"No encontrado: {ruta}")
    return pd.read_csv(ruta)


def comparar_con_oficial(
    presupuesto_calculado: float, anio: int, oficial_df: pd.DataFrame
) -> dict:
    """
    Compara `presupuesto_calculado` (en €) con la cifra oficial CNMC del año.

    Si la divergencia |Δ| / oficial > 30%, emite warning explícito (no falla
    la ejecución, se documenta en el paper).
    """
    fila = oficial_df[oficial_df["anio"] == anio]
    if fila.empty:
        log.warning("Sin cifra oficial para %d — no se puede comparar.", anio)
        return {"oficial_eur": float("nan"), "divergencia_rel": float("nan")}
    oficial = float(fila["presupuesto_oficial_eur"].iloc[0])
    if oficial <= 0:
        return {"oficial_eur": oficial, "divergencia_rel": float("nan")}
    div = (presupuesto_calculado - oficial) / oficial
    if abs(div) > TOLERANCIA_DIVERGENCIA_PRESUPUESTO:
        log.warning(
            "Año %d: divergencia entre presupuesto calculado (%.0f €) y oficial (%.0f €) = %.1f%% (>±30%%). Documentar en paper.",
            anio, presupuesto_calculado, oficial, div * 100,
        )
    return {"oficial_eur": oficial, "divergencia_rel": div}
