"""
Construcción de variables derivadas a partir del panel ECV crudo.

Variables canónicas de la ECV (sin renombrar):
    HY020   renta disponible neta del hogar (€)
    HX240   unidades de consumo OECD modificada (NO es renta, viene del INE)
    HX040   tamaño del hogar (n.º miembros)
    HS022   recepción de bono social (1=Sí, 2=No)
    HS021   atrasos en pago de facturas (1=Sí una vez, 2=Sí varias, 3=No)
    HH050   capacidad para mantener vivienda con temperatura adecuada (1=Sí, 2=No)
    vhMATDEP indicador EU-SILC de privación material agregada (0/1; ≥4 ítems)
    DB090   factor de elevación
    DB040   CCAA
    DB100   urbanización
    HB010   año de la encuesta

Variables derivadas:
    renta_equivalente = HY020 / HX240
    decil_renta       (ponderado por DB090, año a año)
    vulnerable        renta_equivalente < P30 ponderado por año
    familia_numerosa  ≥3 hijos menores de 21
    pensionista_minimo aproximación con situación laboral del sustentador
    recibe_bono       HS022 binarizado
    no_calienta       HH050 == 2 (no puede mantener temperatura adecuada)
    atraso_facturas   HS021 ∈ {1,2} (uno o varios atrasos en últimos 12 meses)
    vuln_any          no_calienta OR atraso_facturas (target principal pivote)
    vuln_strict       no_calienta AND atraso_facturas (robustez interna)
    vuln_eurostat     vhMATDEP == 1 (robustez externa, comparable Eurostat)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.constantes import (
    CCAA_MACROZONAS,
    EDAD_HIJO_MAX,
    N_HIJOS_FAMILIA_NUMEROSA,
)
from src.estadistica_ponderada import (
    decil_ponderado,
    percentil_ponderado,
    winsorizar,
)
from src.presupuesto import consumo_estimado_kwh, precio_pvpc_anual

log = logging.getLogger(__name__)


def calcular_renta_equivalente(df: pd.DataFrame) -> pd.Series:
    """
    Renta equivalente = HY020 / HX240.

    HY020 es la renta disponible neta del hogar y HX240 son las unidades de
    consumo OECD modificada, ya calculadas por el INE. NO recalculamos UC.
    """
    hy = pd.to_numeric(df["HY020"], errors="coerce")
    hx = pd.to_numeric(df["HX240"], errors="coerce")
    return hy / hx.where(hx > 0)


def identificar_familia_numerosa(df: pd.DataFrame) -> pd.Series:
    """
    Aproximación operacional observable en la ECV.

    La definición legal completa (Ley 40/2003 de Protección a las Familias
    Numerosas, arts. 2.1 y 3) incluye categorías equiparadas que NO son
    observables en la ECV: discapacidad ≥33% de progenitores, estatus
    de huérfanos bajo tutela, codependencia económica entre adultos.

    Aproximación aplicada:
        ≥3 hijos menores de 21 años convivientes en el hogar.

    Esta limitación se documenta explícitamente en el paper. Coherente con
    la práctica de Collado y Martínez Jorge (2024), nota al pie 11.

    Args:
        df: panel hogar con columna `n_hijos_menores_21` (agregada del Tp).

    Returns:
        Serie booleana indexada como `df`.
    """
    n_hijos = df.get("n_hijos_menores_21", pd.Series(0, index=df.index)).fillna(0)
    return (n_hijos >= N_HIJOS_FAMILIA_NUMEROSA).astype(bool)


def identificar_pensionista_minimo(df: pd.DataFrame) -> pd.Series:
    """
    Aproximación operacional: sustentador en situación laboral 'jubilado'
    (PL031 = 5 o 6 según codificación ECV) y renta total bruta del hogar
    en el quintil inferior.

    No es la definición legal estricta (que requiere cuantía de pensión
    cercana al mínimo), pero es la mejor aproximación posible con la ECV.
    """
    if "situacion_laboral_sustentador" not in df.columns:
        return pd.Series(False, index=df.index)
    sit = pd.to_numeric(df["situacion_laboral_sustentador"], errors="coerce")
    edad = pd.to_numeric(df.get("edad_sustentador", 0), errors="coerce").fillna(0)
    # PL031: 1 trabaja TC, 2 trabaja TP, 3 desempleo, 4 estudiante, 5 jubilado
    # (varía por año; usamos sit ∈ {5, 6, 7} como proxy de jubilación/inactivo)
    es_jubilado = sit.isin([5, 6, 7]) | (edad >= 65)
    renta = pd.to_numeric(df["HY020"], errors="coerce")
    p25 = renta.quantile(0.25)
    return (es_jubilado & (renta <= p25)).astype(bool)


def construir_variables(df_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica las construcciones en orden:
        1. recibe_bono = HS022 binarizado.
        2. renta_equivalente = HY020 / HX240.
        3. winsorización p1-p99 ponderada por DB090, año a año.
        4. decil_renta ponderado por año.
        5. vulnerable = renta_equivalente < P30 ponderado por año.
        6. familia_numerosa.
        7. pensionista_minimo.
        8. ccaa_zona (macro-zona para reducir cardinalidad en PMT).

    Devuelve copia del panel con las columnas adicionales.
    """
    df = df_panel.copy()

    # 1. recibe_bono
    df["recibe_bono"] = df["HS022"].map({1: 1, 2: 0}).astype("Int64")

    # 2. renta equivalente cruda
    df["renta_equivalente_bruta"] = calcular_renta_equivalente(df)

    # 3. winsorización p1-p99 por año (ponderada por DB090)
    df["renta_equivalente"] = df["renta_equivalente_bruta"].copy()
    for anio, idx in df.groupby("HB010").groups.items():
        sub = df.loc[idx]
        df.loc[idx, "renta_equivalente"] = winsorizar(
            sub["renta_equivalente_bruta"], sub["DB090"], q_inf=0.01, q_sup=0.99
        )

    # 4. deciles por año
    df["decil_renta"] = decil_ponderado(
        df["renta_equivalente"], df["DB090"], anio=df["HB010"]
    )

    # 5. vulnerable = renta_eq < P30 ponderado por año
    df["vulnerable"] = 0
    for anio, idx in df.groupby("HB010").groups.items():
        sub = df.loc[idx]
        p30 = percentil_ponderado(sub["renta_equivalente"], sub["DB090"], q=0.30)
        df.loc[idx, "vulnerable"] = (sub["renta_equivalente"] < p30).astype(int).values
    df["vulnerable"] = df["vulnerable"].astype(int)

    # 5b. Targets alternativos de vulnerabilidad ENERGÉTICA observada
    # (pivote del paper: redefinir vulnerabilidad sin usar renta).
    # NaN se trata como NO vulnerable en cada componente (~0.1% de filas).
    if "HH050" in df.columns:
        df["no_calienta"] = (df["HH050"] == 2).astype(int)
    else:
        df["no_calienta"] = 0
    if "HS021" in df.columns:
        df["atraso_facturas"] = df["HS021"].isin([1, 2, 1.0, 2.0]).astype(int)
    else:
        df["atraso_facturas"] = 0
    df["vuln_any"] = ((df["no_calienta"] == 1) | (df["atraso_facturas"] == 1)).astype(int)
    df["vuln_strict"] = ((df["no_calienta"] == 1) & (df["atraso_facturas"] == 1)).astype(int)
    if "vhMATDEP" in df.columns:
        df["vuln_eurostat"] = (df["vhMATDEP"] == 1).astype(int)
    else:
        df["vuln_eurostat"] = 0

    # 5c. vuln_TEE — definición francesa Tasa de Esfuerzo Energético:
    # gasto energético estimado / renta equivalente > 10% AND renta_eq < P30.
    # Reutiliza el modelo de gasto de presupuesto.py (consumo×PVPC).
    consumo = df["HX040"].fillna(1).apply(consumo_estimado_kwh)
    precio = df["HB010"].map({a: precio_pvpc_anual(a) for a in df["HB010"].unique()})
    df["gasto_energ_estimado"] = (consumo * precio).astype(float)
    df["ratio_TEE"] = df["gasto_energ_estimado"] / df["renta_equivalente"].where(
        df["renta_equivalente"] > 0
    )
    df["vuln_TEE"] = ((df["ratio_TEE"] > 0.10) & (df["vulnerable"] == 1)).astype(int)

    # 6. familia numerosa
    df["familia_numerosa"] = identificar_familia_numerosa(df).astype(int)

    # 7. pensionista mínimo
    df["pensionista_minimo"] = identificar_pensionista_minimo(df).astype(int)

    # 8. ccaa_zona (macro-zona)
    if "DB040" in df.columns:
        df["ccaa_zona"] = df["DB040"].astype(str).str.strip().map(CCAA_MACROZONAS).fillna("otra")
    else:
        df["ccaa_zona"] = "desconocida"

    log.info(
        "Variables construidas: %d filas, deciles 1-%d, %d vulnerables (%.1f%%)",
        len(df),
        int(df["decil_renta"].max() if df["decil_renta"].notna().any() else 0),
        int(df["vulnerable"].sum()),
        100 * df["vulnerable"].mean(),
    )
    return df
