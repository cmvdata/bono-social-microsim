"""
Estadística ponderada por factor de elevación: percentiles, deciles,
winsorización.

Es el módulo más sensible del proyecto: cualquier asimetría aquí distorsiona
todos los cálculos posteriores (umbrales, deciles, vulnerabilidad, calibración).

Convenciones:
    - q ∈ [0, 1] siempre (no en [0, 100]).
    - El método para el percentil ponderado es interpolación lineal sobre la
      CDF empírica ponderada, equivalente al algoritmo R-7 de Hyndman-Fan
      (1996) generalizado a pesos.
    - NaN en la serie o pesos ≤0 se ignoran.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Percentil ponderado
# ---------------------------------------------------------------------------
def percentil_ponderado(serie: pd.Series, pesos: pd.Series, q: float) -> float:
    """
    Percentil ponderado en [0, 1].

    Algoritmo:
        1. Eliminar NaN y pesos ≤0.
        2. Ordenar por valor.
        3. Construir la CDF empírica ponderada normalizada (acumular peso /
           peso total).
        4. Interpolación lineal entre el primer punto cuya CDF ≥ q y el
           previo (o devolver el extremo si q=0 o q=1).

    Validación:
        - q debe estar en [0, 1].
        - Devuelve NaN si no quedan datos válidos.

    Casos canónicos (cubiertos en tests):
        - serie [1,2,3,4], pesos [1,1,1,1], q=0.5 → 2.5
        - serie [1,2,3,4], pesos [0,0,1,1], q=0.5 → 3.5
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q debe estar en [0, 1], recibido {q}")

    s = pd.to_numeric(serie, errors="coerce").to_numpy(dtype=float)
    w = pd.to_numeric(pesos, errors="coerce").to_numpy(dtype=float)
    if len(s) != len(w):
        raise ValueError("serie y pesos deben tener la misma longitud")

    valido = np.isfinite(s) & np.isfinite(w) & (w > 0)
    s = s[valido]
    w = w[valido]
    if len(s) == 0:
        return float("nan")

    orden = np.argsort(s, kind="mergesort")
    s = s[orden]
    w = w[orden]

    w_total = w.sum()
    if w_total <= 0:
        return float("nan")

    # CDF empírica ponderada en posición de ORDEN ESTADÍSTICO i (R-7):
    #     p_i = (cum_w_i - 0.5*w_i) / (w_total - 0)
    # equivalente a la mediana de la distribución empírica con pesos.
    cum = np.cumsum(w)
    p = (cum - 0.5 * w) / w_total

    if q <= p[0]:
        return float(s[0])
    if q >= p[-1]:
        return float(s[-1])

    # Interpolación lineal entre p[i-1] y p[i] tales que p[i-1] ≤ q ≤ p[i]
    j = int(np.searchsorted(p, q, side="left"))
    p0, p1 = p[j - 1], p[j]
    s0, s1 = s[j - 1], s[j]
    if p1 == p0:
        return float(s0)
    return float(s0 + (s1 - s0) * (q - p0) / (p1 - p0))


def cuantiles_ponderados(serie: pd.Series, pesos: pd.Series, qs: list[float]) -> dict[float, float]:
    """Devuelve {q: percentil} para una lista de q."""
    return {q: percentil_ponderado(serie, pesos, q) for q in qs}


# ---------------------------------------------------------------------------
# Decil ponderado
# ---------------------------------------------------------------------------
def decil_ponderado(
    serie: pd.Series,
    pesos: pd.Series,
    anio: pd.Series | None = None,
) -> pd.Series:
    """
    Asigna decil ponderado (1-10) a cada observación.

    Si `anio` se especifica, calcula deciles año a año (NO en pool).
    Si `anio` es None, calcula deciles globales.

    Devuelve una Serie con el mismo índice que `serie`, dtype Int64
    (con NaN para observaciones inválidas).
    """
    s = pd.to_numeric(serie, errors="coerce")
    w = pd.to_numeric(pesos, errors="coerce")
    if len(s) != len(w):
        raise ValueError("serie y pesos deben tener la misma longitud")
    res = pd.Series(pd.NA, index=serie.index, dtype="Int64")

    if anio is None:
        grupos = [(None, serie.index)]
    else:
        a = pd.Series(anio.values, index=serie.index)
        grupos = [(g, idx) for g, idx in a.groupby(a).groups.items()]

    for _, idx in grupos:
        sub_s = s.loc[idx]
        sub_w = w.loc[idx]
        valido = sub_s.notna() & sub_w.notna() & (sub_w > 0)
        if valido.sum() == 0:
            continue
        ss = sub_s[valido]
        ww = sub_w[valido]
        bordes = [percentil_ponderado(ss, ww, q=k / 10) for k in range(1, 10)]
        bordes_arr = np.array(bordes, dtype=float)
        deciles = np.searchsorted(bordes_arr, ss.to_numpy(dtype=float), side="left") + 1
        deciles = np.clip(deciles, 1, 10)
        res.loc[ss.index] = pd.array(deciles, dtype="Int64")
    return res


# ---------------------------------------------------------------------------
# Winsorización
# ---------------------------------------------------------------------------
def winsorizar(
    serie: pd.Series,
    pesos: pd.Series,
    q_inf: float = 0.01,
    q_sup: float = 0.99,
) -> pd.Series:
    """
    Winsoriza la serie entre los percentiles `q_inf` y `q_sup` ponderados.

    Devuelve una copia de la serie con valores `< p_inf` reemplazados por
    `p_inf` y valores `> p_sup` reemplazados por `p_sup`.
    """
    if not 0.0 <= q_inf < q_sup <= 1.0:
        raise ValueError(f"se requiere 0 ≤ q_inf < q_sup ≤ 1; recibido ({q_inf}, {q_sup})")
    p_inf = percentil_ponderado(serie, pesos, q_inf)
    p_sup = percentil_ponderado(serie, pesos, q_sup)
    return serie.clip(lower=p_inf, upper=p_sup)
