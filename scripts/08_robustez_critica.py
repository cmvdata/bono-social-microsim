"""
Robustez frente a la crítica externa del manuscrito BSE.

Reutiliza el MOTOR VALIDADO de src/targeting_budget_comparison.py (mismo
target vuln_any, mismas features, mismo coste heterogéneo, mismo presupuesto
de la tabla principal) y produce tres bloques:

    0. BASELINE  — reproduce el +5.8pp de la Tabla principal como auto-control.
    1. DROP-PL032 — quita `situacion_laboral_sustentador` (desempleo) del set
       de predictores y re-evalúa. Responde a la objeción del "caballo de Troya":
       si la ventaja sobrevive, la señal estructural NO es solo paro≈renta.
    2. TRAIN-2022 — entrena SOLO con la edición 2022 (la más lejana) y evalúa
       en 2025. Reduce el solape del panel rotativo de ~75% a ~25%. Acota
       empíricamente el leakage de la limitación 3.

Métrica primaria: AUC out-of-fold y AUC test (las que reporta el paper:
0.712 / 0.714). Métrica de política: cobertura/EI/EE bajo el MISMO presupuesto
que la Tabla principal (coste heterogéneo, opción b).

NO sobrescribe ninguna salida del paper. Escribe
output/tablas/tabla_robustez_critica.csv.

Uso:
    python scripts/08_robustez_critica.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.targeting_budget_comparison as tbc  # noqa: E402
from src.targeting_budget_comparison import (  # noqa: E402
    costos_heterogeneos_test,
    evaluar_escenario,
    train_pmt_oof,
)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TARGET = "vuln_any"
ANIO_TEST = 2025
PL032_FEATURE = "situacion_laboral_sustentador"


def _preparar_test(df: pd.DataFrame, budget_csv: Path):
    """Construye el subconjunto test 2025 + costes + presupuesto fijo."""
    test = df[df["HB010"] == ANIO_TEST].copy()
    costos = costos_heterogeneos_test(test, ANIO_TEST)
    w_test = pd.to_numeric(test["DB090"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    y_test = test["vuln_any"].astype(int).to_numpy()
    renta = pd.to_numeric(test["renta_equivalente"], errors="coerce").to_numpy()

    # Presupuesto exacto de la Tabla principal (escenario any, coste b)
    tab = pd.read_csv(budget_csv)
    budget = float(tab.loc[tab["scenario"] == "PMT-any-vs-any|b", "presupuesto_eur"].iloc[0])
    return test, costos, w_test, y_test, renta, budget


def _cobertura(scores, y, w, costos, budget, ascending):
    r = evaluar_escenario(scores, y, w, costos, budget, ascending)
    return r["Coverage"], r["EI"], r["EE"]


def main() -> int:
    panel = ROOT / "data" / "processed" / "ecv_panel.parquet"
    budget_csv = ROOT / "output" / "tablas" / "tabla_targeting_budget_comparison.csv"
    if not panel.exists() or not budget_csv.exists():
        log.error("Falta panel o tabla principal. Corre el pipeline primero.")
        return 1

    df = pd.read_parquet(panel)
    test, costos, w_test, y_test, renta, budget = _preparar_test(df, budget_csv)

    # Benchmark renta (constante en los tres bloques)
    cov_r, ei_r, ee_r = _cobertura(renta, y_test, w_test, costos, budget, ascending=True)

    filas = []

    def registrar(nombre, res):
        cov, ei, ee = _cobertura(res.test_scores, res.test_y, res.test_weights,
                                 costos, budget, ascending=False)
        filas.append({
            "bloque": nombre,
            "auc_oof": round(res.auc_oof, 4),
            "auc_test": round(res.auc_test, 4),
            "cobertura_pmt": round(100 * cov, 1),
            "cobertura_renta": round(100 * cov_r, 1),
            "delta_cobertura_pp": round(100 * (cov - cov_r), 1),
            "EI_pmt": round(100 * ei, 1),
            "EE_pmt": round(100 * ee, 1),
            "n_train": res.n_train,
        })
        log.warning("[%s] AUC oof=%.3f test=%.3f | cobertura PMT=%.1f%% vs renta=%.1f%% (Δ=%+.1fpp)",
                    nombre, res.auc_oof, res.auc_test, 100 * cov, 100 * cov_r, 100 * (cov - cov_r))

    # 0. BASELINE (auto-control: debe reproducir AUC 0.712/0.714 y Δ≈+5.8pp)
    registrar("0_baseline_13feat", train_pmt_oof(df, TARGET))

    # 1. DROP-PL032
    cat_original = tbc.FEATURES_CATEGORICAS
    tbc.FEATURES_CATEGORICAS = tuple(c for c in cat_original if c != PL032_FEATURE)
    try:
        registrar("1_drop_PL032", train_pmt_oof(df, TARGET))
    finally:
        tbc.FEATURES_CATEGORICAS = cat_original  # restaurar siempre

    # 2. TRAIN-2022 / TEST-2025 (solo edición más lejana)
    registrar("2_train2022_test2025", train_pmt_oof(df, TARGET, anios_train=(2022,)))

    out = pd.DataFrame(filas)
    salida = ROOT / "output" / "tablas" / "tabla_robustez_critica.csv"
    out.to_csv(salida, index=False)

    print()
    print("=" * 78)
    print("ROBUSTEZ FRENTE A LA CRÍTICA (target vuln_any, test 2025, coste het. b)")
    print("=" * 78)
    print(out.to_string(index=False))
    print()
    print(f"Presupuesto fijo (Tabla principal): {budget:,.0f} €")
    print(f"Salida → {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
