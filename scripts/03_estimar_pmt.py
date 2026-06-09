"""
Estima los modelos PMT (PMT-A administrativo, PMT-X ampliado, tres algoritmos
cada uno), evalúa sobre la última edición ECV y guarda:

    - output/tablas/tabla_5_diagnostico_pmt.csv (8 filas: 6 modelos + 2 benchmarks)
    - data/processed/modelos_pmt.pkl (modelos entrenados para 04_simular_escenarios.py)

⚠️  DIAGNÓSTICO SECUNDARIO: entrena contra el target de RENTA (vulnerable =
renta < P30), que es tautológico (ver src/modelo_pmt.py). La tabla_5 que
genera NO se cita en el paper. El modelo TITULAR (target vuln_any energético,
renta prohibida) está en src/targeting_budget_comparison.py.

Uso:
    python scripts/03_estimar_pmt.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modelo_pmt import (  # noqa: E402
    diagnostico_completo_pmt,
    seleccionar_mejor_modelo,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main() -> int:
    panel_path = ROOT / "data" / "processed" / "ecv_panel.parquet"
    if not panel_path.exists():
        log.error("Panel no encontrado en %s.", panel_path)
        return 1
    df = pd.read_parquet(panel_path)

    salida_tab = ROOT / "output" / "tablas"
    salida_tab.mkdir(parents=True, exist_ok=True)
    salida_proc = ROOT / "data" / "processed"
    salida_proc.mkdir(parents=True, exist_ok=True)

    log.info("Diagnóstico PMT (train: 2022-2024, test: 2025)...")
    diag, modelos_a, modelos_x = diagnostico_completo_pmt(
        df, anios_train=(2022, 2023, 2024), anio_test=2025
    )

    fout = salida_tab / "tabla_5_diagnostico_pmt.csv"
    diag.to_csv(fout, index=False)
    log.info("Diagnóstico → %s", fout)
    print()
    print(diag.to_string(index=False))
    print()

    spec, alg, _ = seleccionar_mejor_modelo(diag, modelos_a, modelos_x, preferir_logit=True)
    log.info("Modelo de cabecera del paper: %s × %s", spec, alg)

    pkl = salida_proc / "modelos_pmt.pkl"
    with open(pkl, "wb") as f:
        pickle.dump({"PMT-A": modelos_a, "PMT-X": modelos_x, "mejor": (spec, alg)}, f)
    log.info("Modelos serializados → %s", pkl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
