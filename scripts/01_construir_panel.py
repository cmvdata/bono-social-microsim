"""
Construye el panel ECV 2022-2025 (encuesta) con datos REALES del INE,
aplica los filtros obligatorios (DB090>0, HY020>0, HX240>0), construye
variables derivadas y guarda data/processed/ecv_panel.parquet.

NO genera datos sintéticos. Si los CSV de data/raw/ecv_YYYY/ no existen,
falla con error claro.

Uso:
    python scripts/01_construir_panel.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.carga_datos import construir_panel_completo  # noqa: E402
from src.construccion_variables import construir_variables  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main() -> int:
    salida = ROOT / "data" / "processed"
    salida.mkdir(parents=True, exist_ok=True)

    log.info("Cargando panel ECV 2022-2025...")
    df = construir_panel_completo()
    log.info("Panel cargado: %d hogares en %d años", len(df), df["HB010"].nunique())

    log.info("Construyendo variables derivadas...")
    df = construir_variables(df)

    fichero = salida / "ecv_panel.parquet"
    df.to_parquet(fichero, index=False)
    log.info("Panel construido → %s", fichero)
    log.info("Resumen por año:")
    for anio, sub in df.groupby("HB010"):
        log.info(
            "  %d: n=%d, mediana renta_eq=%.0f €, %% vulnerable=%.1f%%, %% bono=%.1f%%",
            anio, len(sub),
            sub["renta_equivalente"].median(),
            100 * sub["vulnerable"].mean(),
            100 * sub["recibe_bono"].mean(),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
