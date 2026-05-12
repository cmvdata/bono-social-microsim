"""
Validación rápida pre-gate (Tarea 4 del prompt definitivo).

Verifica tres distribuciones que confirman la sanidad de la base:
    1. Mediana renta_equivalente ∈ [12.000, 22.000] € por año.
    2. Decil 1 < 5.000 €; decil 10 > 30.000 €.
    3. Tasa de hogares bajo P30 ≈ 30%.

Si los tres están en rango, los datos y la construcción están sanos.
Output: output/logs/validacion_rapida.log.

Uso:
    python scripts/01b_validacion_rapida.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constantes import (  # noqa: E402
    RANGO_DECIL_1_MAX,
    RANGO_DECIL_10_MIN,
    RANGO_VALIDO_MEDIANA_RENTA_EQ,
)
from src.estadistica_ponderada import percentil_ponderado  # noqa: E402

LOG_DIR = ROOT / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "validacion_rapida.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def main() -> int:
    panel = ROOT / "data" / "processed" / "ecv_panel.parquet"
    if not panel.exists():
        log.error("Panel no encontrado en %s. Ejecuta scripts/01_construir_panel.py primero.", panel)
        return 1
    df = pd.read_parquet(panel)

    log.info("============= VALIDACIÓN RÁPIDA =============")
    log.info("Panel: %d hogares × %d años", len(df), df["HB010"].nunique())

    todos_ok = True

    for anio, sub in df.groupby("HB010"):
        renta = sub["renta_equivalente"]
        pesos = sub["DB090"]

        mediana = percentil_ponderado(renta, pesos, q=0.50)
        d1 = percentil_ponderado(renta, pesos, q=0.10)
        d10_low = percentil_ponderado(renta, pesos, q=0.90)
        p30 = percentil_ponderado(renta, pesos, q=0.30)
        pct_bajo_p30 = (
            ((sub["renta_equivalente"] < p30).astype(float) * pesos).sum() / pesos.sum()
        ) * 100

        ok_med = RANGO_VALIDO_MEDIANA_RENTA_EQ[0] <= mediana <= RANGO_VALIDO_MEDIANA_RENTA_EQ[1]
        ok_d1 = d1 < RANGO_DECIL_1_MAX
        ok_d10 = d10_low > RANGO_DECIL_10_MIN
        ok_p30 = abs(pct_bajo_p30 - 30.0) < 3.0

        ok_ano = ok_med and ok_d1 and ok_d10 and ok_p30
        marca = "OK" if ok_ano else "FAIL"

        log.info(
            "Año %d [%s]: mediana=%.0f € (rango [%.0f, %.0f]: %s), "
            "p10=%.0f € (<%.0f: %s), p90=%.0f € (>%.0f: %s), "
            "%%<P30=%.2f%% (≈30%%: %s)",
            anio, marca,
            mediana, *RANGO_VALIDO_MEDIANA_RENTA_EQ, "OK" if ok_med else "FAIL",
            d1, RANGO_DECIL_1_MAX, "OK" if ok_d1 else "FAIL",
            d10_low, RANGO_DECIL_10_MIN, "OK" if ok_d10 else "FAIL",
            pct_bajo_p30, "OK" if ok_p30 else "FAIL",
        )

        todos_ok &= ok_ano

    log.info("=============================================")
    if todos_ok:
        log.info("VALIDACIÓN RÁPIDA: OK — distribuciones razonables. Continuar con el gate.")
        return 0
    log.error("VALIDACIÓN RÁPIDA: FAIL — depurar antes del gate.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
