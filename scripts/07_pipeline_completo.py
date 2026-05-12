"""
Pipeline reproducible completo.

Ejecuta secuencialmente:
    1. 01_construir_panel.py
    2. 01b_validacion_rapida.py     (si falla, parar)
    3. 02_replicar_collado_martinez.py  (GATE OBLIGATORIO ±2pp; si falla, parar)
    4. 03_estimar_pmt.py
    5. 04_simular_escenarios.py
    6. 05_generar_tablas_paper.py
    7. 06_generar_figuras_paper.py

Reporta tiempo de cada paso. Log en output/logs/ejecucion_pipeline.log.

Uso:
    python scripts/07_pipeline_completo.py
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "ejecucion_pipeline.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8", mode="w"), logging.StreamHandler()],
)
log = logging.getLogger(__name__)


PASOS = [
    ("01_construir_panel.py", "Construcción del panel ECV", True),
    ("01b_validacion_rapida.py", "Validación rápida pre-gate", True),
    ("02_replicar_collado_martinez.py", "Gate Collado-Martínez ±2pp", True),
    ("03_estimar_pmt.py", "Estimación PMT", True),
    ("04_simular_escenarios.py", "Microsimulación 5 escenarios", True),
    ("05_generar_tablas_paper.py", "Tablas del paper", True),
    ("06_generar_figuras_paper.py", "Figuras del paper", True),
]


def _ejecutar(script: str) -> tuple[int, float]:
    cmd = [sys.executable, str(ROOT / "scripts" / script)]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=ROOT)
    return res.returncode, time.time() - t0


def main() -> int:
    log.info("============= PIPELINE BSE — INICIO =============")
    t_total = time.time()
    for script, descripcion, parar_si_falla in PASOS:
        log.info("→ %s (%s)", script, descripcion)
        rc, dt = _ejecutar(script)
        log.info("← %s [%.1fs] rc=%d", script, dt, rc)
        if rc != 0 and parar_si_falla:
            log.error("Pipeline ABORTADO en %s", script)
            return rc
    log.info("============= PIPELINE BSE — FIN OK [%.1fs] =============", time.time() - t_total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
