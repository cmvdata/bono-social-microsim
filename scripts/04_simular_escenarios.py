"""
Microsimula los cinco escenarios de focalización del BSE para los años
2022-2025 (encuesta) y guarda data/processed/escenarios_consolidado.parquet.

Carga los modelos PMT entrenados por scripts/03_estimar_pmt.py y aplica el
percentil calibrado por scripts/02_replicar_collado_martinez.py para el
escenario híbrido.

Uso:
    python scripts/04_simular_escenarios.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constantes import EDICIONES_ECV  # noqa: E402
from src.modelo_pmt import (  # noqa: E402
    _ajustar_features,
    preparar_features_pmt_administrativo,
    preparar_features_pmt_ampliado,
)
from src.simulacion_escenarios import simular_todos_escenarios  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _scores_pmt(modelos_dict: dict, df: pd.DataFrame, especificacion: str) -> pd.Series:
    """Calcula scores de probabilidad PMT sobre todo el panel."""
    modelos = modelos_dict[especificacion]
    # El "mejor" puede ser de la otra especificación; aquí siempre tomamos el
    # logit de ESTA spec porque es el modelo de cabecera del paper.
    pipe = modelos["logit"]
    if especificacion == "PMT-A":
        X = preparar_features_pmt_administrativo(df)
    else:
        X = preparar_features_pmt_ampliado(df)
    _, X_imp = _ajustar_features(X)
    return pd.Series(pipe.predict_proba(X_imp)[:, 1], index=df.index)


def main() -> int:
    panel_path = ROOT / "data" / "processed" / "ecv_panel.parquet"
    if not panel_path.exists():
        log.error("Panel no encontrado en %s.", panel_path)
        return 1
    df = pd.read_parquet(panel_path)

    # Recuperar el percentil calibrado (mediano) del gate
    rep = pd.read_csv(ROOT / "output" / "tablas" / "tabla_2_replicacion_collado.csv")
    pct_calibrado = int(rep["percentil_optimo"].median())
    log.info("Percentil calibrado mediano: %d", pct_calibrado)

    pkl = ROOT / "data" / "processed" / "modelos_pmt.pkl"
    if not pkl.exists():
        log.error("Modelos PMT no encontrados (%s).", pkl)
        return 1
    with open(pkl, "rb") as f:
        modelos_dict = pickle.load(f)

    score_a = _scores_pmt(modelos_dict, df, "PMT-A")
    score_x = _scores_pmt(modelos_dict, df, "PMT-X")

    todas: list[pd.DataFrame] = []
    for anio in EDICIONES_ECV:
        log.info("Simulando edición ECV %d (datos %d)...", anio, anio - 1)
        out = simular_todos_escenarios(
            df, anio, score_a, score_x, percentil_calibrado=pct_calibrado
        )
        for _, dfe in out.items():
            todas.append(dfe)

    consolidado = pd.concat(todas, ignore_index=True)
    fichero_out = ROOT / "data" / "processed" / "escenarios_consolidado.parquet"
    consolidado.to_parquet(fichero_out, index=False)
    log.info("Escenarios consolidados → %s (%d filas)", fichero_out, len(consolidado))

    # Resumen rápido
    print()
    print("Resumen rápido por escenario × año (% recibe_bono_simulado):")
    print(
        consolidado.groupby(["escenario", "HB010"])["recibe_bono_simulado"]
        .mean().mul(100).round(2).unstack()
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
