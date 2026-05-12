"""
Genera las seis figuras del paper en output/figuras/ (PNG, DPI ≥150).

Uso:
    python scripts/06_generar_figuras_paper.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constantes import CCAA_CODIGOS  # noqa: E402
from src.eficiencia_targeting import curva_eficiencia  # noqa: E402
from src.focalizacion import comparar_escenarios  # noqa: E402
from src.modelo_pmt import (  # noqa: E402
    _ajustar_features,
    preparar_features_pmt_administrativo,
    preparar_features_pmt_ampliado,
)
from src.presupuesto import presupuesto_agregado_statu_quo  # noqa: E402
from src.visualizacion import (  # noqa: E402
    fig_1_evolucion_cobertura,
    fig_2_errores_focalizacion,
    fig_3_curva_eficiencia,
    fig_4_distribucion_decil,
    fig_5_mapa_ccaa_cobertura,
    fig_6_radar,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# Año de análisis principal del paper: 2023 (datos 2022, año central de Collado)
ANIO_PRINCIPAL = 2023


def main() -> int:
    panel_path = ROOT / "data" / "processed" / "ecv_panel.parquet"
    esc_path = ROOT / "data" / "processed" / "escenarios_consolidado.parquet"
    if not panel_path.exists() or not esc_path.exists():
        log.error("Faltan parquets de panel o escenarios.")
        return 1
    df = pd.read_parquet(panel_path)
    df_esc_total = pd.read_parquet(esc_path)
    escenarios = {n: g.drop(columns=["escenario"]) for n, g in df_esc_total.groupby("escenario")}

    salida = ROOT / "output" / "figuras"
    salida.mkdir(parents=True, exist_ok=True)
    salida_tab = ROOT / "output" / "tablas"

    # ---------- Fig 1 ----------
    t1 = pd.read_csv(salida_tab / "tabla_1_descriptivas.csv")
    fig_1_evolucion_cobertura(t1, salida / "fig_1_evolucion_cobertura_BSE.png")
    log.info("fig_1 guardada")

    # ---------- Fig 2 ----------
    df_resumen = comparar_escenarios(df, escenarios, ANIO_PRINCIPAL)
    fig_2_errores_focalizacion(df_resumen, salida / "fig_2_errores_focalizacion.png")
    log.info("fig_2 guardada")

    # ---------- Fig 3 — curva de eficiencia (gráfico estrella) ----------
    pkl = ROOT / "data" / "processed" / "modelos_pmt.pkl"
    score_a = score_x = None
    if pkl.exists():
        with open(pkl, "rb") as f:
            mods = pickle.load(f)
        for spec, var in [("PMT-A", "score_a"), ("PMT-X", "score_x")]:
            modelos = mods[spec]
            pipe = modelos["logit"]
            X = (preparar_features_pmt_administrativo if spec == "PMT-A"
                 else preparar_features_pmt_ampliado)(df)
            _, X_imp = _ajustar_features(X)
            score = pd.Series(pipe.predict_proba(X_imp)[:, 1], index=df.index)
            if spec == "PMT-A":
                score_a = score
            else:
                score_x = score

    info_sq = presupuesto_agregado_statu_quo(df, ANIO_PRINCIPAL)
    presup_total = info_sq["presupuesto_eur"]

    score_sq = pd.Series(
        np.where(df["recibe_bono"].fillna(0).astype(int) == 1, 1.0, 0.0),
        index=df.index,
    )
    score_renta = -df["renta_equivalente"].fillna(np.inf)

    curvas = {
        "statu_quo": curva_eficiencia(df, score_sq, presup_total, ANIO_PRINCIPAL),
        "renta_pura": curva_eficiencia(df, score_renta, presup_total, ANIO_PRINCIPAL),
    }
    if score_a is not None:
        curvas["pmt_administrativo"] = curva_eficiencia(df, score_a, presup_total, ANIO_PRINCIPAL)
    if score_x is not None:
        curvas["pmt_ampliado"] = curva_eficiencia(df, score_x, presup_total, ANIO_PRINCIPAL)

    # Híbrido: usar el percentil calibrado y mapear a un score (renta entre elegibles)
    rep = pd.read_csv(ROOT / "output" / "tablas" / "tabla_2_replicacion_collado.csv")
    pct = int(rep["percentil_optimo"].median())
    from src.elegibilidad_bse import aplicar_umbral_calibrado
    elegibles = aplicar_umbral_calibrado(df, pct)
    score_hibrido = pd.Series(
        np.where(elegibles, -df["renta_equivalente"].fillna(np.inf), -np.inf),
        index=df.index,
    )
    curvas["hibrido"] = curva_eficiencia(df, score_hibrido, presup_total, ANIO_PRINCIPAL)

    fig_3_curva_eficiencia(curvas, salida / "fig_3_curva_eficiencia_targeting.png")
    log.info("fig_3 (gráfico estrella) guardada")

    # Guardar curvas en CSV para que el paper cite del CSV
    df_curvas = pd.concat(
        [c.assign(escenario=nombre) for nombre, c in curvas.items()],
        ignore_index=True,
    )
    df_curvas.to_csv(salida_tab / "tabla_curva_eficiencia.csv", index=False)

    # ---------- Fig 4 ----------
    t4 = pd.read_csv(salida_tab / "tabla_4_distribucion_decil.csv")
    sub = t4[t4["anio_encuesta"] == ANIO_PRINCIPAL]
    fig_4_distribucion_decil(sub, salida / "fig_4_distribucion_beneficio_decil.png")
    log.info("fig_4 guardada")

    # ---------- Fig 5 ----------
    sub_anio = df[df["HB010"] == ANIO_PRINCIPAL]
    cob_ccaa = []
    for cod in sorted(sub_anio["DB040"].dropna().unique()):
        g = sub_anio[sub_anio["DB040"] == cod]
        w = g["DB090"]
        if w.sum() <= 0:
            continue
        cobertura = float((g["recibe_bono"].astype(float) * w).sum() / w.sum())
        cob_ccaa.append({
            "ccaa_codigo": str(cod).strip(),
            "ccaa": CCAA_CODIGOS.get(str(cod).strip(), str(cod)),
            "cobertura": cobertura,
        })
    df_ccaa = pd.DataFrame(cob_ccaa)
    df_ccaa.to_csv(salida_tab / "tabla_cobertura_ccaa.csv", index=False)
    fig_5_mapa_ccaa_cobertura(df_ccaa, salida / "fig_5_mapa_ccaa_cobertura.png")
    log.info("fig_5 guardada")

    # ---------- Fig 6 ----------
    fig_6_radar(df_resumen, salida / "fig_6_comparacion_escenarios_radar.png")
    log.info("fig_6 guardada")

    log.info("6 figuras generadas en %s", salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
