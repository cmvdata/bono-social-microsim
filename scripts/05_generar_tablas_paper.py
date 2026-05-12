"""
Genera las cinco tablas del paper en output/tablas/.

Tablas:
    1. tabla_1_descriptivas.csv
    2. tabla_2_replicacion_collado.csv (ya generada por 02_replicar_collado_martinez.py)
    3. tabla_3_resultados_simulacion.csv (5 escenarios × 3 años de análisis)
    4. tabla_4_distribucion_decil.csv
    5. tabla_5_diagnostico_pmt.csv (ya generada por 03_estimar_pmt.py)

Uso:
    python scripts/05_generar_tablas_paper.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eficiencia_targeting import distribucion_beneficio_decil  # noqa: E402
from src.estadistica_ponderada import percentil_ponderado  # noqa: E402
from src.focalizacion import comparar_escenarios  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def _media_ponderada(s: pd.Series, w: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce")
    w = pd.to_numeric(w, errors="coerce")
    valido = s.notna() & w.notna()
    if not valido.any():
        return float("nan")
    return float((s[valido] * w[valido]).sum() / w[valido].sum())


def tabla_1_descriptivas(df: pd.DataFrame) -> pd.DataFrame:
    """Estadísticos descriptivos por año (encuesta)."""
    filas = []
    for anio, g in df.groupby("HB010"):
        w = g["DB090"]
        filas.append({
            "anio_encuesta": anio,
            "anio_datos": anio - 1,
            "n_hogares_muestra": len(g),
            "n_hogares_ponderado": float(w.sum()),
            "renta_eq_mediana": percentil_ponderado(g["renta_equivalente"], w, 0.5),
            "renta_eq_p10": percentil_ponderado(g["renta_equivalente"], w, 0.1),
            "renta_eq_p90": percentil_ponderado(g["renta_equivalente"], w, 0.9),
            "tasa_recibe_bono": _media_ponderada(g["recibe_bono"].astype(float), w),
            "tasa_vulnerable": _media_ponderada(g["vulnerable"].astype(float), w),
            "tasa_familia_numerosa": _media_ponderada(g["familia_numerosa"].astype(float), w),
            "tasa_pensionista_min": _media_ponderada(g["pensionista_minimo"].astype(float), w),
            "tamano_hogar_medio": _media_ponderada(g["HX040"].astype(float), w),
        })
    return pd.DataFrame(filas)


def tabla_3_resultados_simulacion(
    df: pd.DataFrame, escenarios: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Resultados por escenario × año, comparación principal del paper."""
    filas = []
    for anio, _ in df.groupby("HB010"):
        df_a = comparar_escenarios(df, escenarios, int(anio))
        df_a["anio_datos"] = int(anio) - 1
        filas.append(df_a)
    return pd.concat(filas, ignore_index=True)


def tabla_4_distribucion_decil(
    df: pd.DataFrame, escenarios: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """% del beneficio total por decil de renta, por escenario × año."""
    filas = []
    for anio, _ in df.groupby("HB010"):
        for nombre, df_esc in escenarios.items():
            dist = distribucion_beneficio_decil(df, df_esc, int(anio))
            dist["escenario"] = nombre
            dist["anio_encuesta"] = int(anio)
            dist["anio_datos"] = int(anio) - 1
            filas.append(dist)
    return pd.concat(filas, ignore_index=True)


def main() -> int:
    panel_path = ROOT / "data" / "processed" / "ecv_panel.parquet"
    esc_path = ROOT / "data" / "processed" / "escenarios_consolidado.parquet"
    if not panel_path.exists() or not esc_path.exists():
        log.error("Faltan parquets de panel o escenarios.")
        return 1
    df = pd.read_parquet(panel_path)
    df_esc_total = pd.read_parquet(esc_path)
    escenarios = {n: g.drop(columns=["escenario"]) for n, g in df_esc_total.groupby("escenario")}

    salida = ROOT / "output" / "tablas"
    salida.mkdir(parents=True, exist_ok=True)

    t1 = tabla_1_descriptivas(df)
    t1.to_csv(salida / "tabla_1_descriptivas.csv", index=False)
    log.info("tabla_1_descriptivas (%d filas)", len(t1))

    t3 = tabla_3_resultados_simulacion(df, escenarios)
    t3.to_csv(salida / "tabla_3_resultados_simulacion.csv", index=False)
    log.info("tabla_3_resultados_simulacion (%d filas)", len(t3))

    t4 = tabla_4_distribucion_decil(df, escenarios)
    t4.to_csv(salida / "tabla_4_distribucion_decil.csv", index=False)
    log.info("tabla_4_distribucion_decil (%d filas)", len(t4))

    print()
    print("=== Tabla 3 (resumen 2023, datos 2022) ===")
    sub = t3[t3["anio"] == 2023].copy()
    sub.iloc[:, 2:5] = sub.iloc[:, 2:5].mul(100).round(2)
    print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
