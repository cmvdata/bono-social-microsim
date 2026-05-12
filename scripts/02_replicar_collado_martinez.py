"""
Gate obligatorio: replicación de la cobertura del BSE de Collado-Martínez 2024.

Calibra el umbral de elegibilidad (percentil base + factor de tamaño) para
cada año del panel, igualando la cobertura nacional objetivo:
    - datos 2021 (encuesta 2022): 23,2%
    - datos 2022 (encuesta 2023): 24,5%
    - datos 2023 (encuesta 2024): 24,8% (extrapolación)

Si alguna diferencia supera ±2pp en valor absoluto, el script falla con
sys.exit(1) e imprime el diagnóstico. Si todas pasan, escribe
output/tablas/tabla_2_replicacion_collado.csv.

Uso:
    python scripts/02_replicar_collado_martinez.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constantes import (  # noqa: E402
    COBERTURA_COLLADO_MARTINEZ,
    TOLERANCIA_REPLICACION_PP,
)
from src.elegibilidad_bse import calibrar_umbral_elegibilidad  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# Mapeo: año de encuesta (HB010) → año de datos (HB010 - 1)
EDICION_A_ANIO_DATOS = {2022: 2021, 2023: 2022, 2024: 2023}


def main() -> int:
    panel_path = ROOT / "data" / "processed" / "ecv_panel.parquet"
    if not panel_path.exists():
        log.error("Panel no encontrado en %s. Ejecuta 01_construir_panel.py.", panel_path)
        return 1
    df = pd.read_parquet(panel_path)

    salida = ROOT / "output" / "tablas"
    salida.mkdir(parents=True, exist_ok=True)

    filas = []
    detalle_iteraciones = []
    fallos: list[dict] = []

    for edicion, anio_datos in EDICION_A_ANIO_DATOS.items():
        if anio_datos not in COBERTURA_COLLADO_MARTINEZ:
            continue
        objetivo = COBERTURA_COLLADO_MARTINEZ[anio_datos]
        log.info(
            "ECV %d (datos %d): calibrando contra objetivo Collado %.1f%%...",
            edicion, anio_datos, objetivo * 100,
        )
        res = calibrar_umbral_elegibilidad(
            df, cobertura_objetivo=objetivo, anio=edicion,
        )
        log.info(
            "  → percentil óptimo=%d, umbral=%.0f €, cobertura simulada=%.1f%%, diferencia=%.2f pp",
            res["percentil_optimo"], res["umbral_base_eur"],
            res["cobertura_simulada"] * 100, res["diferencia_pp"],
        )

        dentro = abs(res["diferencia_pp"]) <= TOLERANCIA_REPLICACION_PP
        fila = {
            "anio_datos": anio_datos,
            "anio_encuesta": edicion,
            "cobertura_objetivo": objetivo,
            "percentil_optimo": res["percentil_optimo"],
            "umbral_base_eur": res["umbral_base_eur"],
            "cobertura_simulada": res["cobertura_simulada"],
            "diferencia_pp": res["diferencia_pp"],
            "dentro_tolerancia": dentro,
        }
        filas.append(fila)
        if not dentro:
            fallos.append({**fila, "tabla_iteraciones": res["tabla_completa"]})

        # Guardar tabla detallada por año
        tabla_iters = res["tabla_completa"].copy()
        tabla_iters["anio_encuesta"] = edicion
        tabla_iters["anio_datos"] = anio_datos
        detalle_iteraciones.append(tabla_iters)

    df_tabla = pd.DataFrame(filas)
    fout = salida / "tabla_2_replicacion_collado.csv"
    df_tabla.to_csv(fout, index=False)
    log.info("Tabla de replicación → %s", fout)
    print()
    print(df_tabla.to_string(index=False))
    print()

    df_detalle = pd.concat(detalle_iteraciones, ignore_index=True)
    fout_det = salida / "tabla_2_iteraciones_calibracion.csv"
    df_detalle.to_csv(fout_det, index=False)
    log.info("Detalle de iteraciones → %s", fout_det)

    if fallos:
        log.error(
            "GATE FALLA: %d/%d años fuera de ±%.1f pp.",
            len(fallos), len(filas), TOLERANCIA_REPLICACION_PP,
        )
        for f in fallos:
            log.error(
                "  ECV %d (datos %d): cobertura objetivo=%.1f%%, simulada=%.1f%%, "
                "diferencia=%.2f pp, percentil seleccionado=%d, umbral=%.0f €",
                f["anio_encuesta"], f["anio_datos"],
                f["cobertura_objetivo"] * 100, f["cobertura_simulada"] * 100,
                f["diferencia_pp"], f["percentil_optimo"], f["umbral_base_eur"],
            )
        log.error(
            "Hipótesis sobre el desajuste:\n"
            "  - Si simulada >> objetivo: el umbral es demasiado generoso; "
            "el rango de percentiles probado es alto.\n"
            "  - Si simulada << objetivo: el umbral es muy estricto; "
            "el factor_tamano puede estar infraestimando hogares grandes.\n"
            "  - Si todas son negativas: el panel filtrado pierde elegibles "
            "(revisar filtros HY020>0 que eliminan los muy pobres con renta cero)."
        )
        return 1

    log.info(
        "GATE OK — todos los años dentro de ±%.1f pp. Listo para Tareas 6-15.",
        TOLERANCIA_REPLICACION_PP,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
