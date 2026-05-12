"""
Lectura de microdatos ECV transversal Base 2013 (INE).

Estructura confirmada: data/raw/ecv_YYYY/ECV_T?_YYYY.{csv,tab} con
separador tabulador y encoding latin-1.

Funciones:
    - leer_th(anio): hogar detallado.
    - leer_td(anio): datos básicos hogar (incluye DB090, DB040, DB100).
    - leer_tp(anio): persona detallado.
    - leer_tr(anio): registro hogar.
    - construir_panel_hogar(anio): fusión Th + Td + agregados de Tp.
    - construir_panel_completo(): concatenación de los cuatro años.

Filtros obligatorios al construir el panel:
    DB090 > 0, HY020 > 0, HX240 > 0.
El recuento de hogares filtrados se reporta en
output/logs/filtrado_hogares.csv.

CORRECCIONES respecto a la versión anterior:
    - PE040  → PE041  (nombre real en ECV española, fichero Tp)
    - PL031  → PL032  (nombre real en ECV española, fichero Tp)
    - PB210  → RB280  (nombre real en ECV española, fichero Tr — no Tp)
      La variable RB280 (país de nacimiento) se extrae del fichero Tr
      dentro de _agregar_composicion_tr, que ya tiene acceso a ese fichero.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Fix encoding Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOG_DIR = ROOT / "output" / "logs"

ANIOS = (2022, 2023, 2024, 2025)  # ediciones ECV (datos referidos al año previo)
ENCODING_ECV = "latin-1"
SEP_ECV = "\t"

log = logging.getLogger(__name__)


def _ruta(anio: int, tipo: str) -> Path:
    """Devuelve la ruta del fichero ECV_<tipo>_<anio>.{tab,csv}."""
    carpeta = RAW / f"ecv_{anio}"
    for ext in (".tab", ".csv"):
        p = carpeta / f"ECV_{tipo}_{anio}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No se encontró ECV_{tipo}_{anio}.tab/.csv en {carpeta}.\n"
        f"Ejecuta scripts/00_descomprimir_ecv.py primero."
    )


def _leer_tipo(anio: int, tipo: str) -> pd.DataFrame:
    ruta = _ruta(anio, tipo)
    return pd.read_csv(ruta, sep=SEP_ECV, encoding=ENCODING_ECV, low_memory=False)


def leer_th(anio: int) -> pd.DataFrame:
    """Lee ECV_Th_<anio> (hogar detallado)."""
    return _leer_tipo(anio, "Th")


def leer_td(anio: int) -> pd.DataFrame:
    """Lee ECV_Td_<anio> (datos básicos hogar: DB090, DB040, DB100)."""
    return _leer_tipo(anio, "Td")


# Códigos categóricos cuyo formato difiere entre ediciones de la ECV:
#   ECV 2022 viene en .csv fixed-width con padding de espacios ('   ', '  0', '100'),
#   ECV 2023-2025 viene en .tab numérico limpio (0.0, 100.0). Sin normalizar, el
#   OneHotEncoder de modelo_pmt.py codificaría '100' (2022) y '100.0' (2024) como
#   categorías distintas, contaminando el modelo con artefactos por año.
_CODIGOS_CATEGORICOS_TP = ("PE041", "PL032")
_CODIGOS_CATEGORICOS_TR = ("RB280",)


def _normalizar_codigo_categorico(s: pd.Series) -> pd.Series:
    """strip → to_numeric(coerce) → Int64 → string. Idéntico entre años."""
    if s.dtype == object:
        s = s.astype(str).str.strip().replace({"": pd.NA, "nan": pd.NA})
    return pd.to_numeric(s, errors="coerce").astype("Int64").astype("string")


def leer_tp(anio: int) -> pd.DataFrame:
    """Lee ECV_Tp_<anio> (persona detallado) y normaliza PE041, PL032."""
    df = _leer_tipo(anio, "Tp")
    for c in _CODIGOS_CATEGORICOS_TP:
        if c in df.columns:
            df[c] = _normalizar_codigo_categorico(df[c])
    return df


def leer_tr(anio: int) -> pd.DataFrame:
    """Lee ECV_Tr_<anio> (registro hogar) y normaliza RB280."""
    df = _leer_tipo(anio, "Tr")
    for c in _CODIGOS_CATEGORICOS_TR:
        if c in df.columns:
            df[c] = _normalizar_codigo_categorico(df[c])
    return df


# ---------------------------------------------------------------------------
# Agregaciones desde Tr (composición) y Tp (sustentador)
# ---------------------------------------------------------------------------
# Nota crítica sobre identificadores en la ECV transversal Base 2013:
#   - HB030 (en Th) es el ID del HOGAR.
#   - PB030 (en Tp) y RB030 (en Tr) son IDs de PERSONA, codificados como
#     id_hogar * 100 + nº de persona dentro del hogar.
#   - Por tanto: id_hogar = PB030 // 100  (y RB030 // 100).
#
# Tp solo contiene personas de 16 años o más (entrevistados detallados).
# Tr contiene TODAS las personas del hogar (incluidos menores), por lo que
# es la fuente correcta para conteos de composición.
def _id_hogar_persona(serie: pd.Series) -> pd.Series:
    """Deriva el ID de hogar a partir del ID de persona (PB030 o RB030)."""
    return (pd.to_numeric(serie, errors="coerce") // 100).astype("Int64")


def _agregar_composicion_tr(
    df_th: pd.DataFrame, df_tr: pd.DataFrame
) -> pd.DataFrame:
    """
    Agrega conteos de composición del hogar desde el fichero Tr (registro
    de TODAS las personas del hogar, incluidos menores).

    Variables añadidas:
        n_miembros_tr, n_menores, n_menores_14, n_hijos_menores_21,
        n_mayores_65, tiene_menores, tiene_mayores_65,
        nacionalidad_hogar (RB280 del sustentador principal).

    Edad: usa RB081 si existe (edad calculada por el INE a fin de año),
    si no RB082, si no 'año encuesta - RB080'.

    País de nacimiento: RB280 del adulto de mayor edad del hogar
    (mismo criterio de sustentador que en _agregar_sustentador).
    RB280 codifica: 1=España, 2=UE, 3=resto del mundo.
    """
    if "RB030" not in df_tr.columns:
        raise KeyError("Tr no tiene RB030 (identificador de persona).")

    df = df_tr.copy()
    df["_id_hogar_"] = _id_hogar_persona(df["RB030"])

    if "RB081" in df.columns:
        edad = pd.to_numeric(df["RB081"], errors="coerce")
    elif "RB082" in df.columns:
        edad = pd.to_numeric(df["RB082"], errors="coerce")
    elif "RB080" in df.columns:
        anio_enc = int(df_th["HB010"].iloc[0])
        edad = anio_enc - pd.to_numeric(df["RB080"], errors="coerce")
    else:
        raise KeyError("Tr no tiene columnas de edad (RB080/RB081/RB082).")
    df["_edad_"] = edad.clip(lower=0, upper=120)

    grupos = df.groupby("_id_hogar_")
    n_total = grupos.size().rename("n_miembros_tr")
    n_menores = (
        df[df["_edad_"] < 18].groupby("_id_hogar_").size().rename("n_menores")
    )
    n_menores_14 = (
        df[df["_edad_"] < 14].groupby("_id_hogar_").size().rename("n_menores_14")
    )
    n_hijos = (
        df[df["_edad_"] < 21].groupby("_id_hogar_").size().rename("n_hijos_menores_21")
    )
    n_mayores = (
        df[df["_edad_"] >= 65].groupby("_id_hogar_").size().rename("n_mayores_65")
    )

    out = pd.concat([n_total, n_menores, n_menores_14, n_hijos, n_mayores], axis=1)
    out = out.fillna(0).astype(int).reset_index().rename(columns={"_id_hogar_": "_id_hogar_"})
    out["tiene_menores"] = (out["n_menores"] > 0).astype(int)
    out["tiene_mayores_65"] = (out["n_mayores_65"] > 0).astype(int)

    # --- País de nacimiento del sustentador desde Tr (RB280) ---
    # El sustentador es el adulto (>=18) de mayor edad del hogar,
    # mismo criterio que en _agregar_sustentador.
    if "RB280" in df.columns:
        df_adultos_tr = df[df["_edad_"] >= 18].copy()
        df_sust_tr = (
            df_adultos_tr
            .sort_values(["_id_hogar_", "_edad_"], ascending=[True, False])
            .drop_duplicates("_id_hogar_", keep="first")
        )
        nac = df_sust_tr.set_index("_id_hogar_")["RB280"].rename("nacionalidad_hogar")
        out = out.merge(nac, left_on="_id_hogar_", right_index=True, how="left")
    else:
        out["nacionalidad_hogar"] = np.nan

    return out


def _agregar_sustentador(
    df_th: pd.DataFrame, df_tp: pd.DataFrame
) -> pd.DataFrame:
    """
    Agrega características del SUSTENTADOR principal del hogar desde el
    fichero Tp (entrevistados ≥ 16 años). El sustentador se identifica
    operativamente como el adulto (≥18) de mayor edad del hogar.

    Variables añadidas:
        edad_sustentador, sexo_sustentador, situacion_laboral_sustentador,
        nivel_educativo_sustentador.

    NOTA: nacionalidad_hogar ya no se extrae aquí. Se obtiene de RB280
    en el fichero Tr dentro de _agregar_composicion_tr, porque PB210
    no existe en la ECV española (el INE usa RB280 en Tr).

    Nombres reales en la ECV española:
        PE041 = nivel de estudios terminados  (antes se buscaba PE040)
        PL032 = situación laboral autodefinida (antes se buscaba PL031)
    """
    if "PB030" not in df_tp.columns:
        raise KeyError("Tp no tiene PB030 (identificador de persona).")

    df = df_tp.copy()
    df["_id_hogar_"] = _id_hogar_persona(df["PB030"])

    if "PB140" in df.columns:
        anio_enc = int(df_th["HB010"].iloc[0]) if "HB010" in df_th.columns else 2022
        df["_edad_"] = (anio_enc - pd.to_numeric(df["PB140"], errors="coerce")).clip(lower=0, upper=120)
    else:
        df["_edad_"] = np.nan

    df_adultos = df[df["_edad_"] >= 18]
    df_sust = (
        df_adultos.sort_values(["_id_hogar_", "_edad_"], ascending=[True, False])
        .drop_duplicates("_id_hogar_", keep="first")
    )

    # CORRECCIÓN: PE041 (no PE040), PL032 (no PL031). PB210 eliminado — viene de Tr.
    cols_personales = [
        ("PB150", "sexo_sustentador"),                    # 1 hombre, 2 mujer
        ("PE041", "nivel_educativo_sustentador"),          # ISCED: 100,200,340...
        ("PL032", "situacion_laboral_sustentador"),        # 1=empleado,2=parado...
    ]
    out = pd.DataFrame({
        "_id_hogar_": df_sust["_id_hogar_"].values,
        "edad_sustentador": df_sust["_edad_"].values,
    })
    for col_origen, col_destino in cols_personales:
        out[col_destino] = (
            df_sust[col_origen].values if col_origen in df_sust.columns else np.nan
        )
    return out


# ---------------------------------------------------------------------------
# Construcción del panel
# ---------------------------------------------------------------------------
COLS_TD_NECESARIAS = ("DB030", "DB090", "DB040", "DB100")


def construir_panel_hogar(anio: int) -> pd.DataFrame:
    """
    Fusiona Th + Td por HB030/DB030 y añade agregados de Tp y Tr.

    Aplica los tres filtros obligatorios:
        DB090 > 0, HY020 > 0, HX240 > 0.

    Devuelve DataFrame con columnas crudas de la ECV (HB030, HY020, HX240,
    HX040, HS022, HX060, HH010, HH021, HH070, HB010, DB090, DB040, DB100)
    + variables agregadas del sustentador.

    Reporta el filtrado en output/logs/filtrado_hogares.csv.
    """
    df_th = leer_th(anio)
    df_td = leer_td(anio)
    df_tp = leer_tp(anio)
    df_tr = leer_tr(anio)

    for col in COLS_TD_NECESARIAS:
        if col not in df_td.columns:
            raise KeyError(f"Td del año {anio} no tiene columna {col}.")

    df_h = df_th.merge(df_td[list(COLS_TD_NECESARIAS)], left_on="HB030", right_on="DB030", how="inner")

    n_inicial = len(df_h)
    df_h = df_h[df_h["DB090"] > 0].copy()
    n_db090 = n_inicial - len(df_h)
    df_h = df_h[df_h["HY020"] > 0].copy()
    n_hy020 = n_inicial - n_db090 - len(df_h)
    df_h = df_h[df_h["HX240"] > 0].copy()
    n_hx240 = n_inicial - n_db090 - n_hy020 - len(df_h)
    n_final = len(df_h)
    n_filtrados = n_inicial - n_final
    pct = 100 * n_filtrados / n_inicial if n_inicial else 0
    log.warning(
        "ECV %d: filtrados %d hogares (%.2f%%) — DB090≤0:%d, HY020≤0:%d, HX240≤0:%d",
        anio, n_filtrados, pct, n_db090, n_hy020, n_hx240,
    )

    # Composición del hogar desde Tr (todas las personas, incluidos menores)
    # También extrae nacionalidad_hogar (RB280 del sustentador) desde Tr
    df_comp = _agregar_composicion_tr(df_th, df_tr)
    df_h = df_h.merge(df_comp, left_on="HB030", right_on="_id_hogar_", how="left")
    df_h = df_h.drop(columns=["_id_hogar_"])

    # Cobertura de la composición: aviso si cae por debajo del 99%
    n_sin_composicion = int(df_h["n_miembros_tr"].isna().sum())
    if n_sin_composicion / max(len(df_h), 1) > 0.01:
        log.warning(
            "ECV %d: %d hogares (%.2f%%) sin composición — revisar merge Tr",
            anio, n_sin_composicion, 100 * n_sin_composicion / len(df_h),
        )

    # Características del sustentador desde Tp (≥16 años)
    # Extrae: edad_sustentador, sexo_sustentador,
    #         nivel_educativo_sustentador (PE041),
    #         situacion_laboral_sustentador (PL032)
    df_sust = _agregar_sustentador(df_th, df_tp)
    df_h = df_h.merge(df_sust, left_on="HB030", right_on="_id_hogar_", how="left")
    df_h = df_h.drop(columns=["_id_hogar_"])

    # Imputar 0 para los conteos de composición (los pocos NaN residuales)
    for c in ("n_miembros_tr", "n_menores", "n_menores_14",
              "n_hijos_menores_21", "n_mayores_65",
              "tiene_menores", "tiene_mayores_65"):
        if c in df_h.columns:
            df_h[c] = df_h[c].fillna(0).astype(int)

    # Registro de filtrado para el log agregado
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_csv = LOG_DIR / "filtrado_hogares.csv"
    fila = pd.DataFrame([{
        "anio": anio,
        "n_inicial": n_inicial,
        "n_final": n_final,
        "n_filtrados": n_filtrados,
        "n_filtrados_db090": n_db090,
        "n_filtrados_hy020": n_hy020,
        "n_filtrados_hx240": n_hx240,
        "pct_filtrados": round(pct, 4),
    }])
    if log_csv.exists():
        df_existente = pd.read_csv(log_csv)
        df_existente = df_existente[df_existente["anio"] != anio]
        out = pd.concat([df_existente, fila], ignore_index=True).sort_values("anio")
    else:
        out = fila
    out.to_csv(log_csv, index=False)

    return df_h


def construir_panel_completo(anios: Iterable[int] = ANIOS) -> pd.DataFrame:
    """Concatena el panel hogar de todos los años indicados."""
    frames = [construir_panel_hogar(a) for a in anios]
    return pd.concat(frames, ignore_index=True)
