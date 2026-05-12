"""
Verifica la consistencia de los microdatos ECV recién descomprimidos.

Comprueba: encoding, separador, presencia de variables clave, y replicación
preliminar de las tasas de cobertura del bono social (Collado-Martínez 2024).

NO modifica src/, NO ejecuta el pipeline. Solo reporta.

Genera output/logs/verificacion_datos.md con el resumen.

Uso:
    python scripts/00_verificar_consistencia_datos.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Fix encoding Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure") and sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOG_DIR = ROOT / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
INFORME = LOG_DIR / "verificacion_datos.md"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ANIOS = (2022, 2023, 2024, 2025)
TIPOS = ("Th", "Td", "Tp", "Tr")
ENCODINGS_PROBAR = ("latin-1", "cp1252", "utf-8")

# Variables a verificar en el fichero Th (hogar detallado)
VARIABLES_CLAVE_TH = {
    "HS022": {"tipo": "categorica", "valores_validos": {1, 2}, "max_nan_pct": 5.0},
    "HY020": {"tipo": "numerica", "rango_mediana": (10_000, 40_000)},  # renta disponible
    "HY010": {"tipo": "numerica"},  # renta total bruta
    # HX240 = unidades de consumo OCDE modificada (1.0–50.0), provista por el INE.
    # Esto significa que NO necesitamos calcularla manualmente: podemos usar HX240
    # directamente en src/construccion_variables.py (mejora futura, no en esta verificación).
    "HX240": {"tipo": "numerica", "rango_mediana": (1.0, 3.5)},
    "HX040": {"tipo": "entera", "rango_valores": (1, 15)},  # número de miembros
    "HX060": {"tipo": "categorica"},  # tipo de hogar
    "HH010": {"tipo": "categorica"},  # tipo de vivienda
    "HH021": {"tipo": "categorica"},  # régimen de tenencia
    "HH070": {"tipo": "numerica"},  # gasto en vivienda
    "HB010": {"tipo": "anio"},
    "HB030": {"tipo": "id_unico"},
}
VARIABLES_CLAVE_TD = {
    "DB090": {"tipo": "numerica_positiva"},
    "DB040": {"tipo": "ccaa"},
    "DB100": {"tipo": "categorica"},
}

# Tasas de cobertura ESPERADAS (Collado-Martínez 2024)
#
# Importante: Collado-Martínez calcula la tasa = recibe / ELEGIBLE.
# La tasa = recibe / TOTAL es ~7-11% (consistente con los 1,4M hogares
# beneficiarios reportados en la página 15 de su Insight, sobre 18,7M
# hogares totales = 7,5%).
#
# Esta verificación PRELIMINAR reporta ambas tasas y compara la de elegibles
# (con una proxy mínima de elegibilidad) con las cifras de Collado.
TASAS_ESPERADAS_ENTRE_ELEGIBLES = {
    2022: 0.232,  # ECV 2022 → datos 2021
    2023: 0.245,  # ECV 2023 → datos 2022
    # 2024 cubre datos 2023, no comparable directamente con Collado-Martínez
}

# IPREM oficial por año de referencia (para proxy mínima de elegibilidad)
IPREM_REF = {
    2021: 7908.60,
    2022: 8106.28,
    2023: 8400.00,
    2024: 8400.00,  # provisional (Ley PGE no aprobada)
}


# ---------------------------------------------------------------------------
# Lectura robusta
# ---------------------------------------------------------------------------
def detectar_encoding(ruta: Path) -> str | None:
    """Prueba varios encodings hasta encontrar uno que lea las primeras 100 líneas sin error."""
    for enc in ENCODINGS_PROBAR:
        try:
            with open(ruta, "r", encoding=enc) as f:
                for _ in range(100):
                    f.readline()
            return enc
        except (UnicodeDecodeError, OSError):
            continue
    return None


def leer_ecv_tab(ruta: Path, encoding: str, nrows: int | None = None) -> pd.DataFrame:
    """Lee un fichero ECV (.tab o .csv) usando tabulador como separador."""
    return pd.read_csv(ruta, sep="\t", encoding=encoding, low_memory=False, nrows=nrows)


# ---------------------------------------------------------------------------
# Comprobaciones
# ---------------------------------------------------------------------------
def estructura_ficheros() -> dict:
    """Verifica que cada año tiene los 4 ficheros principales."""
    res = {}
    for anio in ANIOS:
        carpeta = RAW / f"ecv_{anio}"
        ficheros = {}
        for tipo in TIPOS:
            # Busca ECV_T?_AAAA.tab o .csv
            for ext in (".tab", ".csv"):
                p = carpeta / f"ECV_{tipo}_{anio}{ext}"
                if p.exists():
                    ficheros[tipo] = p
                    break
            else:
                ficheros[tipo] = None
        res[anio] = ficheros
    return res


def diagnostico_lectura(ruta: Path) -> dict:
    """Encoding + separador + dimensiones."""
    enc = detectar_encoding(ruta)
    if enc is None:
        return {"ruta": str(ruta), "error": "no se pudo detectar encoding"}
    df = leer_ecv_tab(ruta, enc, nrows=5)
    n_cols = len(df.columns)
    # contar filas totales sin cargar el dataframe completo
    with open(ruta, "r", encoding=enc) as f:
        n_filas = sum(1 for _ in f) - 1
    return {
        "ruta": str(ruta.relative_to(ROOT)),
        "encoding": enc,
        "separador": "\\t",
        "n_filas": n_filas,
        "n_cols": n_cols,
        "muestra_columnas": sorted(df.columns)[:20],
        "todas_las_columnas": sorted(df.columns),
    }


def verificar_variables_clave(df: pd.DataFrame, variables: dict, tipo_fichero: str) -> list[dict]:
    """
    Para cada variable esperada, comprueba presencia, tipo y comportamiento.
    Devuelve lista de dicts con el diagnóstico individual.
    """
    out = []
    for var, spec in variables.items():
        info = {"variable": var, "fichero": tipo_fichero, "presente": var in df.columns}
        if not info["presente"]:
            info["estado"] = "FAIL: ausente"
            out.append(info)
            continue

        s = df[var]
        info["nan_pct"] = float(s.isna().mean() * 100)
        info["dtype"] = str(s.dtype)

        ok = True
        notas = []

        if "max_nan_pct" in spec:
            if info["nan_pct"] > spec["max_nan_pct"]:
                ok = False
                notas.append(f"NaN {info['nan_pct']:.1f}% > {spec['max_nan_pct']}%")

        if spec.get("tipo") == "categorica" and "valores_validos" in spec:
            valores = set(s.dropna().unique().tolist())
            extra = valores - spec["valores_validos"]
            if extra:
                # Permitimos algunos valores extra (nan, 0, etc.) si son <5%
                pct_extra = float(s.isin(extra).mean() * 100)
                if pct_extra > 5.0:
                    ok = False
                    notas.append(f"valores fuera del set permitido: {extra} ({pct_extra:.1f}%)")
                else:
                    notas.append(f"valores extra <5% tolerados: {extra}")

        if spec.get("tipo") == "numerica":
            try:
                num = pd.to_numeric(s, errors="coerce")
            except Exception as exc:  # noqa: BLE001
                ok = False
                notas.append(f"no convertible a numérico: {exc}")
                num = None
            if num is not None and "rango_mediana" in spec:
                med = float(num.median())
                lo, hi = spec["rango_mediana"]
                if not (lo <= med <= hi):
                    ok = False
                    notas.append(f"mediana {med:.0f} fuera de [{lo}, {hi}]")
                info["mediana"] = med

        if spec.get("tipo") == "numerica_positiva":
            num = pd.to_numeric(s, errors="coerce")
            n_neg = int((num <= 0).sum())
            if n_neg > 0:
                notas.append(f"{n_neg} valores ≤0")

        if spec.get("tipo") == "entera":
            num = pd.to_numeric(s, errors="coerce")
            if "rango_valores" in spec:
                lo, hi = spec["rango_valores"]
                fuera = int(((num < lo) | (num > hi)).sum())
                if fuera > 0:
                    info["fuera_de_rango"] = fuera

        if spec.get("tipo") == "anio":
            valores_unicos = s.dropna().unique()
            if len(valores_unicos) != 1:
                notas.append(f"valores múltiples: {valores_unicos}")
            else:
                info["anio_referencia"] = int(valores_unicos[0])

        if spec.get("tipo") == "id_unico":
            n_dup = int(s.duplicated().sum())
            if n_dup > 0:
                ok = False
                notas.append(f"{n_dup} ids duplicados")

        info["estado"] = "OK" if ok else "FAIL"
        info["notas"] = "; ".join(notas) if notas else ""
        out.append(info)
    return out


def _proxy_elegibilidad(df: pd.DataFrame, anio_ref: int) -> pd.Series:
    """
    Proxy mínima de elegibilidad para esta verificación preliminar:
        - Renta total bruta (HY010) < 2.5 × IPREM (multiplicador máximo legal,
          equivalente a familias monoparentales o con 2+ menores: cubre el
          umbral más laxo). Uso de HY010 (bruta) como proxy conservadora;
          la elegibilidad estricta utiliza HY020 (disponible).
        - O número de miembros del hogar (HX040) ≥ 5 (proxy de familia
          numerosa, mismo umbral operativo que Collado, sin distinguir
          edad).
    Esta proxy SOBRE-estima la población elegible (no aplica condición
    estricta de FN ni filtra por edad de miembros), por lo que la tasa
    de cobertura calculada será INFERIOR a la oficial de Collado. Se usa
    como sanity-check, no como replicación estricta.
    """
    iprem = IPREM_REF.get(anio_ref, 8400.0)
    renta = pd.to_numeric(df.get("HY010", pd.Series(np.nan)), errors="coerce")
    miembros = pd.to_numeric(df.get("HX040", pd.Series(0)), errors="coerce").fillna(0)
    return (renta < 2.5 * iprem) | (miembros >= 5)


def replicar_cobertura(carpeta: Path, anio: int) -> dict:
    """
    Calcula tres tasas:
      - tasa_total: HS022=1 / total hogares (ponderada).
      - tasa_proxy_elegibles: HS022=1 / proxy_elegible (ponderada).
      - tasa_collado_referencia (si aplica): cifra de Collado-Martínez 2024.
    """
    th_p = next((carpeta / f"ECV_Th_{anio}{e}" for e in (".tab", ".csv") if (carpeta / f"ECV_Th_{anio}{e}").exists()), None)
    td_p = next((carpeta / f"ECV_Td_{anio}{e}" for e in (".tab", ".csv") if (carpeta / f"ECV_Td_{anio}{e}").exists()), None)
    if th_p is None or td_p is None:
        return {"anio": anio, "error": "ficheros Th/Td no encontrados"}

    enc_th = detectar_encoding(th_p) or "latin-1"
    enc_td = detectar_encoding(td_p) or "latin-1"
    df_h = leer_ecv_tab(th_p, enc_th)
    df_d = leer_ecv_tab(td_p, enc_td)

    if "HS022" not in df_h.columns:
        return {"anio": anio, "error": "HS022 no presente en Th"}
    if "HB030" not in df_h.columns or "DB030" not in df_d.columns:
        return {"anio": anio, "error": "claves de hogar (HB030/DB030) ausentes"}
    if "DB090" not in df_d.columns:
        return {"anio": anio, "error": "DB090 (peso) no presente en Td"}

    df = df_h.merge(df_d[["DB030", "DB090"]], left_on="HB030", right_on="DB030", how="left")
    df["DB090"] = pd.to_numeric(df["DB090"], errors="coerce")
    hs022_bin = df["HS022"].map({1: 1.0, 2: 0.0}).astype("Float64")
    pesos = df["DB090"]

    valido = hs022_bin.notna() & pesos.notna() & (pesos > 0)
    if not valido.any():
        return {"anio": anio, "error": "sin filas válidas tras merge"}

    tasa_total = float((hs022_bin[valido] * pesos[valido]).sum() / pesos[valido].sum())

    elegible = _proxy_elegibilidad(df, anio_ref=anio - 1)
    valido_elig = valido & elegible
    if valido_elig.any():
        tasa_elig = float((hs022_bin[valido_elig] * pesos[valido_elig]).sum() / pesos[valido_elig].sum())
    else:
        tasa_elig = float("nan")

    res = {
        "anio": anio,
        "n_hogares": len(df),
        "tasa_total": tasa_total,
        "tasa_proxy_elegibles": tasa_elig,
        "n_proxy_elegibles": int(elegible[valido].sum()),
    }
    if anio in TASAS_ESPERADAS_ENTRE_ELEGIBLES:
        ref = TASAS_ESPERADAS_ENTRE_ELEGIBLES[anio]
        res["tasa_collado_2024"] = ref
        res["diferencia_pp_proxy"] = (tasa_elig - ref) * 100
        # La proxy SOBRE-estima elegibles, por lo que tasa_proxy < tasa_collado.
        # Aceptamos como sanity-check si tasa_proxy ∈ [10%, 30%] (razonable).
        res["proxy_en_rango_razonable"] = 0.10 <= tasa_elig <= 0.30
    return res


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def render_md(estructura, diagnosticos, var_clave, replicacion, columnas_pmt) -> str:
    lines = ["# Verificación de consistencia de datos ECV", ""]
    lines.append(f"_Generado automáticamente por `scripts/00_verificar_consistencia_datos.py`._")
    lines.append("")

    lines.append("## 1. Estructura de ficheros")
    lines.append("")
    lines.append("| Año | Th | Td | Tp | Tr |")
    lines.append("|-----|----|----|----|----|")
    for anio, ficheros in estructura.items():
        fila = [str(anio)]
        for tipo in ("Th", "Td", "Tp", "Tr"):
            f = ficheros.get(tipo)
            fila.append(f.name if f else "—")
        lines.append("| " + " | ".join(fila) + " |")
    lines.append("")

    lines.append("## 2. Encoding y dimensiones")
    lines.append("")
    lines.append("| Año | Tipo | Encoding | Separador | Filas | Columnas |")
    lines.append("|-----|------|----------|-----------|-------|----------|")
    for anio in ANIOS:
        for tipo in TIPOS:
            d = diagnosticos.get((anio, tipo))
            if d is None or "error" in d:
                lines.append(f"| {anio} | {tipo} | ERROR | — | — | — |")
            else:
                lines.append(
                    f"| {anio} | {tipo} | {d['encoding']} | `{d['separador']}` | {d['n_filas']:,} | {d['n_cols']} |"
                )
    lines.append("")

    lines.append("## 3. Variables clave (Th — hogar detallado)")
    lines.append("")
    lines.append("| Año | Variable | Presente | NaN % | Mediana | Estado | Notas |")
    lines.append("|-----|----------|----------|-------|---------|--------|-------|")
    for anio in ANIOS:
        for v in var_clave.get(anio, []):
            if v["fichero"] != "Th":
                continue
            med = f"{v.get('mediana'):.0f}" if "mediana" in v else "—"
            nan_str = f"{v.get('nan_pct', 0):.1f}" if v.get("presente") else "—"
            lines.append(
                f"| {anio} | {v['variable']} | {'sí' if v['presente'] else 'NO'} | "
                f"{nan_str} | {med} | {v['estado']} | {v['notas']} |"
            )
    lines.append("")

    lines.append("## 4. Variables clave (Td — datos básicos hogar)")
    lines.append("")
    lines.append("| Año | Variable | Presente | NaN % | Estado | Notas |")
    lines.append("|-----|----------|----------|-------|--------|-------|")
    for anio in ANIOS:
        for v in var_clave.get(anio, []):
            if v["fichero"] != "Td":
                continue
            nan_str = f"{v.get('nan_pct', 0):.1f}" if v.get("presente") else "—"
            lines.append(
                f"| {anio} | {v['variable']} | {'sí' if v['presente'] else 'NO'} | "
                f"{nan_str} | {v['estado']} | {v['notas']} |"
            )
    lines.append("")

    lines.append("## 5. Replicación preliminar de cobertura")
    lines.append("")
    lines.append(
        "Collado-Martínez 2024 calcula `cobertura = recibe / elegible`. "
        "La verificación preliminar reporta TANTO la tasa sobre el total "
        "como una proxy sobre elegibles (HY010 < 2.5×IPREM o ≥5 miembros). "
        "La proxy SOBRE-estima elegibles, así que la tasa proxy debe ser "
        "INFERIOR a la oficial de Collado, pero estar en rango razonable "
        "(10–30%)."
    )
    lines.append("")
    lines.append("| Año ECV | Año ref. | Tasa total | Tasa proxy elegibles | Tasa Collado | Diff proxy (pp) | Razonable |")
    lines.append("|---------|----------|------------|----------------------|--------------|------------------|-----------|")
    for r in replicacion:
        if "error" in r:
            lines.append(f"| {r['anio']} | — | ERROR: {r['error']} | — | — | — | — |")
            continue
        ref_y = r["anio"] - 1
        t_total = f"{r['tasa_total']*100:.1f}%"
        t_proxy = f"{r['tasa_proxy_elegibles']*100:.1f}%" if not np.isnan(r["tasa_proxy_elegibles"]) else "—"
        t_ref = f"{r['tasa_collado_2024']*100:.1f}%" if "tasa_collado_2024" in r else "no comparable"
        diff = f"{r['diferencia_pp_proxy']:.1f}" if "diferencia_pp_proxy" in r else "—"
        ok = "sí" if r.get("proxy_en_rango_razonable") else ("no" if "proxy_en_rango_razonable" in r else "—")
        lines.append(f"| {r['anio']} | {ref_y} | {t_total} | {t_proxy} | {t_ref} | {diff} | {ok} |")
    lines.append("")

    lines.append("## 6. Variables candidatas para PMT-A disponibles los 4 años")
    lines.append("")
    if columnas_pmt:
        lines.append("Variables observables (HX_, HH_, HS_) presentes en Th de los 4 años:")
        lines.append("")
        for v in sorted(columnas_pmt):
            lines.append(f"- `{v}`")
    else:
        lines.append("_No se encontraron variables comunes._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    estructura = estructura_ficheros()
    log.info("Estructura: %s", {a: {t: bool(p) for t, p in v.items()} for a, v in estructura.items()})

    # Comprobar que los 16 ficheros existen
    faltantes = [
        f"ecv_{a}/{t}" for a, ficheros in estructura.items()
        for t, p in ficheros.items() if p is None
    ]
    if faltantes:
        log.error("Faltan ficheros: %s", faltantes)
        print("PROBLEMA DETECTADO: ficheros faltantes")
        return 1

    diagnosticos: dict = {}
    for anio in ANIOS:
        for tipo in TIPOS:
            ruta = estructura[anio][tipo]
            log.info("Diagnóstico %s ECV %d...", tipo, anio)
            diagnosticos[(anio, tipo)] = diagnostico_lectura(ruta)

    var_clave: dict = {}
    columnas_th_por_anio: dict[int, set] = {}
    for anio in ANIOS:
        var_clave[anio] = []
        # Th
        ruta_th = estructura[anio]["Th"]
        enc = detectar_encoding(ruta_th)
        df_h = leer_ecv_tab(ruta_th, enc)
        columnas_th_por_anio[anio] = set(df_h.columns)
        var_clave[anio].extend(verificar_variables_clave(df_h, VARIABLES_CLAVE_TH, "Th"))

        # Td
        ruta_td = estructura[anio]["Td"]
        enc = detectar_encoding(ruta_td)
        df_d = leer_ecv_tab(ruta_td, enc)
        var_clave[anio].extend(verificar_variables_clave(df_d, VARIABLES_CLAVE_TD, "Td"))

    replicacion = []
    for anio in ANIOS:
        carpeta = RAW / f"ecv_{anio}"
        log.info("Replicando cobertura ECV %d...", anio)
        replicacion.append(replicar_cobertura(carpeta, anio))

    # Variables PMT-A candidatas comunes a los 4 años (HX_, HH_, HS_) excepto HY_ (financieras)
    if columnas_th_por_anio:
        comunes = set.intersection(*columnas_th_por_anio.values())
        prefijos_pmt = ("HX", "HH", "HS")
        cols_pmt = sorted(c for c in comunes if any(c.startswith(p) for p in prefijos_pmt))
    else:
        cols_pmt = []

    md = render_md(estructura, diagnosticos, var_clave, replicacion, cols_pmt)
    INFORME.write_text(md, encoding="utf-8")
    log.info("Informe escrito en %s", INFORME)

    # Diagnóstico final
    fallos = []
    for anio_diag in var_clave.values():
        for v in anio_diag:
            if v["estado"].startswith("FAIL"):
                fallos.append(v)

    fuera_rango = [r for r in replicacion if r.get("proxy_en_rango_razonable") is False]

    print()
    print("=" * 60)
    if fallos:
        print(f"PROBLEMA DETECTADO: {len(fallos)} variables clave con estado FAIL")
        for v in fallos[:5]:
            print(f"  - ECV {v.get('fichero','?')}: {v['variable']} → {v['notas']}")
    elif fuera_rango:
        print(f"AVISO: {len(fuera_rango)} año(s) con tasa proxy fuera de rango razonable [10%, 30%]:")
        for r in fuera_rango:
            print(f"  - ECV {r['anio']}: proxy elegibles = {r['tasa_proxy_elegibles']*100:.1f}%")
    else:
        print("DATOS CONSISTENTES — listo para ejecutar pipeline")
        print()
        print("Tasas calculadas (preliminar):")
        for r in replicacion:
            if "error" in r:
                continue
            t_t = r["tasa_total"] * 100
            t_p = r["tasa_proxy_elegibles"] * 100
            ref = f", Collado {r['tasa_collado_2024']*100:.1f}%" if "tasa_collado_2024" in r else ""
            print(f"  ECV {r['anio']}: total={t_t:.1f}%, proxy elegibles={t_p:.1f}%{ref}")
    print("=" * 60)
    print(f"Informe completo: {INFORME.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
