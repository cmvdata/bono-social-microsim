"""
Descomprime los ZIPs anidados del INE para cada año (2022-2025) y deja los
ficheros .tab/.csv listos en data/raw/ecv_YYYY/.

Estructura final esperada:

    data/raw/
    ├── ecv_2022/
    │   ├── ECV_Th_2022.tab
    │   ├── ECV_Tp_2022.tab
    │   ├── ECV_Td_2022.tab
    │   ├── ECV_Tr_2022.tab
    │   └── disreg_ecv_22/  (XLSX con diseños de registro)
    └── ...

NO borra los ZIPs originales en data/raw/datos_YYYY.zip.

Uso:
    python scripts/00_descomprimir_ecv.py
"""

from __future__ import annotations

import io
import logging
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ANIOS = (2022, 2023, 2024, 2025)
SUBFICHEROS = ("Th", "Td", "Tp", "Tr")  # hogar detallado, hogar básico, persona detallado, persona básico


def _extraer_tab(inner_zip_bytes: bytes, destino: Path, prefijo: str) -> list[Path]:
    """
    Extrae el fichero principal (ECV_T?_AAAA.tab/.csv) de la subcarpeta CSV/
    del zip interno y lo deja en `destino`. La edición 2022 nombra Td/Tp/Tr
    como .csv y Th como .tab; las ediciones 2023+ usan .tab para todos.

    Ignora los duplicados con prefijo 'esudb' (mismo contenido, formato Eurostat).
    """
    out: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(inner_zip_bytes)) as z:
        # Buscamos el fichero principal: nombre = 'CSV/ECV_T?_AAAA.{tab,csv}'
        candidatos = [
            n for n in z.namelist()
            if n.startswith("CSV/")
            and n.split("/")[-1].startswith("ECV_T")
            and (n.endswith(".tab") or n.endswith(".csv"))
        ]
        # Preferimos .tab si existe; si solo hay .csv, lo usamos.
        principal = next((c for c in candidatos if c.endswith(".tab")), None)
        if principal is None and candidatos:
            principal = candidatos[0]
        if principal is None:
            log.warning("  No se encontró fichero principal en %s", prefijo)
            return out
        datos = z.read(principal)
        destino_fichero = destino / Path(principal).name
        destino_fichero.write_bytes(datos)
        out.append(destino_fichero)
        log.info("  → %s (%d bytes)", destino_fichero.name, len(datos))
    return out


def _extraer_disreg(inner_zip_bytes: bytes, destino: Path) -> Path:
    """Descomprime el zip de diseño de registro a una subcarpeta del año."""
    salida = destino / "disreg"
    salida.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(inner_zip_bytes)) as z:
        z.extractall(salida)
    return salida


def descomprimir_anio(anio: int) -> dict:
    """Descomprime un año y devuelve resumen de ficheros generados."""
    zip_externo = RAW / f"datos_{anio}.zip"
    if not zip_externo.exists():
        raise FileNotFoundError(f"No existe {zip_externo}")

    destino = RAW / f"ecv_{anio}"
    destino.mkdir(parents=True, exist_ok=True)

    log.info("=== %d ===", anio)
    extraidos: list[Path] = []
    with zipfile.ZipFile(zip_externo) as outer:
        for nombre in outer.namelist():
            base = Path(nombre).stem  # p.ej. 'ECV_Th_2024'
            if any(nombre.startswith(f"ECV_{sub}_") for sub in SUBFICHEROS) and nombre.endswith(".zip"):
                datos = outer.read(nombre)
                extraidos.extend(_extraer_tab(datos, destino, base))
            elif nombre.startswith("disreg_") and nombre.endswith(".zip"):
                datos = outer.read(nombre)
                _extraer_disreg(datos, destino)
                log.info("  → disreg/")
            elif nombre.endswith(".txt"):
                datos = outer.read(nombre)
                (destino / Path(nombre).name).write_bytes(datos)

    return {
        "anio": anio,
        "destino": destino,
        "ficheros_tab": [p for p in extraidos if p.suffix == ".tab"],
    }


def main() -> int:
    resumen = []
    for anio in ANIOS:
        try:
            r = descomprimir_anio(anio)
            resumen.append(r)
        except FileNotFoundError as e:
            log.error("%s", e)
            return 1

    log.info("======================================")
    log.info("Resumen final:")
    for r in resumen:
        ficheros = sorted(p.name for p in r["ficheros_tab"])
        log.info("  ECV %d → %d .tab: %s", r["anio"], len(ficheros), ", ".join(ficheros))

    return 0


if __name__ == "__main__":
    sys.exit(main())
