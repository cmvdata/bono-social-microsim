"""Fixtures compartidos por los tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _hogar_minimo(**overrides) -> dict:
    """Hogar canónico para tests unitarios sintéticos."""
    base = {
        "HB030": 1,
        "HB010": 2023,
        "DB030": 1,
        "DB090": 1000.0,
        "DB040": "ES61",
        "DB100": 1,
        "HY020": 30000.0,
        "HY010": 35000.0,
        "HX240": 1.5,
        "HX040": 2,
        "HX060": 5,
        "HH010": 1,
        "HH021": 1,
        "HH070": 600.0,
        "HS022": 2,
        "edad_sustentador": 45,
        "sexo_sustentador": 1,
        "nacionalidad_hogar": 1,
        "nivel_educativo_sustentador": 3,
        "situacion_laboral_sustentador": 1,
        "n_menores": 0,
        "n_menores_14": 0,
        "n_hijos_menores_21": 0,
        "n_mayores_65": 0,
        "tiene_menores": 0,
        "tiene_mayores_65": 0,
    }
    base.update(overrides)
    return base


@pytest.fixture
def hogar_minimo():
    return _hogar_minimo


@pytest.fixture
def panel_sintetico_pequeno():
    """
    Panel sintético pequeño para tests unitarios. NO usado para producir
    cifras del paper. 1.500 hogares × 4 años = 6.000 filas.
    """
    rng = np.random.default_rng(42)
    filas = []
    for anio in (2022, 2023, 2024, 2025):
        for hid in range(1, 1501):
            renta = rng.lognormal(10.0, 0.5)
            n_miemb = rng.choice([1, 2, 3, 4, 5], p=[0.3, 0.3, 0.2, 0.15, 0.05])
            n_men = rng.choice([0, 1, 2], p=[0.7, 0.2, 0.1]) if n_miemb >= 3 else 0
            n_hijos = max(n_men, rng.choice([0, 1, 2, 3], p=[0.6, 0.2, 0.15, 0.05]) if n_miemb >= 3 else 0)
            uc = 1.0 + 0.5 * (n_miemb - 1) + 0.3 * n_men
            filas.append(_hogar_minimo(
                HB030=anio * 100000 + hid,
                HB010=anio,
                DB030=anio * 100000 + hid,
                DB090=float(rng.uniform(800, 1200)),
                HY020=float(renta * uc),
                HY010=float(renta * uc * 1.2),
                HX240=float(uc),
                HX040=int(n_miemb),
                HS022=1 if rng.random() < 0.10 else 2,
                edad_sustentador=int(rng.uniform(25, 80)),
                situacion_laboral_sustentador=int(rng.choice([1, 2, 5])),
                n_menores=int(n_men),
                n_hijos_menores_21=int(n_hijos),
                tiene_menores=int(n_men > 0),
                ccaa_zona="sur",
            ))
    return pd.DataFrame(filas)


@pytest.fixture
def panel_construido(panel_sintetico_pequeno):
    """Panel sintético con variables derivadas."""
    from src.construccion_variables import construir_variables
    return construir_variables(panel_sintetico_pequeno)


@pytest.fixture
def panel_real():
    """Carga el panel real si existe; si no, salta el test."""
    p = ROOT / "data" / "processed" / "ecv_panel.parquet"
    if not p.exists():
        pytest.skip("Panel real no disponible")
    return pd.read_parquet(p)
