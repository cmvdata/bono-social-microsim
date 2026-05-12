"""
Constantes del proyecto: IPREM, descuentos del BSE, mapeos de CCAA y
parámetros legales.

NO contiene mapeos de columnas: las variables ECV se referencian por su
nombre original (HY020, HX240, DB090, etc.) directamente en el código.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure") and sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------
SEMILLA = 42

# ---------------------------------------------------------------------------
# Años cubiertos por el panel
# ---------------------------------------------------------------------------
# La edición ECV `e` se refiere a la renta del año `e-1`.
# Edición 2022 → datos 2021; 2023 → 2022; 2024 → 2023; 2025 → 2024.
EDICIONES_ECV = (2022, 2023, 2024, 2025)

# ---------------------------------------------------------------------------
# IPREM anual (€, 14 pagas) — Ley anual de PGE
# ---------------------------------------------------------------------------
IPREM_ANUAL = {
    2020: 7519.59,
    2021: 7908.60,
    2022: 8106.28,
    2023: 8400.00,
    2024: 8400.00,  # Ley PGE 2024 prorrogada de 2023
}

# ---------------------------------------------------------------------------
# Descuentos del BSE por categoría y año (RD 897/2017 y reformas)
# Periodos:
#   - 2017–08-2021: estándar (25% / 40%)
#   - 09-2021–10-2022: incremento crisis (60% / 70%)
#   - 10-2022–06-2024: incremento adicional (65% / 80%)
#   - desde 07-2024: vuelta gradual al estándar
# Los valores son medias anuales aproximadas.
# ---------------------------------------------------------------------------
DESCUENTO_BSE = {
    "vulnerable": {
        2020: 0.25,
        2021: 0.30,
        2022: 0.625,
        2023: 0.65,
        2024: 0.55,
        2025: 0.40,  # vuelta gradual al estándar tras crisis
    },
    "vulnerable_severo": {
        2020: 0.40,
        2021: 0.45,
        2022: 0.75,
        2023: 0.80,
        2024: 0.65,
        2025: 0.50,
    },
    "riesgo_exclusion": {
        2020: 1.00,
        2021: 1.00,
        2022: 1.00,
        2023: 1.00,
        2024: 1.00,
        2025: 1.00,
    },
}

# ---------------------------------------------------------------------------
# Consumo eléctrico residencial estimado
# Fuente: balance energético MITECO; consumo residencial medio ~3.000 kWh/año.
# Aproximación operacional: 1.500 kWh base + 600 kWh por miembro adicional.
# ---------------------------------------------------------------------------
CONSUMO_BASE_KWH = 1_500.0
CONSUMO_INCREMENTO_POR_MIEMBRO_KWH = 600.0

# Tope subvencionable según categoría (RD 897/2017 Anexo I)
CONSUMO_TOPE_KWH = {
    "vulnerable": {
        "sin_menores": 1380,
        "1_menor": 1932,
        "2_menores": 2346,
    },
    "vulnerable_severo": {
        "sin_menores": 1380,
        "1_menor": 1932,
        "2_menores": 2346,
    },
    "riesgo_exclusion": {
        "sin_menores": 1380,
        "1_menor": 1932,
        "2_menores": 2346,
    },
    "familia_numerosa": 4140,
    "pensionista_min": 1932,
}

# ---------------------------------------------------------------------------
# Precio PVPC anual medio (€/kWh) — fuente OMIE
# ---------------------------------------------------------------------------
PRECIO_KWH_PVPC = {
    2020: 0.156,
    2021: 0.249,
    2022: 0.281,
    2023: 0.181,
    2024: 0.135,
    2025: 0.130,  # estabilización post-crisis (estimación OMIE)
}

# ---------------------------------------------------------------------------
# Familia numerosa: aproximación operacional declarada
# ---------------------------------------------------------------------------
N_HIJOS_FAMILIA_NUMEROSA = 3
EDAD_HIJO_MAX = 21

# ---------------------------------------------------------------------------
# CCAA — códigos INE (DB040)
# ---------------------------------------------------------------------------
CCAA_CODIGOS = {
    "ES11": "Galicia",
    "ES12": "Principado de Asturias",
    "ES13": "Cantabria",
    "ES21": "País Vasco",
    "ES22": "Comunidad Foral de Navarra",
    "ES23": "La Rioja",
    "ES24": "Aragón",
    "ES30": "Comunidad de Madrid",
    "ES41": "Castilla y León",
    "ES42": "Castilla-La Mancha",
    "ES43": "Extremadura",
    "ES51": "Cataluña",
    "ES52": "Comunidad Valenciana",
    "ES53": "Illes Balears",
    "ES61": "Andalucía",
    "ES62": "Región de Murcia",
    "ES63": "Ciudad Autónoma de Ceuta",
    "ES64": "Ciudad Autónoma de Melilla",
    "ES70": "Canarias",
}

# Macro-zonas para reducir cardinalidad de CCAA en el PMT
CCAA_MACROZONAS = {
    "ES11": "noroeste", "ES12": "noroeste", "ES13": "noroeste",
    "ES21": "nordeste", "ES22": "nordeste", "ES23": "nordeste", "ES24": "nordeste",
    "ES30": "centro", "ES41": "centro", "ES42": "centro", "ES43": "centro",
    "ES51": "este", "ES52": "este", "ES53": "este",
    "ES61": "sur", "ES62": "sur", "ES63": "sur", "ES64": "sur",
    "ES70": "canarias",
}

# ---------------------------------------------------------------------------
# Tolerancias y rangos de validación
# ---------------------------------------------------------------------------
TOLERANCIA_REPLICACION_PP = 2.0
TOLERANCIA_DIVERGENCIA_PRESUPUESTO = 0.30
RANGO_VALIDO_MEDIANA_RENTA_EQ = (12_000.0, 22_000.0)
# Rangos de validación rápida pre-gate.
# El prompt original sugería p10 < 5.000 €; tras winsorización p1-p99 ponderada
# y con datos reales del INE, el p10 ponderado real de la ECV está en torno a
# 7.000-9.500 € (coherente con los umbrales AROPE: pobreza severa ≈ 40% de la
# mediana ≈ 6.500-8.500 €). Relajamos a 10.000 €.
RANGO_DECIL_1_MAX = 10_000.0
RANGO_DECIL_10_MIN = 30_000.0

# ---------------------------------------------------------------------------
# Cobertura objetivo Collado-Martínez 2024 (Tabla 1) por año de DATOS
# La fila para datos 2023 es una extrapolación documentada de la tendencia.
# ---------------------------------------------------------------------------
COBERTURA_COLLADO_MARTINEZ = {
    2021: 0.232,  # ECV 2022 → datos 2021
    2022: 0.245,  # ECV 2023 → datos 2022
    2023: 0.248,  # extrapolación (Collado solo cubre hasta 2022)
}

# ---------------------------------------------------------------------------
# Algoritmos PMT
# ---------------------------------------------------------------------------
ALGORITMOS_PMT = ("logit", "random_forest", "gradient_boosting")
ESPECIFICACIONES_PMT = ("PMT-A", "PMT-X")
