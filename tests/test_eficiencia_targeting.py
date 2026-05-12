"""Tests para src/eficiencia_targeting.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eficiencia_targeting import (
    curva_eficiencia,
    distribucion_beneficio_decil,
)


class TestCurvaEficiencia:
    def test_estructura(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        score = -panel_construido["renta_equivalente"].fillna(np.inf)
        curva = curva_eficiencia(panel_construido, score, info["presupuesto_eur"], 2023, n_puntos=5)
        assert {
            "pct_presupuesto", "n_beneficiarios", "cobertura_vulnerables", "coste_acumulado_eur",
        }.issubset(curva.columns)
        assert len(curva) == 5

    def test_monotonia_pct_presupuesto(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        score = -panel_construido["renta_equivalente"].fillna(np.inf)
        curva = curva_eficiencia(panel_construido, score, info["presupuesto_eur"], 2023, n_puntos=10)
        # pct_presupuesto crece monótonamente
        assert curva["pct_presupuesto"].is_monotonic_increasing

    def test_cobertura_no_decreciente(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        score = -panel_construido["renta_equivalente"].fillna(np.inf)
        curva = curva_eficiencia(panel_construido, score, info["presupuesto_eur"], 2023, n_puntos=10)
        # La cobertura acumulada no debe decrecer al aumentar el presupuesto
        diffs = curva["cobertura_vulnerables"].diff().dropna()
        assert (diffs >= -1e-9).all()


class TestDistribucionDecil:
    def test_estructura(self, panel_construido):
        from src.simulacion_escenarios import escenario_renta_pura
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        df_esc = escenario_renta_pura(panel_construido, 2023, info["presupuesto_eur"])
        dist = distribucion_beneficio_decil(panel_construido, df_esc, 2023)
        assert {"decil", "beneficio_total_eur", "pct_beneficio_total"}.issubset(dist.columns)
        # los pct suman aproximadamente 1
        assert dist["pct_beneficio_total"].sum() == pytest.approx(1.0, abs=1e-3)
