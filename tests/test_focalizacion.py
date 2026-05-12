"""Tests para src/focalizacion.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.focalizacion import (
    cobertura_vulnerables,
    comparar_escenarios,
    error_exclusion,
    error_inclusion,
)


class TestErrores:
    def test_inclusion_perfecta(self):
        v = pd.Series([True, True, True])
        b = pd.Series([1, 1, 1])
        w = pd.Series([1.0, 1.0, 1.0])
        assert error_inclusion(b, v, w) == 0.0

    def test_inclusion_total(self):
        v = pd.Series([False, False, False])
        b = pd.Series([1, 1, 1])
        w = pd.Series([1.0] * 3)
        assert error_inclusion(b, v, w) == 1.0

    def test_inclusion_mezcla(self):
        v = pd.Series([True, False, True, False])
        b = pd.Series([1, 1, 1, 1])
        w = pd.Series([1.0] * 4)
        assert error_inclusion(b, v, w) == 0.5

    def test_inclusion_sin_beneficiarios(self):
        v = pd.Series([True, False])
        b = pd.Series([0, 0])
        w = pd.Series([1.0, 1.0])
        assert np.isnan(error_inclusion(b, v, w))

    def test_exclusion_perfecta(self):
        v = pd.Series([True, True])
        b = pd.Series([1, 1])
        w = pd.Series([1.0] * 2)
        assert error_exclusion(b, v, w) == 0.0

    def test_exclusion_total(self):
        v = pd.Series([True, True])
        b = pd.Series([0, 0])
        w = pd.Series([1.0] * 2)
        assert error_exclusion(b, v, w) == 1.0

    def test_exclusion_sin_vulnerables(self):
        v = pd.Series([False, False])
        b = pd.Series([0, 0])
        w = pd.Series([1.0, 1.0])
        assert np.isnan(error_exclusion(b, v, w))


class TestCobertura:
    def test_perfecta(self):
        v = pd.Series([True, True])
        b = pd.Series([1, 1])
        w = pd.Series([1.0] * 2)
        assert cobertura_vulnerables(b, v, w) == 1.0

    def test_pesos_distintos(self):
        v = pd.Series([True, True])
        b = pd.Series([1, 0])
        w = pd.Series([90.0, 10.0])
        assert cobertura_vulnerables(b, v, w) == pytest.approx(0.9)

    def test_sin_vulnerables(self):
        v = pd.Series([False, False])
        b = pd.Series([0, 0])
        w = pd.Series([1.0, 1.0])
        assert np.isnan(cobertura_vulnerables(b, v, w))


class TestCompararEscenarios:
    def test_basico(self, panel_construido):
        from src.simulacion_escenarios import simular_todos_escenarios
        esc = simular_todos_escenarios(panel_construido, 2023)
        df = comparar_escenarios(panel_construido, esc, 2023)
        assert {"escenario", "anio", "cobertura_vulnerables", "error_inclusion", "error_exclusion"}.issubset(df.columns)
        assert df["error_inclusion"].between(0, 1).all()
        assert df["error_exclusion"].between(0, 1).all()
