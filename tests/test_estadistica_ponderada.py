"""Tests para src/estadistica_ponderada.py — el módulo más sensible del proyecto."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.estadistica_ponderada import (
    cuantiles_ponderados,
    decil_ponderado,
    percentil_ponderado,
    winsorizar,
)


class TestPercentilPonderado:
    def test_canonico_uniforme(self):
        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([1.0, 1.0, 1.0, 1.0])
        assert percentil_ponderado(v, w, 0.5) == pytest.approx(2.5)

    def test_canonico_pesos_extremos(self):
        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([0.0, 0.0, 1.0, 1.0])
        assert percentil_ponderado(v, w, 0.5) == pytest.approx(3.5)

    def test_q_extremos(self):
        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([1.0] * 4)
        assert percentil_ponderado(v, w, 0.0) == 1.0
        assert percentil_ponderado(v, w, 1.0) == 4.0

    def test_q_invalido(self):
        with pytest.raises(ValueError):
            percentil_ponderado(pd.Series([1.0]), pd.Series([1.0]), 1.5)

    def test_longitudes_distintas(self):
        with pytest.raises(ValueError):
            percentil_ponderado(pd.Series([1.0]), pd.Series([1.0, 2.0]), 0.5)

    def test_serie_vacia(self):
        out = percentil_ponderado(pd.Series([], dtype=float), pd.Series([], dtype=float), 0.5)
        assert np.isnan(out)

    def test_pesos_negativos_se_filtran(self):
        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([1.0, -1.0, 1.0, 1.0])
        # El segundo peso negativo se descarta; quedan [1, 3, 4]
        m = percentil_ponderado(v, w, 0.5)
        assert m == pytest.approx(3.0)

    def test_nan_en_serie(self):
        v = pd.Series([1.0, np.nan, 3.0, 4.0])
        w = pd.Series([1.0] * 4)
        m = percentil_ponderado(v, w, 0.5)
        assert m == pytest.approx(3.0)


class TestCuantilesPonderados:
    def test_devuelve_dict(self):
        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([1.0] * 4)
        out = cuantiles_ponderados(v, w, [0.25, 0.5, 0.75])
        assert set(out.keys()) == {0.25, 0.5, 0.75}
        assert out[0.5] == pytest.approx(2.5)


class TestDecilPonderado:
    def test_uniforme(self):
        s = pd.Series(np.arange(1, 1001).astype(float))
        w = pd.Series([1.0] * 1000)
        d = decil_ponderado(s, w)
        cuentas = d.value_counts().sort_index()
        # 100 ± algunas observaciones por decil
        assert all(90 <= c <= 110 for c in cuentas.values)
        assert d.dtype == "Int64"

    def test_por_anio(self):
        s = pd.Series(list(range(100)) + list(range(100, 200)), dtype=float)
        w = pd.Series([1.0] * 200)
        anio = pd.Series([2022] * 100 + [2023] * 100)
        d = decil_ponderado(s, w, anio=anio)
        # cada año tiene su propia distribución de deciles
        assert d.iloc[0] == 1  # mínimo de 2022
        assert d.iloc[99] == 10  # máximo de 2022
        assert d.iloc[100] == 1  # mínimo de 2023 (que es 100)
        assert d.iloc[199] == 10

    def test_longitudes_distintas(self):
        with pytest.raises(ValueError):
            decil_ponderado(pd.Series([1.0]), pd.Series([1.0, 2.0]))


class TestWinsorizar:
    def test_basic(self):
        s = pd.Series([0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
        w = pd.Series([1.0] * 7)
        out = winsorizar(s, w, q_inf=0.1, q_sup=0.9)
        assert out.min() > 0.1
        assert out.max() < 100.0

    def test_qinf_qsup_orden(self):
        with pytest.raises(ValueError):
            winsorizar(pd.Series([1.0]), pd.Series([1.0]), 0.9, 0.1)
