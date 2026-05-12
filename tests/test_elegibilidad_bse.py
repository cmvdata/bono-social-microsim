"""Tests para src/elegibilidad_bse.py."""

from __future__ import annotations

import pytest

from src.elegibilidad_bse import (
    aplicar_umbral_calibrado,
    calibrar_umbral_elegibilidad,
)


class TestCalibracion:
    def test_converge_con_panel_sintetico(self, panel_construido):
        # Con cobertura objetivo 30% y factor_tamano=0, el percentil óptimo debe ser 30
        res = calibrar_umbral_elegibilidad(
            panel_construido, cobertura_objetivo=0.30, anio=2023, factor_tamano=0.0,
        )
        assert abs(res["diferencia_pp"]) < 2.0
        assert res["percentil_optimo"] == 30

    def test_anio_inexistente(self, panel_construido):
        with pytest.raises(ValueError):
            calibrar_umbral_elegibilidad(panel_construido, 0.30, anio=1999)

    def test_factor_tamano_no_cero_sobreestima(self, panel_construido):
        # Con factor_tamano > 0 y rango bajo, la cobertura sale > objetivo
        res = calibrar_umbral_elegibilidad(
            panel_construido,
            cobertura_objetivo=0.20, anio=2023,
            factor_tamano=0.20, rango_percentiles=(20, 25),
        )
        # Debe haber diferencia positiva (sobreestimación)
        assert res["cobertura_simulada"] > 0.20


class TestAplicarUmbral:
    def test_serie_booleana(self, panel_construido):
        s = aplicar_umbral_calibrado(panel_construido, percentil=25)
        assert s.dtype == bool
        assert len(s) == len(panel_construido)

    def test_alrededor_25pct(self, panel_construido):
        s = aplicar_umbral_calibrado(panel_construido, percentil=25)
        for anio, idx in panel_construido.groupby("HB010").groups.items():
            sub_w = panel_construido.loc[idx, "DB090"]
            sub_s = s.loc[idx]
            tasa = (sub_s.astype(float) * sub_w).sum() / sub_w.sum()
            assert 0.22 <= tasa <= 0.28, f"año {anio}: {tasa:.3f}"
