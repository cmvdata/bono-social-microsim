"""Tests para src/presupuesto.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.presupuesto import (
    cargar_presupuesto_oficial,
    comparar_con_oficial,
    consumo_estimado_kwh,
    consumo_tope_subvencionable,
    descuento_por_categoria,
    n_beneficiarios_dado_presupuesto,
    precio_pvpc_anual,
    presupuesto_agregado_statu_quo,
    subsidio_anual_hogar,
)

ROOT = Path(__file__).resolve().parents[1]


class TestDescuento:
    def test_vulnerable_2022(self):
        d = descuento_por_categoria("vulnerable", 2022)
        assert 0.5 <= d <= 0.7

    def test_riesgo_exclusion_es_100(self):
        for anio in (2020, 2021, 2022, 2023):
            assert descuento_por_categoria("riesgo_exclusion", anio) == 1.0

    def test_categoria_invalida(self):
        with pytest.raises(KeyError):
            descuento_por_categoria("inexistente", 2022)

    def test_anio_invalido(self):
        with pytest.raises(KeyError):
            descuento_por_categoria("vulnerable", 1999)


class TestConsumoEstimado:
    def test_unipersonal(self):
        assert consumo_estimado_kwh(1) == 1500.0

    def test_4_miembros(self):
        # 1500 + 600*3 = 3300
        assert consumo_estimado_kwh(4) == 3300.0

    def test_nan_se_clipa_a_1(self):
        assert consumo_estimado_kwh(float("nan")) == 1500.0


class TestPrecioPVPC:
    def test_anios_validos(self):
        for a in (2020, 2021, 2022, 2023, 2024, 2025):
            assert precio_pvpc_anual(a) > 0

    def test_anio_invalido(self):
        with pytest.raises(KeyError):
            precio_pvpc_anual(1999)


class TestConsumoTope:
    def test_familia_numerosa(self):
        assert consumo_tope_subvencionable("familia_numerosa") == 4140

    def test_pensionista_min(self):
        assert consumo_tope_subvencionable("pensionista_min") == 1932

    def test_dos_menores(self):
        assert consumo_tope_subvencionable("vulnerable", n_menores=2) == 2346

    def test_categoria_invalida(self):
        with pytest.raises(KeyError):
            consumo_tope_subvencionable("foo")


class TestSubsidioAnual:
    def test_basic(self):
        s = subsidio_anual_hogar(1500, 0.25, 1380, 0.15)
        # Tope=1380, descuento=0.25, precio=0.15 → 0.25*1380*0.15 = 51.75
        assert s == pytest.approx(0.25 * 1380 * 0.15)

    def test_consumo_inferior_tope(self):
        s = subsidio_anual_hogar(800, 0.25, 1380, 0.15)
        assert s == pytest.approx(0.25 * 800 * 0.15)

    def test_nan_devuelve_cero(self):
        assert subsidio_anual_hogar(float("nan"), 0.25, 1380, 0.15) == 0.0


class TestPresupuestoAgregado:
    def test_anio_no_existe(self, panel_construido):
        with pytest.raises(ValueError):
            presupuesto_agregado_statu_quo(panel_construido, 1999)

    def test_anio_valido(self, panel_construido):
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        assert info["presupuesto_eur"] >= 0
        assert info["n_beneficiarios"] >= 0


class TestNBeneficiarios:
    def test_basic(self):
        assert n_beneficiarios_dado_presupuesto(1_000_000, 100) == 10_000

    def test_subsidio_cero(self):
        assert n_beneficiarios_dado_presupuesto(1_000_000, 0) == 0


class TestComparacionOficial:
    def test_cargar_csv(self):
        df = cargar_presupuesto_oficial(ROOT / "data" / "external" / "presupuesto_oficial_anual.csv")
        assert "presupuesto_oficial_eur" in df.columns
        assert (df["presupuesto_oficial_eur"] > 0).all()

    def test_csv_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            cargar_presupuesto_oficial(tmp_path / "no_existe.csv")

    def test_warning_si_divergencia(self):
        df = pd.DataFrame({"anio": [2022], "presupuesto_oficial_eur": [100_000_000.0]})
        info = comparar_con_oficial(1_000_000_000, 2022, df)
        assert abs(info["divergencia_rel"]) > 0.30

    def test_anio_no_oficial(self):
        df = pd.DataFrame({"anio": [2099], "presupuesto_oficial_eur": [100.0]})
        info = comparar_con_oficial(1_000_000, 2022, df)
        assert pd.isna(info["oficial_eur"])
