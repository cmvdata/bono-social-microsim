"""Tests para src/simulacion_escenarios.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.simulacion_escenarios import (
    escenario_hibrido,
    escenario_pmt,
    escenario_renta_pura,
    escenario_statu_quo,
    simular_todos_escenarios,
)


COLS_ESC = {"HB030", "HB010", "recibe_bono_simulado", "descuento_anual", "escenario"}


class TestStatuQuo:
    def test_devuelve_filas(self, panel_construido):
        out = escenario_statu_quo(panel_construido, 2023)
        assert COLS_ESC.issubset(out.columns)
        assert len(out) > 0

    def test_recibe_es_observado(self, panel_construido):
        sub = panel_construido[panel_construido["HB010"] == 2023]
        out = escenario_statu_quo(panel_construido, 2023)
        assert out["recibe_bono_simulado"].sum() == sub["recibe_bono"].fillna(0).sum()


class TestRentaPura:
    def test_respeta_presupuesto(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        out = escenario_renta_pura(panel_construido, 2023, info["presupuesto_eur"])
        sub = panel_construido[panel_construido["HB010"] == 2023].set_index("HB030")
        coste = float((out["descuento_anual"].values * sub.loc[out["HB030"], "DB090"].values).sum())
        # Permitimos un único hogar de margen
        assert coste <= info["presupuesto_eur"] * 1.05

    def test_orden_por_renta(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        out = escenario_renta_pura(panel_construido, 2023, info["presupuesto_eur"])
        sub = panel_construido[panel_construido["HB010"] == 2023].set_index("HB030")
        benef = out[out["recibe_bono_simulado"] == 1]["HB030"]
        no_benef = out[out["recibe_bono_simulado"] == 0]["HB030"]
        if len(benef) > 0 and len(no_benef) > 0:
            r_max_b = sub.loc[benef, "renta_equivalente"].max()
            r_min_nb = sub.loc[no_benef, "renta_equivalente"].min()
            assert r_max_b <= r_min_nb * 1.5


class TestPMT:
    def test_genera_beneficiarios(self, panel_construido):
        from src.presupuesto import presupuesto_agregado_statu_quo
        info = presupuesto_agregado_statu_quo(panel_construido, 2023)
        score = pd.Series(np.random.RandomState(0).random(len(panel_construido)),
                          index=panel_construido.index)
        out = escenario_pmt(panel_construido, 2023, score, info["presupuesto_eur"], "test")
        assert out["recibe_bono_simulado"].sum() > 0


class TestHibrido:
    def test_estructura(self, panel_construido):
        out = escenario_hibrido(panel_construido, 2023, percentil_calibrado=25)
        assert COLS_ESC.issubset(out.columns)


class TestSimuladorIntegral:
    def test_todos_escenarios(self, panel_construido):
        out = simular_todos_escenarios(panel_construido, 2023)
        for nombre in ["statu_quo", "renta_pura", "hibrido"]:
            assert nombre in out
            assert len(out[nombre]) > 0
