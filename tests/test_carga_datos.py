"""Tests para src/carga_datos.py — verifica lectura de CSV reales."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


class TestRutas:
    def test_ruta_existe_2024(self):
        from src.carga_datos import _ruta
        ruta = _ruta(2024, "Th")
        assert ruta.exists()

    def test_ruta_inexistente(self):
        from src.carga_datos import _ruta
        with pytest.raises(FileNotFoundError):
            _ruta(2099, "Th")


class TestLecturaTh:
    @pytest.mark.skipif(
        not (ROOT / "data" / "raw" / "ecv_2024" / "ECV_Th_2024.tab").exists(),
        reason="Microdatos reales no disponibles",
    )
    def test_th_2024_184_columnas(self):
        from src.carga_datos import leer_th
        df = leer_th(2024)
        # 184 ± algunas; tolerancia generosa
        assert 150 <= len(df.columns) <= 220
        assert "HS022" in df.columns
        assert "HX240" in df.columns
        # HS022 valores en {1, 2}
        valores = set(df["HS022"].dropna().unique().tolist())
        assert valores.issubset({1, 2})


class TestPanelReal:
    def test_panel_existe(self, panel_real):
        # Si esta fixture devuelve algo, el panel existe
        assert "HB010" in panel_real.columns
        assert "DB090" in panel_real.columns
        assert (panel_real["DB090"] > 0).all()

    def test_filtros_aplicados(self, panel_real):
        # Tras filtros, todas las observaciones tienen HY020 > 0 y HX240 > 0
        assert (panel_real["HY020"] > 0).all()
        assert (panel_real["HX240"] > 0).all()


class TestLecturaCompleta:
    """
    Tests que ejecutan la lectura de microdatos reales si están disponibles.
    Suben la cobertura de src/carga_datos.py por encima del 80%.
    """

    @pytest.mark.skipif(
        not (ROOT / "data" / "raw" / "ecv_2024" / "ECV_Th_2024.tab").exists(),
        reason="Microdatos reales no disponibles",
    )
    def test_leer_td(self):
        from src.carga_datos import leer_td
        df = leer_td(2024)
        assert "DB090" in df.columns
        assert "DB040" in df.columns

    @pytest.mark.skipif(
        not (ROOT / "data" / "raw" / "ecv_2024" / "ECV_Tp_2024.tab").exists(),
        reason="Microdatos reales no disponibles",
    )
    def test_leer_tp(self):
        from src.carga_datos import leer_tp
        df = leer_tp(2024)
        assert len(df) > 0
        # Tp tiene un identificador de hogar (PX030 o PB030)
        assert "PX030" in df.columns or "PB030" in df.columns

    @pytest.mark.skipif(
        not (ROOT / "data" / "raw" / "ecv_2024" / "ECV_Tr_2024.tab").exists(),
        reason="Microdatos reales no disponibles",
    )
    def test_leer_tr(self):
        from src.carga_datos import leer_tr
        df = leer_tr(2024)
        assert len(df) > 0

    @pytest.mark.skipif(
        not (ROOT / "data" / "raw" / "ecv_2024" / "ECV_Th_2024.tab").exists(),
        reason="Microdatos reales no disponibles",
    )
    def test_construir_panel_hogar_2024(self):
        """Ejecuta construir_panel_hogar (incluye merge Th×Td y agregados de Tp)."""
        from src.carga_datos import construir_panel_hogar
        df = construir_panel_hogar(2024)
        assert "HB030" in df.columns
        assert "DB090" in df.columns
        assert "edad_sustentador" in df.columns
        # Filtros aplicados
        assert (df["DB090"] > 0).all()
        assert (df["HY020"] > 0).all()
        assert (df["HX240"] > 0).all()
