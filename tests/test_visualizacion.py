"""Tests para src/visualizacion.py — verifica que cada figura se genera."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.visualizacion import (
    aplicar_estilo,
    fig_1_evolucion_cobertura,
    fig_2_errores_focalizacion,
    fig_3_curva_eficiencia,
    fig_4_distribucion_decil,
    fig_5_mapa_ccaa_cobertura,
    fig_6_radar,
    pie_de_figura,
)


def _png_no_vacio(p) -> bool:
    return p.exists() and p.stat().st_size > 1000


class TestEstilo:
    def test_estilo_aplica(self):
        aplicar_estilo()


class TestFiguras:
    def test_fig_1(self, tmp_path):
        df = pd.DataFrame({
            "anio_datos": [2021, 2022, 2023, 2024],
            "tasa_recibe_bono": [0.08, 0.09, 0.10, 0.10],
            "tasa_vulnerable": [0.30, 0.30, 0.30, 0.30],
        })
        out = tmp_path / "fig1.png"
        fig_1_evolucion_cobertura(df, out)
        assert _png_no_vacio(out)

    def test_fig_2(self, tmp_path):
        df = pd.DataFrame({
            "escenario": ["statu_quo", "renta_pura", "pmt"],
            "error_inclusion": [0.4, 0.0, 0.3],
            "error_exclusion": [0.7, 0.7, 0.7],
        })
        out = tmp_path / "fig2.png"
        fig_2_errores_focalizacion(df, out)
        assert _png_no_vacio(out)

    def test_fig_3(self, tmp_path):
        curvas = {
            "statu_quo": pd.DataFrame({
                "pct_presupuesto": np.linspace(0.1, 1.0, 5),
                "cobertura_vulnerables": [0.05, 0.10, 0.15, 0.18, 0.20],
            }),
            "renta_pura": pd.DataFrame({
                "pct_presupuesto": np.linspace(0.1, 1.0, 5),
                "cobertura_vulnerables": [0.10, 0.20, 0.28, 0.32, 0.35],
            }),
        }
        out = tmp_path / "fig3.png"
        fig_3_curva_eficiencia(curvas, out)
        assert _png_no_vacio(out)

    def test_fig_4(self, tmp_path):
        df = pd.DataFrame({
            "decil": list(range(1, 11)) * 2,
            "escenario": ["statu_quo"] * 10 + ["renta_pura"] * 10,
            "pct_beneficio_total": list(np.linspace(0.05, 0.20, 10)) + list(np.linspace(0.20, 0.05, 10)),
        })
        out = tmp_path / "fig4.png"
        fig_4_distribucion_decil(df, out)
        assert _png_no_vacio(out)

    def test_fig_5(self, tmp_path):
        df = pd.DataFrame({"ccaa": ["Andalucía", "Cataluña", "Madrid"], "cobertura": [0.20, 0.18, 0.25]})
        out = tmp_path / "fig5.png"
        fig_5_mapa_ccaa_cobertura(df, out)
        assert _png_no_vacio(out)

    def test_fig_6(self, tmp_path):
        df = pd.DataFrame({
            "escenario": ["statu_quo", "renta_pura", "pmt"],
            "cobertura_vulnerables": [0.20, 0.30, 0.25],
            "error_inclusion": [0.4, 0.0, 0.3],
            "error_exclusion": [0.7, 0.7, 0.7],
        })
        out = tmp_path / "fig6.png"
        fig_6_radar(df, out)
        assert _png_no_vacio(out)


class TestPie:
    def test_pie(self, tmp_path):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 4, 9])
        pie_de_figura(ax, "test")
        out = tmp_path / "pie.png"
        plt.savefig(out)
        plt.close()
        assert out.exists()
