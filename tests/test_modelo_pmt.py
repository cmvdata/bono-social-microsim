"""Tests para src/modelo_pmt.py — NO se impone umbral de AUC."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modelo_pmt import (
    ALGORITMOS_PMT,
    _ajustar_features,
    _construir_clasificador,
    _metricas_at_n,
    diagnostico_completo_pmt,
    entrenar_modelos_pmt,
    evaluar_modelos_pmt,
    preparar_features_pmt_administrativo,
    preparar_features_pmt_ampliado,
    seleccionar_mejor_modelo,
)


class TestFeatures:
    def test_pmt_a_no_decil(self, panel_construido):
        X = preparar_features_pmt_administrativo(panel_construido)
        assert "decil_renta" not in X.columns

    def test_pmt_x_si_decil(self, panel_construido):
        X = preparar_features_pmt_ampliado(panel_construido)
        assert "decil_renta" in X.columns


class TestConstruirClasificador:
    def test_algoritmos_validos(self):
        for alg in ALGORITMOS_PMT:
            assert _construir_clasificador(alg) is not None

    def test_algoritmo_invalido(self):
        with pytest.raises(ValueError):
            _construir_clasificador("xgb_no_existe")


class TestMetricasAtN:
    def test_perfectas(self):
        y = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        pesos = np.array([1.0, 1.0, 1.0, 1.0])
        p, r, f = _metricas_at_n(y, scores, pesos, n_top=2)
        assert p == 1.0 and r == 1.0

    def test_n_top_excede_se_clipa(self):
        y = np.array([1, 0])
        scores = np.array([0.9, 0.1])
        pesos = np.array([1.0, 1.0])
        p, r, f = _metricas_at_n(y, scores, pesos, n_top=10**9)
        assert 0.0 <= p <= 1.0


class TestPipeline:
    def test_predicciones_son_probabilidades(self, panel_construido):
        train = panel_construido[panel_construido["HB010"].isin([2022, 2023])]
        X = preparar_features_pmt_administrativo(train)
        y = train["vulnerable"].astype(int)
        w = train["DB090"]
        modelos = entrenar_modelos_pmt(X, y, w, "PMT-A")
        _, X_imp = _ajustar_features(X)
        for alg, pipe in modelos.items():
            probs = pipe.predict_proba(X_imp)[:, 1]
            assert ((probs >= 0) & (probs <= 1)).all(), alg

    def test_diagnostico_completo(self, panel_construido):
        diag, ma, mx = diagnostico_completo_pmt(panel_construido)
        assert {"PMT-A", "PMT-X"}.issubset(set(diag["especificacion"].unique()))
        assert "benchmark_aleatorio" in diag["modelo"].values
        assert "benchmark_renta_pura" in diag["modelo"].values
        # Todas las precisiones en [0, 1]
        assert (diag["precision_at_n"].between(0, 1)).all()

    def test_seleccionar_mejor(self, panel_construido):
        diag, ma, mx = diagnostico_completo_pmt(panel_construido)
        spec, alg, pipe = seleccionar_mejor_modelo(diag, ma, mx, preferir_logit=True)
        assert spec in {"PMT-A", "PMT-X"}
        assert alg == "logit"  # cabecera del paper

    def test_seleccionar_mejor_general(self, panel_construido):
        diag, ma, mx = diagnostico_completo_pmt(panel_construido)
        spec, alg, pipe = seleccionar_mejor_modelo(diag, ma, mx, preferir_logit=False)
        assert spec in {"PMT-A", "PMT-X"}
        assert alg in ALGORITMOS_PMT


class TestEvaluacion:
    def test_evaluar_funciona(self, panel_construido):
        train = panel_construido[panel_construido["HB010"] == 2022]
        test = panel_construido[panel_construido["HB010"] == 2023]
        X = preparar_features_pmt_administrativo(train)
        Xt = preparar_features_pmt_administrativo(test)
        y = train["vulnerable"].astype(int)
        yt = test["vulnerable"].astype(int)
        modelos = entrenar_modelos_pmt(X, y, train["DB090"], "PMT-A")
        df = evaluar_modelos_pmt(
            modelos, Xt, yt, test["DB090"], n_top=100, X_renta=test["renta_equivalente"]
        )
        assert "auc" in df.columns
        assert "precision_at_n" in df.columns
