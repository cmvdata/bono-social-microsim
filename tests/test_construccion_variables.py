"""Tests para src/construccion_variables.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.construccion_variables import (
    calcular_renta_equivalente,
    construir_variables,
    identificar_familia_numerosa,
    identificar_pensionista_minimo,
)


class TestRentaEquivalente:
    def test_basic(self):
        df = pd.DataFrame({"HY020": [30000.0], "HX240": [1.5]})
        s = calcular_renta_equivalente(df)
        assert s.iloc[0] == pytest.approx(20000.0)

    def test_hx240_cero(self):
        df = pd.DataFrame({"HY020": [30000.0], "HX240": [0.0]})
        s = calcular_renta_equivalente(df)
        assert pd.isna(s.iloc[0])


class TestFamiliaNumerosa:
    def test_3_hijos(self):
        df = pd.DataFrame({"n_hijos_menores_21": [3]})
        assert identificar_familia_numerosa(df).iloc[0]

    def test_2_hijos_no(self):
        df = pd.DataFrame({"n_hijos_menores_21": [2]})
        assert not identificar_familia_numerosa(df).iloc[0]

    def test_columna_ausente(self):
        df = pd.DataFrame({"otra": [1]})
        out = identificar_familia_numerosa(df)
        # Si no hay columna, todos no son FN
        assert not out.iloc[0]


class TestPensionistaMinimo:
    def test_jubilado_renta_baja(self):
        df = pd.DataFrame({
            "situacion_laboral_sustentador": [5],
            "edad_sustentador": [70],
            "HY020": [10_000.0],
        })
        assert identificar_pensionista_minimo(df).iloc[0]

    def test_no_jubilado_renta_baja(self):
        df = pd.DataFrame({
            "situacion_laboral_sustentador": [1],
            "edad_sustentador": [40],
            "HY020": [10_000.0],
        })
        assert not identificar_pensionista_minimo(df).iloc[0]

    def test_columna_ausente(self):
        df = pd.DataFrame({"HY020": [10_000.0]})
        out = identificar_pensionista_minimo(df)
        assert not out.iloc[0]


class TestConstruirVariables:
    def test_columnas_derivadas(self, panel_construido):
        for c in [
            "renta_equivalente",
            "renta_equivalente_bruta",
            "decil_renta",
            "vulnerable",
            "familia_numerosa",
            "pensionista_minimo",
            "ccaa_zona",
            "recibe_bono",
        ]:
            assert c in panel_construido.columns, f"Falta columna {c}"

    def test_decil_rango(self, panel_construido):
        d = panel_construido["decil_renta"].dropna()
        assert d.min() >= 1 and d.max() <= 10

    def test_vulnerable_es_30pct(self, panel_construido):
        # Por construcción, ~30% son vulnerables (P30)
        for anio, sub in panel_construido.groupby("HB010"):
            tasa = (sub["vulnerable"] * sub["DB090"]).sum() / sub["DB090"].sum()
            assert 0.27 <= tasa <= 0.33, f"año {anio}: tasa={tasa:.3f}"

    def test_renta_eq_positiva(self, panel_construido):
        assert (panel_construido["renta_equivalente"].dropna() > 0).all()


class TestVulnerabilidadEnergetica:
    """
    Tests para los targets alternativos de vulnerabilidad energética
    (vuln_any, vuln_strict, vuln_eurostat). Pivote del paper: redefinir
    vulnerabilidad sin usar renta para que el PMT-X no sea tautológico.

    Rangos calibrados a priori sobre cifras Eurostat publicadas para
    España 2022-2025: inability to keep home warm ~17-20%, arrears
    ~7-8%, severe material deprivation ~7-8%.
    """

    def test_vuln_any_prevalencia_ponderada_en_rango(self, panel_real):
        df = panel_real
        w = df["DB090"]
        prev = (df["vuln_any"] * w).sum() / w.sum()
        assert 0.10 <= prev <= 0.30, (
            f"vuln_any prev_ponderada={prev:.4f} fuera de [0.10, 0.30]"
        )

    def test_vuln_strict_prevalencia_ponderada_en_rango(self, panel_real):
        df = panel_real
        w = df["DB090"]
        prev = (df["vuln_strict"] * w).sum() / w.sum()
        assert 0.01 <= prev <= 0.10, (
            f"vuln_strict prev_ponderada={prev:.4f} fuera de [0.01, 0.10]"
        )

    def test_vuln_eurostat_prevalencia_ponderada_en_rango(self, panel_real):
        df = panel_real
        w = df["DB090"]
        prev = (df["vuln_eurostat"] * w).sum() / w.sum()
        assert 0.04 <= prev <= 0.12, (
            f"vuln_eurostat prev_ponderada={prev:.4f} fuera de [0.04, 0.12]"
        )

    def test_strict_subset_de_any(self, panel_real):
        """vuln_strict (intersección) ⊂ vuln_any (unión) por construcción."""
        df = panel_real
        violaciones = ((df["vuln_strict"] == 1) & (df["vuln_any"] == 0)).sum()
        assert violaciones == 0, f"{violaciones} hogares con strict=1 y any=0"

    def test_strict_prev_menor_que_any(self, panel_real):
        df = panel_real
        w = df["DB090"]
        prev_any = (df["vuln_any"] * w).sum() / w.sum()
        prev_strict = (df["vuln_strict"] * w).sum() / w.sum()
        assert prev_strict < prev_any

    def _w_corr(self, x, y, w):
        x = x.to_numpy(dtype=float); y = y.to_numpy(dtype=float); w = w.to_numpy(dtype=float)
        sw = w.sum()
        mx = (x * w).sum() / sw; my = (y * w).sum() / sw
        cov = ((x - mx) * (y - my) * w).sum() / sw
        vx = ((x - mx) ** 2 * w).sum() / sw
        vy = ((y - my) ** 2 * w).sum() / sw
        return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")

    def test_correlacion_vuln_any_con_renta(self, panel_real):
        """rho(vuln_any, vulnerable) debe estar en [0.15, 0.65]: ni
        independencia (los muy pobres tienden a estar privados) ni
        colapso (privación energética != renta-baja)."""
        df = panel_real
        rho = self._w_corr(df["vuln_any"], df["vulnerable"], df["DB090"])
        assert 0.15 <= rho <= 0.65, (
            f"rho(vuln_any, vulnerable)={rho:.3f} fuera de [0.15, 0.65]: "
            "el pivote pierde valor si pobreza energetica y monetaria colapsan"
        )

    def test_correlacion_vuln_eurostat_con_renta(self, panel_real):
        """rho(vuln_eurostat, vulnerable) puede ser mas alta porque
        privación material y pobreza monetaria comparten más varianza."""
        df = panel_real
        rho = self._w_corr(df["vuln_eurostat"], df["vulnerable"], df["DB090"])
        assert 0.20 <= rho <= 0.80, (
            f"rho(vuln_eurostat, vulnerable)={rho:.3f} fuera de [0.20, 0.80]"
        )

    def test_no_calienta_es_binario(self, panel_real):
        assert set(panel_real["no_calienta"].unique()) <= {0, 1}

    def test_atraso_facturas_es_binario(self, panel_real):
        assert set(panel_real["atraso_facturas"].unique()) <= {0, 1}


class TestFamiliaNumerosaPanelReal:
    """
    Tests obligatorios tras el fix del bug de composición (Tp era ID-persona;
    Tr es la fuente correcta y contiene también menores).
    """

    def test_tasa_fn_ponderada_en_rango(self, panel_real):
        """tasa_familia_numerosa ponderada por DB090 ∈ [0.025, 0.045]."""
        df = panel_real
        tasa = (df["familia_numerosa"].astype(float) * df["DB090"]).sum() / df["DB090"].sum()
        assert 0.025 <= tasa <= 0.045, (
            f"tasa_familia_numerosa ponderada = {tasa:.4f} fuera del rango [0.025, 0.045]"
        )

    def test_varianza_fn_no_cero(self, panel_real):
        """familia_numerosa no puede ser constante."""
        assert panel_real["familia_numerosa"].var() > 0

    def test_n_miembros_tr_coincide_hx040(self, panel_real):
        """n_miembros_tr (calculado de Tr) debe coincidir con HX040 oficial INE."""
        coincide = (panel_real["n_miembros_tr"] == panel_real["HX040"]).mean()
        assert coincide >= 0.99, f"coincidencia HX040 vs n_miembros_tr = {coincide:.3f}"

    def test_tiene_menores_varianza(self, panel_real):
        """tiene_menores (feature del PMT-A) no puede ser constante."""
        assert panel_real["tiene_menores"].var() > 0
        # Debe estar en torno al 25-30% de hogares
        tasa = panel_real["tiene_menores"].mean()
        assert 0.20 <= tasa <= 0.35, f"tasa tiene_menores = {tasa:.3f}"
