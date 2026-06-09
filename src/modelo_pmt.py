"""
Proxy Means Testing (PMT) — DIAGNÓSTICO SECUNDARIO con target de RENTA.

⚠️  Este módulo entrena contra `vulnerable = renta < P30` y funciona como
    baseline TAUTOLÓGICO: el PMT aprende el corte de renta que define el
    propio target (por eso PMT-X, que añade el decil de renta, da AUC=1.0).
    NO es el modelo de cabecera del paper. El modelo titular —target
    `vuln_any` energético, con la renta PROHIBIDA como predictor— vive en
    src/targeting_budget_comparison.py. Su salida (tabla_5_diagnostico_pmt)
    NO se cita en el manuscrito; se conserva solo como contraste interno.

Especificaciones:
    - PMT-A (administrativo): variables observables sin requerir consulta
      cruzada de registros AEAT. Sin renta declarada.
    - PMT-X (ampliado): PMT-A + decil de renta equivalente.

Algoritmos:
    - Logistic Regression L2 (baseline tautológico; NO es el modelo titular).
    - Random Forest (sensibilidad).
    - Gradient Boosting (sensibilidad).

Variable objetivo: `vulnerable = renta_equivalente < P30 ponderado por año`.
Entrenamiento ponderado por DB090 (sample_weight). Selección final por
Precision@N, donde N = nº de beneficiarios calibrados al presupuesto observado.

Reporting honesto: si la mejor especificación PMT no bate a renta pura en
Precision@N por al menos 5 pp, se imprime warning y se documenta como hallazgo.
NO se impone umbral de AUC.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.constantes import ALGORITMOS_PMT, SEMILLA

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Features para cada especificación
# ---------------------------------------------------------------------------
FEATURES_NUMERICAS_BASE = [
    "HX040",                # tamaño hogar
    "edad_sustentador",
    "tiene_menores",
    "tiene_mayores_65",
]

FEATURES_CATEGORICAS_BASE = [
    "HX060",                            # tipo hogar
    "HH010",                            # tipo vivienda
    "HH021",                            # régimen de tenencia
    "ccaa_zona",                        # CCAA agrupada
    "DB100",                            # nivel urbanización
    "situacion_laboral_sustentador",
    "nivel_educativo_sustentador",
    "nacionalidad_hogar",
]


def preparar_features_pmt_administrativo(df: pd.DataFrame) -> pd.DataFrame:
    """
    PMT-A: 12 features observables sin renta ni acceso AEAT.
    """
    cols = FEATURES_NUMERICAS_BASE + FEATURES_CATEGORICAS_BASE
    return df[cols].copy()


def preparar_features_pmt_ampliado(df: pd.DataFrame) -> pd.DataFrame:
    """PMT-X: PMT-A + decil de renta."""
    cols = FEATURES_NUMERICAS_BASE + ["decil_renta"] + FEATURES_CATEGORICAS_BASE
    return df[cols].copy()


# ---------------------------------------------------------------------------
# Pipeline de preprocesamiento
# ---------------------------------------------------------------------------
def _ajustar_features(X: pd.DataFrame) -> tuple[ColumnTransformer, pd.DataFrame]:
    """
    Construye el preprocesador (StandardScaler + OneHotEncoder) e imputa
    NaN en numéricas (mediana) y categóricas ('missing').
    """
    num = [c for c in X.columns if c in FEATURES_NUMERICAS_BASE + ["decil_renta"]]
    cat = [c for c in X.columns if c in FEATURES_CATEGORICAS_BASE]

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_imp = X.copy()
    for c in num:
        X_imp[c] = pd.to_numeric(X_imp[c], errors="coerce")
        X_imp[c] = X_imp[c].fillna(X_imp[c].median())
    for c in cat:
        X_imp[c] = X_imp[c].fillna("missing").astype(str)
    return pre, X_imp


def _construir_clasificador(algoritmo: str):
    """Constructor de cada clasificador con hiperparámetros fijos."""
    if algoritmo == "logit":
        return LogisticRegression(
            C=1.0, max_iter=2000, random_state=SEMILLA, solver="lbfgs",
        )
    if algoritmo == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=SEMILLA, n_jobs=-1,
        )
    if algoritmo == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEMILLA,
        )
    raise ValueError(f"Algoritmo no reconocido: {algoritmo}")


# ---------------------------------------------------------------------------
# Entrenamiento y evaluación
# ---------------------------------------------------------------------------
def entrenar_modelos_pmt(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series,
    especificacion: str,
) -> dict[str, Pipeline]:
    """
    Entrena los tres algoritmos sobre la especificación dada, ponderando
    por `sample_weight` (DB090).

    Args:
        X_train: features (PMT-A o PMT-X).
        y_train: variable objetivo (vulnerable, 0/1).
        sample_weight: pesos de elevación (DB090).
        especificacion: 'PMT-A' o 'PMT-X' (sólo para logging).

    Returns:
        dict {algoritmo: pipeline ajustado}.
    """
    pre, X_imp = _ajustar_features(X_train)
    sw = pd.to_numeric(sample_weight, errors="coerce").fillna(1.0).clip(lower=0).to_numpy()

    modelos: dict[str, Pipeline] = {}
    for alg in ALGORITMOS_PMT:
        clf = _construir_clasificador(alg)
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_imp, y_train, clf__sample_weight=sw)
        modelos[alg] = pipe
        log.info("[%s][%s] entrenado sobre %d obs", especificacion, alg, len(X_imp))
    return modelos


def _metricas_at_n(
    y_true: np.ndarray, scores: np.ndarray, pesos: np.ndarray, n_top: int
) -> tuple[float, float, float]:
    """
    Precision@N / Recall@N / F1@N ponderadas por `pesos`.

    Selecciona los `n_top` hogares con mayor score (sin ponderar) y calcula
    las métricas con los pesos. Si n_top excede len(scores), se clipa.
    """
    n_top = max(1, min(len(scores), int(n_top)))
    orden = np.argsort(-scores)
    seleccionados = np.zeros(len(scores), dtype=int)
    seleccionados[orden[:n_top]] = 1
    p = precision_score(y_true, seleccionados, sample_weight=pesos, zero_division=0)
    r = recall_score(y_true, seleccionados, sample_weight=pesos, zero_division=0)
    f = f1_score(y_true, seleccionados, sample_weight=pesos, zero_division=0)
    return float(p), float(r), float(f)


def evaluar_modelos_pmt(
    modelos: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight: pd.Series,
    n_top: int,
    X_renta: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Evalúa cada modelo + benchmarks (aleatorio, renta pura) sobre el test,
    ponderando todas las métricas por `sample_weight`.

    Args:
        modelos: dict {algoritmo: pipeline}.
        X_test: features.
        y_test: variable objetivo (vulnerable).
        sample_weight: pesos DB090.
        n_top: nº de hogares calibrados al presupuesto.
        X_renta: serie de renta equivalente (para benchmark renta pura).

    Returns:
        DataFrame con [modelo, auc, precision_at_n, recall_at_n, f1_at_n, n_top].
    """
    _, X_imp = _ajustar_features(X_test)
    y_arr = y_test.to_numpy().astype(int)
    pesos_arr = pd.to_numeric(sample_weight, errors="coerce").fillna(1.0).clip(lower=0).to_numpy()

    filas: list[dict] = []
    for nombre, pipe in modelos.items():
        scores = pipe.predict_proba(X_imp)[:, 1]
        try:
            auc = float(roc_auc_score(y_arr, scores, sample_weight=pesos_arr))
        except ValueError:
            auc = float("nan")
        p, r, f = _metricas_at_n(y_arr, scores, pesos_arr, n_top)
        filas.append({
            "modelo": nombre,
            "auc": auc,
            "precision_at_n": p,
            "recall_at_n": r,
            "f1_at_n": f,
            "n_top": n_top,
        })

    # Benchmark aleatorio
    rng = np.random.default_rng(SEMILLA)
    scores_rand = rng.random(len(y_arr))
    p, r, f = _metricas_at_n(y_arr, scores_rand, pesos_arr, n_top)
    filas.append({
        "modelo": "benchmark_aleatorio",
        "auc": 0.5, "precision_at_n": p, "recall_at_n": r, "f1_at_n": f, "n_top": n_top,
    })

    # Benchmark renta pura
    if X_renta is not None:
        renta = pd.to_numeric(X_renta, errors="coerce").reindex(y_test.index).to_numpy()
        renta = np.where(np.isnan(renta), np.inf, renta)
        scores_renta = -renta
        try:
            auc_r = float(roc_auc_score(y_arr, scores_renta, sample_weight=pesos_arr))
        except ValueError:
            auc_r = float("nan")
        p, r, f = _metricas_at_n(y_arr, scores_renta, pesos_arr, n_top)
        filas.append({
            "modelo": "benchmark_renta_pura",
            "auc": auc_r, "precision_at_n": p, "recall_at_n": r, "f1_at_n": f, "n_top": n_top,
        })

    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Pipeline completo del PMT
# ---------------------------------------------------------------------------
def diagnostico_completo_pmt(
    panel: pd.DataFrame,
    anios_train: tuple[int, ...] = (2022, 2023, 2024),
    anio_test: int = 2025,
    n_top: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, Pipeline]]:
    """
    Entrena PMT-A y PMT-X (3 algoritmos cada uno), evalúa sobre `anio_test`
    y devuelve tabla de diagnóstico + modelos finales.

    Variable objetivo: `vulnerable` (renta_equivalente < P30).
    """
    if "vulnerable" not in panel.columns:
        raise KeyError("El panel debe tener 'vulnerable' antes del PMT.")

    train = panel[panel["HB010"].isin(anios_train)].copy()
    test = panel[panel["HB010"] == anio_test].copy()
    if train.empty or test.empty:
        raise ValueError(f"Train ({anios_train}) o test ({anio_test}) vacíos.")

    y_train = train["vulnerable"].astype(int)
    y_test = test["vulnerable"].astype(int)
    w_train = train["DB090"]
    w_test = test["DB090"]

    if n_top is None:
        # Por defecto el ~24% de hogares (cobertura observada del BSE)
        n_top = int(len(test) * 0.24)

    X_train_a = preparar_features_pmt_administrativo(train)
    X_test_a = preparar_features_pmt_administrativo(test)
    modelos_a = entrenar_modelos_pmt(X_train_a, y_train, w_train, "PMT-A")

    X_train_x = preparar_features_pmt_ampliado(train)
    X_test_x = preparar_features_pmt_ampliado(test)
    modelos_x = entrenar_modelos_pmt(X_train_x, y_train, w_train, "PMT-X")

    eval_a = evaluar_modelos_pmt(
        modelos_a, X_test_a, y_test, w_test, n_top, X_renta=test["renta_equivalente"]
    )
    eval_a["especificacion"] = "PMT-A"
    eval_x = evaluar_modelos_pmt(
        modelos_x, X_test_x, y_test, w_test, n_top, X_renta=test["renta_equivalente"]
    )
    eval_x["especificacion"] = "PMT-X"
    df_diag = pd.concat([eval_a, eval_x], ignore_index=True)

    # Reporting honesto
    bench_renta = df_diag[df_diag["modelo"] == "benchmark_renta_pura"]["precision_at_n"].max()
    mejor_pmt = df_diag[
        ~df_diag["modelo"].str.startswith("benchmark")
    ]["precision_at_n"].max()
    if not np.isnan(mejor_pmt) and not np.isnan(bench_renta):
        diferencia_pp = (mejor_pmt - bench_renta) * 100
        if diferencia_pp < 5.0:
            log.warning(
                "PMT NO bate a renta pura por ≥5pp en Precision@N "
                "(mejor PMT=%.3f vs renta pura=%.3f, diff=%.1fpp). "
                "Reportar honestamente como hallazgo en el paper.",
                mejor_pmt, bench_renta, diferencia_pp,
            )

    return df_diag, modelos_a, modelos_x


def seleccionar_mejor_modelo(
    df_diag: pd.DataFrame,
    modelos_a: dict[str, Pipeline],
    modelos_x: dict[str, Pipeline],
    preferir_logit: bool = True,
) -> tuple[str, str, Pipeline]:
    """
    Selecciona el modelo de cabecera para el paper.

    Si `preferir_logit=True`, devuelve la mejor combinación PMT-{A,X} × logit
    (modelo principal del paper). Si no, el de mayor Precision@N entre todos.
    """
    no_bench = df_diag[~df_diag["modelo"].str.startswith("benchmark")].copy()
    if no_bench.empty:
        raise ValueError("df_diag no contiene modelos PMT.")

    if preferir_logit:
        sub = no_bench[no_bench["modelo"] == "logit"]
        if not sub.empty:
            fila = sub.loc[sub["precision_at_n"].idxmax()]
            spec = fila["especificacion"]
            return spec, "logit", (modelos_a if spec == "PMT-A" else modelos_x)["logit"]

    fila = no_bench.loc[no_bench["precision_at_n"].idxmax()]
    spec = fila["especificacion"]
    alg = fila["modelo"]
    return spec, alg, (modelos_a if spec == "PMT-A" else modelos_x)[alg]
