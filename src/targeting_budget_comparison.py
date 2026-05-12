"""
Comparación EI-EE de tres estrategias de targeting bajo restricción
presupuestaria, sobre tres definiciones alternativas de vulnerabilidad
ENERGÉTICA observada (no monetaria).

Pivote del paper: redefinir vulnerabilidad como pobreza energética
(HH050==2 OR HS021∈{1,2}) en lugar de renta < P30, para que el PMT
estructural deje de ser tautológico contra renta y aporte señal real.

Targets (jerarquía decidida a priori, NO post-hoc):
    - vuln_any       PRINCIPAL — pobreza energética amplia (~22% prev).
    - vuln_strict    ROBUSTEZ INTERNA — intersección estricta (~3.7% prev).
    - vuln_eurostat  ROBUSTEZ EXTERNA — vhMATDEP (~7.9% prev). El PMT
                     NO se entrena sobre este target; solo se evalúan los
                     PMTs entrenados sobre vuln_any/vuln_strict contra él.

Decisiones operativas documentadas:
    - Split por edición (train 2022-2024, test 2025). La ECV transversal
      Base 2013 NO expone id_hogar persistente, por lo que NO se puede
      hacer GroupKFold por hogar. Limitación: ~75% de los hogares de
      2025 son en realidad los mismos que en 2024 por estructura
      rotatoria interna del INE → leakage no descartable. Se reporta
      en log y aquí.
    - DB090 como sample_weight tanto en train pool 2022-2024 como en
      métricas. Limitación: DB090 es peso transversal por edición; al
      poolizar 3 años, la suma triplica la población. Para fines de
      clasificación es defendible porque el modelo aprende patrones
      relativos, no agregados poblacionales. Se documenta.
    - Costo por hogar: heterogéneo según `src/presupuesto.py` (opción b).
      Sensibilidad con coste uniforme (opción a) se reporta aparte.
    - Logit L2 con C=0.5 fijo. Sin tuning de hiperparámetros.

Outputs (NO sobrescriben los del paper original):
    - output/tablas/tabla_targeting_budget_comparison.csv
    - output/figuras/fig2_ei_ee_quadrant.png
    - output/logs/log_targeting_budget.json

Autor: Carlo Vilches <cvilchce15@alumnes.ub.edu>.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.presupuesto import _subsidio_serie

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuración: features y jerarquía
# ---------------------------------------------------------------------------
FEATURES_NUMERICAS: tuple[str, ...] = (
    "edad_sustentador",
    "n_menores",
    "n_mayores_65",
    "HX040",
    "HH030",
)

FEATURES_CATEGORICAS: tuple[str, ...] = (
    "HH021",
    "ccaa_zona",
    "sexo_sustentador",
    "HX060",
    "DB100",
    "nivel_educativo_sustentador",
    "situacion_laboral_sustentador",
    "nacionalidad_hogar",
)

# Variables explícitamente PROHIBIDAS como features (leakage o tautología)
FEATURES_PROHIBIDAS: frozenset[str] = frozenset({
    # Componentes de renta o derivadas
    "HY020", "HY010", "HY050N", "HY080N",
    "renta_equivalente", "renta_equivalente_bruta", "decil_renta",
    "vulnerable",
    # Statu quo (leakage de la política actual)
    "HS022", "recibe_bono",
    # Componentes/derivadas de los targets de privación
    "HH050", "HS021", "vhMATDEP",
    "no_calienta", "atraso_facturas",
    "vuln_any", "vuln_strict", "vuln_eurostat",
})

RESULTS_HIERARCHY: dict[str, dict] = {
    "primary": {
        "target": "vuln_any",
        "description": "Pobreza energetica amplia (HH050=2 OR HS021 in {1,2})",
        "report_in_abstract": True,
    },
    "robustness_internal": {
        "target": "vuln_strict",
        "description": "Pobreza energetica estricta (HH050=2 AND HS021 in {1,2})",
        "report_in_abstract": False,
    },
    "robustness_external": {
        "target": "vuln_eurostat",
        "description": "Privacion material EU-SILC (vhMATDEP=1)",
        "report_in_abstract": False,
        "evaluate_only": True,  # NO se entrena PMT sobre este target
    },
}

ANIOS_TRAIN: tuple[int, ...] = (2022, 2023, 2024)
ANIO_TEST: int = 2025

SEED_MODEL: int = 42       # sklearn / split del KFold
SEED_BOOTSTRAP: int = 2024  # bootstrap (paso 3)
LOGIT_C: float = 0.5
N_SPLITS_OOF: int = 5


# ---------------------------------------------------------------------------
# Pipeline de modelo
# ---------------------------------------------------------------------------
def _verificar_features_no_prohibidas() -> None:
    """Salvaguarda contra cambios futuros que metan leakage."""
    todas = set(FEATURES_NUMERICAS) | set(FEATURES_CATEGORICAS)
    intersec = todas & FEATURES_PROHIBIDAS
    if intersec:
        raise ValueError(
            f"Features prohibidas en la lista: {intersec}. "
            "Estas variables filtran renta o el propio target."
        )


def make_pipeline() -> Pipeline:
    """Pipeline: imputación implícita por OneHot/Scaler + Logit L2 C=0.5."""
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(FEATURES_NUMERICAS)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(FEATURES_CATEGORICAS),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        C=LOGIT_C,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED_MODEL,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def prepare_xy(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Devuelve X (features), y (target binario), w (DB090).

    NaN en numéricas → imputa por la mediana del propio subset
    (sklearn no maneja NaN en LogisticRegression). NaN en categóricas
    → 'missing' como nivel propio.
    """
    _verificar_features_no_prohibidas()

    X = df[list(FEATURES_NUMERICAS) + list(FEATURES_CATEGORICAS)].copy()
    for c in FEATURES_NUMERICAS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        X[c] = X[c].fillna(X[c].median())
    for c in FEATURES_CATEGORICAS:
        X[c] = X[c].fillna("missing").astype(str)

    y = df[target].astype(int)
    w = pd.to_numeric(df["DB090"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return X, y, w


# ---------------------------------------------------------------------------
# AUC out-of-fold + AUC test 2025
# ---------------------------------------------------------------------------
@dataclass
class PmtTrainResult:
    target: str
    n_train: int
    n_pos_train: int
    n_test: int
    n_pos_test: int
    auc_oof: float
    auc_test: float
    auc_per_fold: list[float]
    pipeline: Pipeline
    test_scores: np.ndarray = field(repr=False)
    test_y: np.ndarray = field(repr=False)
    test_weights: np.ndarray = field(repr=False)
    test_index: pd.Index = field(repr=False)


def train_pmt_oof(
    df_panel: pd.DataFrame,
    target: str,
    anios_train: tuple[int, ...] = ANIOS_TRAIN,
    anio_test: int = ANIO_TEST,
    n_splits: int = N_SPLITS_OOF,
    seed: int = SEED_MODEL,
) -> PmtTrainResult:
    """
    Entrena un PMT logit sobre `target`:
      1. Split temporal: train ediciones `anios_train`, test edición `anio_test`.
      2. K-fold estratificado dentro de train para AUC out-of-fold (ponderado
         por DB090).
      3. Refit sobre el train completo y predicción sobre test.

    AUC ponderado por DB090 en ambos casos.
    """
    train = df_panel[df_panel["HB010"].isin(anios_train)].copy()
    test = df_panel[df_panel["HB010"] == anio_test].copy()
    if train.empty or test.empty:
        raise ValueError(f"train={len(train)} test={len(test)} — algún subset vacío")

    X_train, y_train, w_train = prepare_xy(train, target)
    X_test, y_test, w_test = prepare_xy(test, target)

    if y_train.sum() == 0 or y_train.sum() == len(y_train):
        raise ValueError(f"target={target!r} en train no tiene ambas clases")

    # OOF estratificado dentro de train
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(y_train), dtype=float)
    aucs_per_fold: list[float] = []
    y_train_arr = y_train.to_numpy()
    w_train_arr = w_train.to_numpy()

    for fold_idx, (idx_tr, idx_va) in enumerate(skf.split(X_train, y_train_arr)):
        pipe = make_pipeline()
        pipe.fit(
            X_train.iloc[idx_tr],
            y_train_arr[idx_tr],
            clf__sample_weight=w_train_arr[idx_tr],
        )
        scores_va = pipe.predict_proba(X_train.iloc[idx_va])[:, 1]
        oof_scores[idx_va] = scores_va
        try:
            auc_fold = float(
                roc_auc_score(
                    y_train_arr[idx_va], scores_va,
                    sample_weight=w_train_arr[idx_va],
                )
            )
        except ValueError:
            auc_fold = float("nan")
        aucs_per_fold.append(auc_fold)
        log.info(
            "[%s][fold %d/%d] AUC=%.4f n_va=%d n_pos_va=%d",
            target, fold_idx + 1, n_splits, auc_fold, len(idx_va),
            int(y_train_arr[idx_va].sum()),
        )

    auc_oof = float(roc_auc_score(y_train_arr, oof_scores, sample_weight=w_train_arr))

    # Refit completo y test
    pipe_final = make_pipeline()
    pipe_final.fit(X_train, y_train_arr, clf__sample_weight=w_train_arr)
    test_scores = pipe_final.predict_proba(X_test)[:, 1]
    auc_test = float(
        roc_auc_score(y_test.to_numpy(), test_scores, sample_weight=w_test.to_numpy())
    )

    return PmtTrainResult(
        target=target,
        n_train=len(y_train),
        n_pos_train=int(y_train.sum()),
        n_test=len(y_test),
        n_pos_test=int(y_test.sum()),
        auc_oof=auc_oof,
        auc_test=auc_test,
        auc_per_fold=aucs_per_fold,
        pipeline=pipe_final,
        test_scores=test_scores,
        test_y=y_test.to_numpy(),
        test_weights=w_test.to_numpy(),
        test_index=test.index,
    )


# ---------------------------------------------------------------------------
# Evaluación de escenarios bajo restricción presupuestaria
# ---------------------------------------------------------------------------
def costos_heterogeneos_test(df_test: pd.DataFrame, anio: int) -> np.ndarray:
    """Coste anual del subsidio (€) por hogar en `df_test` para `anio` (opción b)."""
    return _subsidio_serie(df_test, anio).to_numpy()


def evaluar_escenario(
    scores: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    costos: np.ndarray,
    presupuesto: float,
    ascending: bool,
) -> dict[str, float]:
    """
    Selección greedy por score bajo presupuesto. Devuelve EI, EE, Coverage
    ponderados por DB090.

      - ascending=True  → menor score primero (renta: pobre = prioridad).
      - ascending=False → mayor score primero (PMT: prob alta = prioridad).
      - costo_pop = w_i * costo_i (coste poblacional del hogar i).
      - Se selecciona mientras la suma acumulada de costo_pop ≤ presupuesto.
    """
    orden = np.argsort(scores, kind="mergesort")
    if not ascending:
        orden = orden[::-1]

    costo_pop = weights * costos
    coste_acum = np.cumsum(costo_pop[orden])
    n_sel = int(np.searchsorted(coste_acum, presupuesto, side="right"))

    sel = np.zeros(len(scores), dtype=bool)
    sel[orden[:n_sel]] = True

    w_tp = float((weights * sel * y_true).sum())
    w_sel = float((weights * sel).sum())
    w_tgt = float((weights * y_true).sum())

    ei = 1.0 - w_tp / w_sel if w_sel > 0 else float("nan")
    cov = w_tp / w_tgt if w_tgt > 0 else float("nan")
    ee = 1.0 - cov
    return {"EI": ei, "EE": ee, "Coverage": cov, "n_selected": n_sel}


def bootstrap_escenarios(
    scenarios: dict[str, dict],
    weights: np.ndarray,
    n_reps: int = 1000,
    seed: int = 2024,
) -> pd.DataFrame:
    """
    Bootstrap no-paramétrico del set test (resampleo con reemplazo de hogares).
    `scenarios[name] = {scores, y_true, costos, presupuesto, ascending}`.

    El presupuesto se fija a partir de la muestra completa (no se recalcula
    por réplica) — el bootstrap captura variabilidad de las métricas, no del
    presupuesto.
    """
    n = len(weights)
    rng = np.random.default_rng(seed)
    idx_reps = rng.integers(0, n, size=(n_reps, n))

    filas = []
    for nombre, sc in scenarios.items():
        for r in range(n_reps):
            idx = idx_reps[r]
            res = evaluar_escenario(
                sc["scores"][idx],
                sc["y_true"][idx],
                weights[idx],
                sc["costos"][idx],
                sc["presupuesto"],
                sc["ascending"],
            )
            filas.append({"scenario": nombre, "rep": r, **res})
    return pd.DataFrame(filas)


def resumen_bootstrap(
    df_boot: pd.DataFrame, df_point: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """Junta point estimate + IC percentil 95% por escenario y métrica."""
    lo, hi = alpha / 2, 1 - alpha / 2
    metrics = ["EI", "EE", "Coverage"]
    filas = []
    for esc in df_point["scenario"]:
        fila = {"scenario": esc}
        for m in metrics:
            point = float(df_point.loc[df_point["scenario"] == esc, m].iloc[0])
            vals = df_boot.loc[df_boot["scenario"] == esc, m].to_numpy()
            fila[f"{m}_point"] = point
            fila[f"{m}_lo"] = float(np.quantile(vals, lo))
            fila[f"{m}_hi"] = float(np.quantile(vals, hi))
        filas.append(fila)
    return pd.DataFrame(filas)
