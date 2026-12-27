import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.ensemble import StackingEnsemble, logit, make_meta, refit_model
from src.evaluate import bootstrap_vs_reference, compute_metrics
from src.features import CAT_FEATURES, FEATURE_SETS, NUM_FEATURES
from src.models import REGISTRY, build_pipeline

PARAMS = {"logreg": {"C": 1.0}, "xgboost": {"n_estimators": 30, "max_depth": 3},
          "lightgbm": {"n_estimators": 30, "num_leaves": 8}, "catboost": {"iterations": 30, "depth": 3}}


@pytest.fixture(scope="module")
def data(feature_df):
    return feature_df[NUM_FEATURES + CAT_FEATURES], feature_df["goal"].values, feature_df["match_id"].values


@pytest.mark.parametrize("name", list(REGISTRY))
@pytest.mark.parametrize("feature_set", ["full", "simple"])
def test_pipeline_entrena_y_predice(data, name, feature_set):
    X, y, _ = data
    num, cat = FEATURE_SETS[feature_set]
    m = build_pipeline(name, PARAMS[name], num, cat, n_jobs=1).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert p.shape == (len(y),) and np.all((p > 0) & (p < 1))


def test_monotonia_distancia(data):
    """Con restricción monótona, alejarse del arco nunca sube el xG (resto fijo)."""
    X, y, _ = data
    num, cat = FEATURE_SETS["simple"]
    m = build_pipeline("xgboost", {"n_estimators": 80, "max_depth": 4}, num, cat, n_jobs=1).fit(X, y)
    row = X.iloc[[0]].copy()
    rows = row.loc[row.index.repeat(30)].reset_index(drop=True)
    rows["distancia_arco"] = np.linspace(2, 40, 30)
    p = m.predict_proba(rows)[:, 1]
    assert np.all(np.diff(p) <= 1e-9)


def test_stacking_refit_con_catboost(data):
    X, y, groups = data
    num, cat = FEATURE_SETS["full"]
    bases = {n: build_pipeline(n, PARAMS[n], num, cat, n_jobs=1).fit(X, y) for n in ("logreg", "catboost")}
    oof = np.column_stack([b.predict_proba(X)[:, 1] for b in bases.values()])
    stack = StackingEnsemble(bases, make_meta().fit(logit(oof), y))
    assert stack.predict_proba(X).shape == (len(y), 2)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    refit = refit_model(stack, X, y, groups=groups, cv=cv)          # reaprende el meta-modelo
    cheap = refit_model(stack, X, y, refit_meta=False)              # conserva los pesos
    assert np.allclose(cheap.meta.coef_, stack.meta.coef_)
    assert refit.predict_proba(X).shape == (len(y), 2)
    assert set(stack.weights) == {"logreg", "catboost", "intercept"}


def test_bootstrap_identicos_da_cero():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    p = rng.uniform(0.01, 0.5, 500)
    out = bootstrap_vs_reference(y, p, p, rng.integers(0, 50, 500), n_boot=100)
    assert out["dif_log_loss"] == 0 and out["dif_log_loss_ic_lo"] == 0 and out["dif_log_loss_ic_hi"] == 0


def test_bootstrap_detecta_mejor_modelo():
    rng = np.random.default_rng(1)
    truth = rng.uniform(0.02, 0.6, 4000)
    y = (rng.random(4000) < truth).astype(int)
    out = bootstrap_vs_reference(y, truth, np.full(4000, y.mean()), rng.integers(0, 200, 4000), n_boot=200)
    assert out["dif_log_loss_ic_hi"] < 0 and out["p_modelo_mejor_log_loss"] == 1.0


def test_compute_metrics_basicas():
    y = np.array([0, 1, 0, 1])
    m = compute_metrics(y, np.array([0.1, 0.9, 0.2, 0.8]))
    assert m["roc_auc"] == 1.0 and m["goles"] == 2
