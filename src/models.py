"""Registro de modelos: preprocesado por tipo de modelo y espacios de búsqueda para Optuna.

Cada modelo se construye como Pipeline(prep, model) a partir de (num_cols, cat_cols), así el mismo
código sirve para el modelo completo y para el modelo sin freeze frame. El ColumnTransformer
selecciona columnas por nombre: se le puede pasar un DataFrame con columnas de más.

Preprocesado:
  * linear   (logreg):            imputación + indicador de faltantes + escalado, one-hot.
  * tree     (xgboost, lightgbm): numéricas tal cual (manejan NaN), categóricas a códigos
                                  ordinales; admite restricciones monótonas.
  * catboost:                     numéricas tal cual, categóricas como texto (nativas de CatBoost).
"""
import logging
from dataclasses import dataclass
from typing import Callable

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import MONOTONE

log = logging.getLogger(__name__)
MIN_CATEGORY_FREQ = 20


def _linear_prep(num_cols, cat_cols):
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQ,
                        sparse_output=False)
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)],
                             verbose_feature_names_out=False)


def _tree_prep(num_cols, cat_cols):
    cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                         encoded_missing_value=-1, min_frequency=MIN_CATEGORY_FREQ)
    return ColumnTransformer([("num", "passthrough", num_cols), ("cat", cat, cat_cols)],
                             verbose_feature_names_out=False)


def _catboost_prep(num_cols, cat_cols):
    # salida pandas: CatBoost necesita las categóricas como texto, no como float
    return ColumnTransformer([("num", "passthrough", num_cols), ("cat", "passthrough", cat_cols)],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def monotone_vector(num_cols, cat_cols):
    """Restricciones en el orden de salida de _tree_prep (numéricas y luego categóricas)."""
    return [MONOTONE.get(c, 0) for c in num_cols] + [0] * len(cat_cols)


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def _logreg_make(params, num, cat, rs, n_jobs, monotone):
    return LogisticRegression(solver="liblinear", max_iter=2000, random_state=rs, **params)


def _logreg_space(trial):
    return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "l1_ratio": trial.suggest_categorical("l1_ratio", [0.0, 1.0])}


def _xgboost_make(params, num, cat, rs, n_jobs, monotone):
    from xgboost import XGBClassifier
    extra = {"monotone_constraints": tuple(monotone_vector(num, cat))} if monotone else {}
    return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=n_jobs,
                         random_state=rs, **extra, **params)


def _xgboost_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 900),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10, log=True),
    }


def _lightgbm_make(params, num, cat, rs, n_jobs, monotone):
    from lightgbm import LGBMClassifier
    extra = {"monotone_constraints": monotone_vector(num, cat)} if monotone else {}
    return LGBMClassifier(n_jobs=n_jobs, random_state=rs, verbose=-1, subsample_freq=1,
                          **extra, **params)


def _lightgbm_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 900),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10, log=True),
    }


def _catboost_make(params, num, cat, rs, n_jobs, monotone):
    from catboost import CatBoostClassifier
    cat_idx = list(range(len(num), len(num) + len(cat)))
    return CatBoostClassifier(verbose=0, thread_count=n_jobs, random_seed=rs,
                              allow_writing_files=False, cat_features=cat_idx, **params)


def _catboost_space(trial):
    return {
        "iterations": trial.suggest_int("iterations", 300, 1200),
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
    }


@dataclass(frozen=True)
class ModelSpec:
    prep: Callable
    make: Callable
    space: Callable


REGISTRY = {
    "logreg": ModelSpec(_linear_prep, _logreg_make, _logreg_space),
    "xgboost": ModelSpec(_tree_prep, _xgboost_make, _xgboost_space),
    "lightgbm": ModelSpec(_tree_prep, _lightgbm_make, _lightgbm_space),
    "catboost": ModelSpec(_catboost_prep, _catboost_make, _catboost_space),
}


def build_pipeline(name, params, num_cols, cat_cols, random_state=42, n_jobs=-1, monotone=True):
    spec = REGISTRY[name]
    model = spec.make(params, num_cols, cat_cols, random_state, n_jobs, monotone)
    return Pipeline([("prep", spec.prep(num_cols, cat_cols)), ("model", model)])


def available_models(names):
    """Filtra los modelos desconocidos o cuya librería no está instalada."""
    out = []
    for name in names:
        if name not in REGISTRY:
            log.warning("Modelo desconocido '%s', se omite", name)
            continue
        try:
            build_pipeline(name, {}, ["x"], [])
        except ImportError as e:
            log.warning("No se pudo importar '%s' (%s), se omite", name, e)
            continue
        out.append(name)
    return out
