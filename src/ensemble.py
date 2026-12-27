"""Stacking: regresión logística sobre los logits de los modelos base.

En lugar de promediar a ciegas todas las combinaciones de k modelos (y elegir la mejor sobre los
mismos OOF que luego se reportan), el meta-modelo aprende cuánto pesa cada modelo base a partir
de sus predicciones out-of-fold. Es una sola decisión, con 1 coeficiente por modelo base.
"""
import copy

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fresh_copy(model):
    """Copia sin compartir estado, lista para reajustar desde cero.

    Se usa en lugar de sklearn.clone porque CatBoost modifica `cat_features` en su constructor
    y clone() lo rechaza. Para todos los modelos de este proyecto, fit() reentrena desde cero.
    """
    return copy.deepcopy(model)


def grouped_oof(model, X, y, groups, cv):
    """Predicciones out-of-fold sin sklearn.clone (ver fresh_copy)."""
    oof = np.full(len(y), np.nan)
    for tr, va in cv.split(X, y, groups):
        m = fresh_copy(model).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def make_meta(random_state=42):
    # Pocas variables (una por modelo base) y muchos datos: regularización suave.
    return LogisticRegression(C=10.0, max_iter=1000, random_state=random_state)


class StackingEnsemble:
    """Modelo base -> logit(p) -> regresión logística. Interfaz tipo sklearn (predict_proba)."""

    def __init__(self, base_models, meta):
        self.base_models = dict(base_models)
        self.meta = meta

    @property
    def names(self):
        return list(self.base_models)

    @property
    def weights(self):
        return dict(zip(self.names, self.meta.coef_[0].round(4).tolist()),
                    intercept=round(float(self.meta.intercept_[0]), 4))

    def base_logits(self, X):
        return np.column_stack([logit(m.predict_proba(X)[:, 1]) for m in self.base_models.values()])

    def predict_proba(self, X):
        return self.meta.predict_proba(self.base_logits(X))

    @staticmethod
    def oof_meta_predictions(oof_matrix, y, groups, cv, random_state=42):
        """Predicción OOF del propio meta-modelo (para medirlo sin sesgo optimista)."""
        return cross_val_predict(make_meta(random_state), logit(oof_matrix), y, groups=groups,
                                 cv=cv, method="predict_proba")[:, 1]

    def refit(self, X, y, groups=None, cv=None, refit_meta=True, random_state=42):
        """Reentrena los modelos base sobre (X, y) con los mismos hiperparámetros.

        refit_meta=True: el meta-modelo se reaprende con predicciones OOF nuevas (requiere cv y
        groups). refit_meta=False: se conservan los pesos aprendidos (mucho más barato, para LOCO).
        """
        bases = {n: fresh_copy(m) for n, m in self.base_models.items()}
        meta = self.meta
        if refit_meta:
            oof = np.column_stack([grouped_oof(m, X, y, groups, cv) for m in bases.values()])
            meta = make_meta(random_state).fit(logit(oof), y)
        for m in bases.values():
            m.fit(X, y)
        return StackingEnsemble(bases, meta)


def refit_model(model, X, y, groups=None, cv=None, refit_meta=True):
    """Reentrena un pipeline individual o un StackingEnsemble con sus hiperparámetros actuales."""
    if isinstance(model, StackingEnsemble):
        return model.refit(X, y, groups=groups, cv=cv, refit_meta=refit_meta)
    return fresh_copy(model).fit(X, y)
