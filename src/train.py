"""Entrenamiento.

1. Por cada modelo, búsqueda de hiperparámetros con Optuna (TPE) minimizando el log loss medio de
   una StratifiedGroupKFold por partido. Los folds se evalúan en orden y los trials que van peor
   que la mediana se podan (MedianPruner) sin terminar todos los folds.
2. Las predicciones out-of-fold (OOF) del mejor trial se guardan: son las que se usan para el
   leaderboard y para el stacking, sin tocar el test.
3. Stacking: regresión logística sobre los logits OOF de todos los modelos base.
4. Modelo sin freeze frame (para el simulador cuando no se colocan jugadores).

Salidas: outputs/models/{modelo}.joblib, best_model.joblib, simple_model.joblib, metadata.json
y outputs/reports/cv_leaderboard.csv, oof_predicciones.parquet, optuna_{modelo}.csv.
"""
import json
import logging
import platform
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata

import joblib
import numpy as np
from joblib import Parallel, delayed
import optuna
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.ensemble import StackingEnsemble, logit, make_meta
from src.features import CAT_FEATURES, FEATURE_SETS, NUM_FEATURES
from src.models import REGISTRY, available_models, build_pipeline

log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CV_GROUPS = {"match": "match_id", "competition": "competition_name"}
EPS = 1e-6
STACK_NAME = "stacking"
# Modelos de un solo hilo: sus folds se entrenan en paralelo (sin poda); el resto usa todos los
# hilos por modelo y evalúa los folds en serie para poder podar trials.
SINGLE_THREADED = {"logreg"}
TRACKED_PACKAGES = ["scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas", "scipy",
                    "joblib", "optuna"]


def oof_metrics(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return {"oof_log_loss": log_loss(y, p), "oof_brier": brier_score_loss(y, p),
            "oof_roc_auc": roc_auc_score(y, p)}


def make_cv(tcfg):
    return StratifiedGroupKFold(n_splits=tcfg.get("cv_folds", 5), shuffle=True,
                                random_state=tcfg.get("random_state", 42))


def tune_model(name, X, y, groups, cv, tcfg, feature_set="full", n_trials=None):
    """Optuna sobre `name`. Devuelve (pipeline ajustado en todo X, oof del mejor trial, params, study)."""
    num, cat = FEATURE_SETS[feature_set]
    rs = tcfg.get("random_state", 42)
    n_jobs = tcfg.get("n_jobs", -1)
    monotone = tcfg.get("monotone", True)
    folds = list(cv.split(X, y, groups))
    best = {"loss": np.inf, "oof": None}

    def fit_fold(params, tr, va):
        pipe = build_pipeline(name, params, num, cat, rs, 1, monotone)
        return va, pipe.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]

    def objective(trial):
        params = REGISTRY[name].space(trial)
        oof = np.full(len(y), np.nan)
        losses = []
        if name in SINGLE_THREADED:
            # cada proceso copia los datos: se limita para no agotar la RAM
            for va, p in Parallel(n_jobs=min(len(folds), tcfg.get("fold_jobs", 2)))(
                    delayed(fit_fold)(params, tr, va) for tr, va in folds):
                oof[va] = p
            folds_iter = []
        else:
            folds_iter = folds
        for k, (tr, va) in enumerate(folds_iter):
            pipe = build_pipeline(name, params, num, cat, rs, n_jobs, monotone)
            pipe.fit(X.iloc[tr], y[tr])
            oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
            losses.append(log_loss(y[va], np.clip(oof[va], EPS, 1 - EPS)))
            trial.report(float(np.mean(losses)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        loss = log_loss(y, np.clip(oof, EPS, 1 - EPS))
        if loss < best["loss"]:
            best.update(loss=loss, oof=oof)
        return loss

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=rs),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        study_name=f"{name}_{feature_set}",
    )
    def progress(study, trial):
        done = trial.number + 1
        if done % 5 == 0:
            log.info("  %s [%s]: %d trials | mejor %.4f", name, feature_set, done, study.best_value)

    study.optimize(objective, n_trials=n_trials or tcfg.get("n_trials", 30), callbacks=[progress])
    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    log.info("%s [%s]: %d trials (%d podados) | mejor OOF log loss %.4f",
             name, feature_set, len(study.trials), n_pruned, study.best_value)

    final = build_pipeline(name, study.best_params, num, cat, rs, n_jobs, monotone).fit(X, y)
    return final, best["oof"], study.best_params, study


def _versions():
    out = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pass
    return out


def train_models(train_df, cfg):
    tcfg = cfg["training"]
    models_dir, reports_dir = cfg["paths"]["models_dir"], cfg["paths"]["reports_dir"]
    rs = tcfg.get("random_state", 42)

    X = train_df[NUM_FEATURES + CAT_FEATURES]
    y = train_df["goal"].values
    cv_group = tcfg.get("cv_group", "match")
    groups = train_df[CV_GROUPS[cv_group]].values
    n_groups = len(np.unique(groups))
    if n_groups < tcfg.get("cv_folds", 5):
        raise ValueError(f"cv_group={cv_group}: hay {n_groups} grupos, menos que cv_folds")
    log.info("CV agrupada por %s (%d grupos) | restricciones monótonas: %s",
             cv_group, n_groups, tcfg.get("monotone", True))
    cv = make_cv(tcfg)

    names = available_models(tcfg["models"])
    if not names:
        raise RuntimeError("No hay ningún modelo disponible para entrenar")

    fitted, oof, rows = {}, {}, []
    for name in names:
        log.info("Entrenando %s ...", name)
        n_trials = tcfg.get("n_trials_per_model", {}).get(name)
        fitted[name], oof[name], params, study = tune_model(name, X, y, groups, cv, tcfg, n_trials=n_trials)
        study.trials_dataframe().to_csv(reports_dir / f"optuna_{name}.csv", index=False)
        joblib.dump(fitted[name], models_dir / f"{name}.joblib")
        rows.append({"modelo": name, "tipo": "individual", "miembros": name,
                     **oof_metrics(y, oof[name]), "params": params})

    # --- stacking
    if tcfg.get("stacking", True) and len(fitted) >= 2:
        oof_matrix = np.column_stack([oof[n] for n in names])
        stack_oof = StackingEnsemble.oof_meta_predictions(oof_matrix, y, groups, cv, rs)
        stack = StackingEnsemble({n: fitted[n] for n in names},
                                 make_meta(rs).fit(logit(oof_matrix), y))
        oof[STACK_NAME] = stack_oof
        fitted[STACK_NAME] = stack
        joblib.dump(stack, models_dir / f"{STACK_NAME}.joblib")
        rows.append({"modelo": STACK_NAME, "tipo": "stacking", "miembros": "+".join(names),
                     **oof_metrics(y, stack_oof), "params": stack.weights})
        log.info("Stacking | pesos %s", stack.weights)

    # --- modelo sin freeze frame
    simple_name = tcfg.get("simple_model")
    if simple_name:
        log.info("Entrenando modelo sin freeze frame (%s) ...", simple_name)
        simple, simple_oof, params, _ = tune_model(simple_name, X, y, groups, cv, tcfg, "simple",
                                                   n_trials=tcfg.get("n_trials_simple", 15))
        joblib.dump(simple, models_dir / "simple_model.joblib")
        oof["simple_model"] = simple_oof
        rows.append({"modelo": "simple_model", "tipo": "sin_freeze_frame", "miembros": simple_name,
                     **oof_metrics(y, simple_oof), "params": params})

    for r in rows:
        log.info("%-14s | OOF log loss %.4f | Brier %.4f | AUC %.4f",
                 r["modelo"], r["oof_log_loss"], r["oof_brier"], r["oof_roc_auc"])

    pd.DataFrame(oof).assign(goal=y, match_id=train_df["match_id"].values) \
        .to_parquet(reports_dir / "oof_predicciones.parquet", index=False)
    leaderboard = pd.DataFrame(rows).sort_values("oof_log_loss").reset_index(drop=True)
    leaderboard.to_csv(reports_dir / "cv_leaderboard.csv", index=False)

    # El mejor se elige solo entre modelos con freeze frame (el simple es otro caso de uso)
    candidates = leaderboard[leaderboard["tipo"] != "sin_freeze_frame"]
    best_name = candidates.loc[candidates["oof_log_loss"].idxmin(), "modelo"]
    joblib.dump(fitted[best_name], models_dir / "best_model.joblib")
    log.info("best_model: %s", best_name)

    meta = {
        "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best_name,
        "simple_model": simple_name,
        "n_tiros_train": int(len(y)),
        "n_partidos_train": int(train_df["match_id"].nunique()),
        "split": cfg["split"],
        "training": {k: v for k, v in tcfg.items() if k != "n_jobs"},
        "features": {"num": NUM_FEATURES, "cat": CAT_FEATURES,
                     "simple_num": FEATURE_SETS["simple"][0], "simple_cat": FEATURE_SETS["simple"][1]},
        "versiones": _versions(),
        "oof": leaderboard.drop(columns=["params"]).to_dict(orient="records"),
    }
    with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    return leaderboard
