"""Robustez del resultado frente a StatsBomb con otros splits.

El split principal (por partido, al azar) comparte temporadas, equipos y jugadores entre train y
test, así que es optimista. Aquí se reentrena el mejor modelo, con sus hiperparámetros ya elegidos,
usando splits más exigentes:
  * temporal:     train antes de split.temporal_cutoff, test desde esa fecha.
  * competition:  test = split.test_competitions (torneos de selecciones), nunca vistos en train.
El stacking se reentrena por completo (bases + meta-modelo con OOF nuevos sobre el train del split).
"""
import logging

import joblib
import pandas as pd

from src.ensemble import refit_model
from src.evaluate import benchmark_table
from src.features import CAT_FEATURES, NUM_FEATURES
from src.split import split_shots
from src.train import CV_GROUPS, make_cv

log = logging.getLogger(__name__)
FEATURES = NUM_FEATURES + CAT_FEATURES


def run_robustness(df, cfg):
    rcfg = cfg.get("robustness", {})
    models_dir, reports = cfg["paths"]["models_dir"], cfg["paths"]["reports_dir"]
    n_boot = cfg.get("evaluation", {}).get("n_bootstrap", 1000)
    tcfg = cfg["training"]
    groups_col = CV_GROUPS[tcfg.get("cv_group", "match")]

    templates = {"best_model": joblib.load(models_dir / "best_model.joblib")}
    if (models_dir / "simple_model.joblib").exists():
        templates["simple_model"] = joblib.load(models_dir / "simple_model.joblib")

    tables = []
    for strategy in rcfg.get("strategies", ["temporal", "competition"]):
        log.info("Robustez: split %s", strategy)
        train, test = split_shots(df, {**cfg["split"], "strategy": strategy})
        preds = {}
        for name, template in templates.items():
            model = refit_model(template, train[FEATURES], train["goal"].values,
                                groups=train[groups_col].values, cv=make_cv(tcfg))
            preds[name] = model.predict_proba(test[FEATURES])[:, 1]
        for by in (None, "competition_gender"):
            t = benchmark_table(test, preds, n_boot, by=by)
            tables.append(t.assign(split=strategy))

    out = pd.concat(tables, ignore_index=True)
    cols = ["split", "grupo", "modelo"] + [c for c in out.columns if c not in ("split", "grupo", "modelo")]
    out = out[cols]
    out.to_csv(reports / "robustez.csv", index=False)

    show = ["split", "grupo", "modelo", "tiros", "log_loss", "brier", "xg_total", "goles",
            "dif_log_loss", "dif_log_loss_ic_lo", "dif_log_loss_ic_hi", "p_modelo_mejor_log_loss"]
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        log.info("Robustez vs StatsBomb:\n%s", out[show].round(4).to_string(index=False))
    return out
