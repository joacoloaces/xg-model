"""Orquestador del pipeline xG.

Pasos: download -> features -> train -> evaluate -> robustness   (extra: loco)
Ejemplos:
    python main.py
    python main.py --steps train evaluate robustness
    python main.py --competitions "La Liga" "Premier League" --min-season 2015
    python main.py --max-matches 50 --models logreg xgboost --n-trials 5
    python main.py --steps train evaluate --split competition --cv-group competition
    python main.py --steps loco
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import load_config, setup_logging

STEPS = ["download", "features", "train", "evaluate", "robustness"]
EXTRA_STEPS = ["loco"]
log = logging.getLogger("main")


def parse_args():
    ap = argparse.ArgumentParser(description="Pipeline de expected goals con StatsBomb Open Data")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    ap.add_argument("--steps", nargs="+", choices=STEPS + EXTRA_STEPS + ["all"], default=["all"])
    ap.add_argument("--competitions", nargs="+")
    ap.add_argument("--min-season", type=int)
    ap.add_argument("--max-matches", type=int)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--n-trials", type=int, help="trials de Optuna por modelo")
    ap.add_argument("--split", choices=["group", "temporal", "competition"])
    ap.add_argument("--test-competitions", nargs="+")
    ap.add_argument("--cv-group", choices=["match", "competition"])
    ap.add_argument("--no-monotone", action="store_true", help="sin restricciones monótonas")
    ap.add_argument("--refresh", action="store_true")
    return ap.parse_args()


def apply_overrides(cfg, args):
    data, training = cfg["data"], cfg["training"]
    if args.competitions:
        data["competitions"] = args.competitions
    if args.min_season:
        data["min_season"] = args.min_season
    if args.max_matches:
        data["max_matches"] = args.max_matches
    if args.refresh:
        data["refresh"] = True
    if args.models:
        training["models"] = args.models
    if args.n_trials:
        training["n_trials"] = args.n_trials
        training["n_trials_simple"] = min(training.get("n_trials_simple", args.n_trials), args.n_trials)
    if args.no_monotone:
        training["monotone"] = False
    if args.split:
        cfg["split"]["strategy"] = args.split
    if args.test_competitions:
        cfg["split"]["test_competitions"] = args.test_competitions
    if args.cv_group:
        training["cv_group"] = args.cv_group
    return cfg


def main():
    setup_logging()
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    steps = STEPS if "all" in args.steps else [s for s in STEPS + EXTRA_STEPS if s in args.steps]
    paths = cfg["paths"]
    features_path = paths["processed_dir"] / "shots_features.parquet"

    # imports perezosos: `download` necesita statsbombpy, `train` necesita optuna, etc.
    if "download" in steps:
        from src.data_loader import download_shots
        log.info("=== Descarga ===")
        download_shots(cfg)

    if "features" in steps:
        from src.features import build_features
        from src.preprocessing import clean_shots
        log.info("=== Limpieza y features ===")
        shots = pd.read_parquet(paths["interim_dir"] / "shots.parquet")
        build_features(clean_shots(shots, cfg)).to_parquet(features_path, index=False)

    if "train" in steps:
        from src.split import split_shots
        from src.train import train_models
        log.info("=== Split y entrenamiento ===")
        train, test = split_shots(pd.read_parquet(features_path), cfg["split"])
        train.to_parquet(paths["processed_dir"] / "train.parquet", index=False)
        test.to_parquet(paths["processed_dir"] / "test.parquet", index=False)
        lb = train_models(train, cfg).drop(columns=["params"])
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(lb.round(4).to_string(index=False))

    if "evaluate" in steps:
        from src.evaluate import evaluate
        log.info("=== Evaluación en test ===")
        test = pd.read_parquet(paths["processed_dir"] / "test.parquet")
        evaluate(test, cfg, pd.read_csv(paths["reports_dir"] / "cv_leaderboard.csv"))

    if "robustness" in steps:
        from src.robustness import run_robustness
        log.info("=== Robustez: splits temporal y por competición ===")
        run_robustness(pd.read_parquet(features_path), cfg)

    if "loco" in steps:
        from src.loco import run_loco
        log.info("=== Extra: leave-one-competition-out ===")
        run_loco(pd.read_parquet(features_path), cfg)

    log.info("Pipeline terminado")


if __name__ == "__main__":
    main()
