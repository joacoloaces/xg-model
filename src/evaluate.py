"""Evaluación en test: métricas probabilísticas, benchmark contra el xG de StatsBomb con intervalo
de confianza (bootstrap por partido), desglose por género y competición, calibración e importancia
de variables."""
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.features import CAT_FEATURES, NUM_FEATURES

log = logging.getLogger(__name__)
EPS = 1e-6
SB = "statsbomb_xg"


def expected_calibration_error(y, p, n_bins=10):
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return ece


def compute_metrics(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, p) if y.sum() > 0 else np.nan,
        "ece": expected_calibration_error(y, p),
        "goles": int(y.sum()),
        "xg_total": float(p.sum()),
    }


def _pointwise_log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_vs_reference(y, p, ref, groups, n_boot=1000, seed=42):
    """Diferencia de log loss y Brier (modelo - referencia) con IC 95% por bootstrap de partidos.

    Se remuestrean partidos enteros (no tiros), porque los tiros de un mismo partido no son
    independientes. Diferencia negativa = el modelo es mejor.
    """
    codes, uniq = pd.factorize(groups)
    n_g = len(uniq)
    n = np.bincount(codes, minlength=n_g).astype(float)
    d_ll = np.bincount(codes, _pointwise_log_loss(y, p) - _pointwise_log_loss(y, ref), minlength=n_g)
    d_br = np.bincount(codes, (p - y) ** 2 - (ref - y) ** 2, minlength=n_g)

    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, n_g, n_g), minlength=n_g) for _ in range(n_boot)])
    tot = w @ n
    boot_ll, boot_br = (w @ d_ll) / tot, (w @ d_br) / tot
    lo_ll, hi_ll = np.percentile(boot_ll, [2.5, 97.5])
    lo_br, hi_br = np.percentile(boot_br, [2.5, 97.5])
    return {
        "dif_log_loss": d_ll.sum() / n.sum(), "dif_log_loss_ic_lo": lo_ll, "dif_log_loss_ic_hi": hi_ll,
        "p_modelo_mejor_log_loss": float((boot_ll < 0).mean()),
        "dif_brier": d_br.sum() / n.sum(), "dif_brier_ic_lo": lo_br, "dif_brier_ic_hi": hi_br,
        "n_partidos": int(n_g),
    }


def _load_models(models_dir, leaderboard):
    models = {}
    for name in leaderboard["modelo"]:
        path = models_dir / f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    return models


def _reliability_plot(y, preds, path):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfecta")
    for name, p in preds.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.set_xlabel("xG predicho")
    ax.set_ylabel("Tasa de gol observada")
    ax.set_title("Curva de calibración (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _scatter_vs_sb(y, p, sb, name, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = np.where(y == 1, "limegreen", "red")
    ax.scatter(sb, p, c=colors, s=8, alpha=0.5)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("xG StatsBomb")
    ax.set_ylabel(f"xG {name}")
    ax.set_title(f"{name} vs StatsBomb (verde = gol)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def feature_importance(models):
    """Importancia de cada modelo individual con atributo de importancia (árboles o logreg)."""
    frames = []
    for name, model in models.items():
        if not hasattr(model, "named_steps"):
            continue
        est = model.named_steps["model"]
        names = model.named_steps["prep"].get_feature_names_out()
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float)
        elif hasattr(est, "coef_"):
            imp = np.abs(est.coef_[0])
        else:
            continue
        frames.append(pd.DataFrame({"modelo": name, "feature": names, "importancia": imp / imp.sum()}))
    if not frames:
        return pd.DataFrame(columns=["modelo", "feature", "importancia"])
    return pd.concat(frames).sort_values(["modelo", "importancia"], ascending=[True, False])


def benchmark_table(df, preds, n_boot=1000, seed=42, by=None):
    """Métricas de cada modelo y de StatsBomb + bootstrap vs StatsBomb, opcionalmente por grupo."""
    df = df.reset_index(drop=True)
    has_sb = df["shot_statsbomb_xg"].notna().values
    parts = [("todos", np.ones(len(df), bool))] if by is None else \
        [(g, (df[by] == g).values) for g in sorted(df[by].dropna().unique())]
    rows = []
    for group, mask in parts:
        m = mask & has_sb
        if m.sum() == 0:
            continue
        y, sb, mid = df.loc[m, "goal"].values, df.loc[m, "shot_statsbomb_xg"].astype(float).values, \
            df.loc[m, "match_id"].values
        for name, p in preds.items():
            row = {"grupo": group, "modelo": name, "tiros": int(m.sum()), **compute_metrics(y, p[m])}
            row.update(bootstrap_vs_reference(y, p[m], sb, mid, n_boot, seed))
            rows.append(row)
        rows.append({"grupo": group, "modelo": SB, "tiros": int(m.sum()), **compute_metrics(y, sb)})
    return pd.DataFrame(rows)


def evaluate(test_df, cfg, leaderboard):
    reports = cfg["paths"]["reports_dir"]
    ecfg = cfg.get("evaluation", {})
    n_boot, seed = ecfg.get("n_bootstrap", 1000), cfg["split"].get("random_state", 42)
    test_df = test_df.reset_index(drop=True)
    y = test_df["goal"].values
    X = test_df[NUM_FEATURES + CAT_FEATURES]

    models = _load_models(cfg["paths"]["models_dir"], leaderboard)
    preds = {name: m.predict_proba(X)[:, 1] for name, m in models.items()}

    sb = test_df["shot_statsbomb_xg"].astype(float).values
    has_sb = ~np.isnan(sb)

    results = benchmark_table(test_df, preds, n_boot, seed)
    for name, p in preds.items():
        sel = results["modelo"] == name
        results.loc[sel, "rmse_vs_sb"] = float(np.sqrt(np.mean((p[has_sb] - sb[has_sb]) ** 2)))
        results.loc[sel, "corr_vs_sb"] = float(np.corrcoef(p[has_sb], sb[has_sb])[0, 1])
    results = results.drop(columns="grupo").sort_values("log_loss").reset_index(drop=True)
    results.to_csv(reports / "test_metrics.csv", index=False)

    by_gender = benchmark_table(test_df, preds, n_boot, seed, by="competition_gender")
    by_gender.to_csv(reports / "test_por_genero.csv", index=False)

    candidates = leaderboard[leaderboard["tipo"] != "sin_freeze_frame"]
    best = candidates.loc[candidates["oof_log_loss"].idxmin(), "modelo"]

    test_df = test_df.assign(xg_modelo=preds[best])
    by_comp = (test_df.groupby(["competition_name", "season_name"])
               .agg(tiros=("goal", "size"), goles=("goal", "sum"),
                    xg_modelo=("xg_modelo", "sum"), xg_statsbomb=("shot_statsbomb_xg", "sum"))
               .reset_index().sort_values("tiros", ascending=False))
    by_comp.to_csv(reports / "test_por_competicion.csv", index=False)
    out_cols = ["id", "match_id", "competition_name", "season_name", "competition_gender", "goal",
                "shot_statsbomb_xg", "xg_modelo"]
    out = test_df[out_cols]
    if "simple_model" in preds:
        out = out.assign(xg_sin_freeze_frame=preds["simple_model"])
    out.to_parquet(reports / "test_predicciones.parquet", index=False)

    plot_preds = dict(preds)
    if has_sb.all():
        plot_preds[SB] = sb
    _reliability_plot(y, plot_preds, reports / "calibracion.png")
    _scatter_vs_sb(y[has_sb], preds[best][has_sb], sb[has_sb], best, reports / "scatter_best_vs_sb.png")
    feature_importance(models).to_csv(reports / "feature_importance.csv", index=False)

    summary = {"mejor_modelo": best, "metricas_test": results.to_dict(orient="records"),
               "por_genero": by_gender.to_dict(orient="records")}
    with open(reports / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    _update_metadata(cfg["paths"]["models_dir"], results)

    show = ["modelo", "log_loss", "brier", "roc_auc", "ece", "goles", "xg_total",
            "dif_log_loss", "dif_log_loss_ic_lo", "dif_log_loss_ic_hi"]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        log.info("Resultados en test (split %s):\n%s", cfg["split"].get("strategy"),
                 results[show].round(4).to_string(index=False))
        log.info("Por género:\n%s", by_gender[["grupo"] + show].round(4).to_string(index=False))
        log.info("Mejor modelo (OOF): %s", best)
    return results


def _update_metadata(models_dir, results):
    path = models_dir / "metadata.json"
    if not path.exists():
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["test"] = results.to_dict(orient="records")
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
