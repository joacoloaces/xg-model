"""Copia el modelo entrenado a models/ (lo que sirve la API) y regenera api/feature_options.json.

Uso (tras `python main.py`):
    python scripts/export_api_assets.py                 # versión = fecha de hoy
    python scripts/export_api_assets.py --version 2.1.0
    python scripts/export_api_assets.py --config otra/config.yaml --dest otra/carpeta

Archivos que escribe:
    models/xg_model.joblib         <- outputs/models/best_model.joblib
    models/xg_model_simple.joblib  <- outputs/models/simple_model.joblib (si existe)
    models/metadata.json           <- outputs/models/metadata.json + "version"
    api/feature_options.json       <- categorías vistas en train
"""
import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.preprocessing import CAT_COLS, CONTEXT_CAT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--version", default=date.today().strftime("%Y.%m.%d"))
    ap.add_argument("--dest", default=str(ROOT / "models"))
    ap.add_argument("--options", default=str(ROOT / "api" / "feature_options.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    src_dir, dest = cfg["paths"]["models_dir"], Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src_dir / "best_model.joblib", dest / "xg_model.joblib")
    simple = src_dir / "simple_model.joblib"
    if simple.exists():
        shutil.copy2(simple, dest / "xg_model_simple.joblib")
    else:
        (dest / "xg_model_simple.joblib").unlink(missing_ok=True)
        print("AVISO: no hay simple_model.joblib; la API usará el modelo completo sin freeze frame")

    meta_path = src_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["version"] = args.version
    shots_path = cfg["paths"]["interim_dir"] / "shots.parquet"
    if shots_path.exists():
        pens = pd.read_parquet(shots_path, columns=["shot_type", "shot_outcome", "period"])
        pens = pens[(pens["shot_type"] == "Penalty") & (pens["period"] != 5)]   # sin tandas
        meta["penalty_xg"] = round(float((pens["shot_outcome"] == "Goal").mean()), 4)
        meta["penalty_n"] = int(len(pens))
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    train = pd.read_parquet(cfg["paths"]["processed_dir"] / "train.parquet", columns=CAT_COLS + CONTEXT_CAT)
    options = {c: train[c].value_counts().index.astype(str).tolist() for c in CAT_COLS + CONTEXT_CAT}
    Path(args.options).write_text(json.dumps(options, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"Exportado versión {args.version} a {dest} (modelo: {meta.get('best_model', '?')})")


if __name__ == "__main__":
    main()
