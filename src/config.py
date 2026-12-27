import logging
import os
from pathlib import Path

import yaml

DATA_KEYS = ("raw_dir", "interim_dir", "processed_dir")


def load_config(path="config.yaml"):
    """Carga el YAML y resuelve rutas (relativas al archivo de config, o a XG_DATA_ROOT para datos)."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_root = os.getenv("XG_DATA_ROOT")
    for key, value in cfg["paths"].items():
        p = Path(value).expanduser()
        if not p.is_absolute():
            base = Path(data_root).expanduser() if (data_root and key in DATA_KEYS) else path.parent
            # "data/raw" -> "<XG_DATA_ROOT>/raw"
            if data_root and key in DATA_KEYS and p.parts and p.parts[0] == "data":
                p = Path(*p.parts[1:])
            p = base / p
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = p
    return cfg


def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
