import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import BOOL_COLS, CONTEXT_BOOL, CONTEXT_NUM  # noqa: E402


def make_raw_shots(n=600, seed=0):
    """Tiros sintéticos con el formato de salida de clean_shots (incluye freeze frame)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(85, 119, n)
    y = rng.uniform(15, 65, n)
    df = pd.DataFrame({"x": x, "y": y, "minute": rng.integers(0, 95, n),
                       "match_id": rng.integers(0, 60, n)})
    for c in BOOL_COLS + CONTEXT_BOOL:
        df[c] = (rng.random(n) < 0.15).astype(int)
    for c in CONTEXT_NUM:
        df[c] = rng.uniform(0, 30, n)
    df["period"] = rng.integers(1, 3, n)
    df["play_pattern"] = rng.choice(["Regular Play", "From Corner", "From Counter"], n)
    df["shot_body_part"] = rng.choice(["Right Foot", "Left Foot", "Head"], n)
    df["shot_technique"] = rng.choice(["Normal", "Volley"], n)
    df["shot_type"] = "Open Play"
    df["prev_type"] = rng.choice(["Pass", "Carry"], n)
    df["kp_height"] = rng.choice(["Ground Pass", "High Pass", "None"], n)
    df["kp_type"] = "None"
    df["kp_technique"] = "None"
    frames = []
    for i in range(n):
        players = [{"location": [rng.uniform(116, 120), rng.uniform(37, 43)], "teammate": False,
                    "position": {"name": "Goalkeeper"}}]
        for _ in range(rng.integers(0, 5)):
            players.append({"location": [rng.uniform(x[i], 120), rng.uniform(25, 55)],
                            "teammate": bool(rng.random() < 0.3), "position": {"name": "Center Back"}})
        frames.append(players)
    df["shot_freeze_frame"] = frames
    dist = np.hypot(120 - x, 40 - y)
    df["goal"] = (rng.random(n) < 1 / (1 + np.exp(0.15 * dist - 1))).astype(int)
    return df


@pytest.fixture(scope="session")
def raw_shots():
    return make_raw_shots()


@pytest.fixture(scope="session")
def feature_df(raw_shots):
    from src.features import build_features
    return build_features(raw_shots, verbose=False)
