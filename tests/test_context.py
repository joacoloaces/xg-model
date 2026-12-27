"""Contexto previo al tiro (src.data_loader._context_features): sin fuga de información."""
import pytest

pytest.importorskip("statsbombpy")
import pandas as pd  # noqa: E402

from src.data_loader import _context_features  # noqa: E402


def _ev(i, etype, team, minute, second, **kw):
    return {"id": f"e{i}", "index": i, "type": etype, "team_id": team, "possession_team_id": team,
            "possession": kw.pop("possession", 1), "minute": minute, "second": second,
            "period": 1, "location": kw.pop("location", [60.0, 40.0]), "player_id": kw.pop("player", 9),
            **kw}


def test_marcador_y_tiempo_previos():
    events = pd.DataFrame([
        _ev(0, "Pass", 1, 0, 0, location=[50.0, 40.0]),
        _ev(1, "Shot", 1, 0, 10, location=[100.0, 40.0], shot_outcome="Goal"),
        _ev(2, "Pass", 2, 1, 0, possession=2),
        _ev(3, "Shot", 1, 2, 0, location=[110.0, 40.0], possession=3, shot_outcome="Saved"),
    ])
    ctx = _context_features(events).set_index("id")
    # el primer tiro no conoce su propio gol
    assert ctx.loc["e1", "score_diff"] == 0
    assert ctx.loc["e3", "score_diff"] == 1
    assert ctx.loc["e3", "secs_since_team_last_shot"] == 110
    assert ctx.loc["e1", "prev_type"] == "Pass"
    assert ctx.loc["e1", "poss_progress_x"] == pytest.approx(50.0)
