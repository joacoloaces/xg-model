"""Tests de la API con modelos pequeños entrenados al vuelo (no dependen del .joblib real)."""
import importlib
import sys

import joblib
import pytest

from src.features import CAT_FEATURES, FEATURE_SETS, NUM_FEATURES
from src.models import build_pipeline

GK = {"x": 118, "y": 40, "goalkeeper": True}


@pytest.fixture(scope="module")
def client(tmp_path_factory, feature_df):
    from fastapi.testclient import TestClient
    d = tmp_path_factory.mktemp("models")
    X, y = feature_df[NUM_FEATURES + CAT_FEATURES], feature_df["goal"].values
    params = {"n_estimators": 60, "max_depth": 3}
    joblib.dump(build_pipeline("xgboost", params, *FEATURE_SETS["full"], n_jobs=1).fit(X, y), d / "full.joblib")
    joblib.dump(build_pipeline("xgboost", params, *FEATURE_SETS["simple"], n_jobs=1).fit(X, y), d / "simple.joblib")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(d / "full.joblib"))
    mp.setenv("SIMPLE_MODEL_PATH", str(d / "simple.joblib"))
    mp.setenv("MODEL_VERSION", "test")
    sys.modules.pop("api.server", None)
    server = importlib.import_module("api.server")
    yield TestClient(server.app)
    mp.undo()
    sys.modules.pop("api.server", None)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["simple_model"] is True


def test_predict_sin_jugadores_usa_modelo_simple(client):
    r = client.post("/predict", json={"x": 108, "y": 40})
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "simple" and 0 < body["xg"] < 1 and body["freeze_frame"] is None
    assert body["geometry"]["distancia_arco"] == pytest.approx(12.0)


def test_predict_con_jugadores_usa_modelo_completo(client):
    players = [GK, {"x": 111, "y": 40}, {"x": 112, "y": 30, "teammate": True}]
    r = client.post("/predict", json={"x": 105, "y": 40, "players": players})
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "full"
    ff = body["freeze_frame"]
    assert ff["n_rivales_en_cono"] == 1 and ff["gk_en_cono"] == 1 and ff["n_companeros_area"] == 1


def test_lista_vacia_equivale_a_sin_jugadores(client):
    a = client.post("/predict", json={"x": 100, "y": 30, "players": []}).json()
    b = client.post("/predict", json={"x": 100, "y": 30}).json()
    assert a["model_used"] == "simple" and a["xg"] == b["xg"]


def test_sin_pase_clave(client):
    r = client.post("/predict", json={"x": 100, "y": 40, "has_key_pass": False})
    assert r.status_code == 200


@pytest.mark.parametrize("payload", [
    {"x": 130, "y": 40},
    {"x": 100, "y": -1},
    {"x": 100, "y": 40, "shot_body_part": "Mano"},
    {"x": 100, "y": 40, "players": [GK, GK]},
    {"x": 100, "y": 40, "players": [{"x": 118, "y": 40, "goalkeeper": True, "teammate": True}]},
    {"x": 100, "y": 40, "players": [{"x": 50, "y": 40}] * 22},
])
def test_validacion(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_feature_options_y_model_info(client):
    assert "shot_body_part" in client.get("/feature-options").json()
    assert client.get("/model-info").json()["version"] == "test"


def test_penal_usa_tasa_historica(client):
    r = client.post("/predict", json={"x": 90, "y": 20, "shot_type": "Penalty", "players": [GK]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "penalty" and 0.7 < body["xg"] < 0.85
    assert body["geometry"]["x"] == 108.0 and body["geometry"]["y"] == 40.0
    assert "Penalty" in client.get("/feature-options").json()["shot_type"]
