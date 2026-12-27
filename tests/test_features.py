import json

import numpy as np
import pandas as pd
import pytest

from src.features import (CAT_FEATURES, FF_DEPENDENT, FREEZE_COLS, MONOTONE, NUM_FEATURES,
                          SIMPLE_NUM_FEATURES, _fraccion_libre, _freeze_frame_row, _geometry)
from src.models import monotone_vector


def test_geometria_punto_de_penal():
    g = _geometry(pd.DataFrame({"x": [108.0], "y": [40.0]})).iloc[0]
    assert g["distancia_arco"] == pytest.approx(12.0)
    # ángulo subtendido por una portería de 8 yd a 12 yd: 2*atan(4/12)
    assert g["angulo"] == pytest.approx(np.degrees(2 * np.arctan(4 / 12)))
    assert g["dentro_del_area"] == 1 and g["dentro_area_chica"] == 0


def test_fraccion_libre_sin_bloqueadores_es_1():
    assert _fraccion_libre(np.array([108.0, 40.0]), [], []) == 1.0


def test_fraccion_libre_bloqueador_central_tapa_parte():
    f = _fraccion_libre(np.array([108.0, 40.0]), [np.array([110.0, 40.0])], [0.6])
    assert 0.0 < f < 1.0


def test_fraccion_libre_ignora_jugadores_detras():
    assert _fraccion_libre(np.array([108.0, 40.0]), [np.array([100.0, 40.0])], [0.6]) == 1.0


def test_freeze_frame_lista_y_json_iguales():
    players = [{"location": [118, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
               {"location": [112, 40], "teammate": False, "position": {"name": "Center Back"}},
               {"location": [111, 30], "teammate": True, "position": {"name": "Center Forward"}}]
    a = _freeze_frame_row(players, 105, 40)
    b = _freeze_frame_row(json.dumps(players), 105, 40)
    assert a == b
    assert a["has_freeze_frame"] == 1
    assert a["n_rivales_en_cono"] == 1           # el portero no cuenta como rival de campo
    assert a["gk_en_cono"] == 1
    assert a["dist_rival_mas_cercano"] == pytest.approx(7.0)
    assert a["n_rivales_cono_amplio"] >= a["n_rivales_en_cono"]


def test_formato_api_position_name():
    players = [{"location": [118, 40], "teammate": False, "position_name": "Goalkeeper"}]
    assert _freeze_frame_row(players, 105, 40)["gk_dist_arco"] == pytest.approx(2.0)


def test_freeze_frame_vacio():
    out = _freeze_frame_row(None, 105, 40)
    assert out["has_freeze_frame"] == 0 and set(out) == set(FREEZE_COLS)


def test_build_features_columnas(feature_df):
    missing = set(NUM_FEATURES + CAT_FEATURES) - set(feature_df.columns)
    assert not missing
    assert feature_df["has_freeze_frame"].eq(1).all()
    assert feature_df["cabezazo_pase_alto"].isin([0, 1]).all()


def test_simple_no_usa_freeze_frame():
    assert not set(SIMPLE_NUM_FEATURES) & FF_DEPENDENT
    assert "distancia_arco" in SIMPLE_NUM_FEATURES


def test_monotone_alineado():
    vec = monotone_vector(NUM_FEATURES, CAT_FEATURES)
    assert len(vec) == len(NUM_FEATURES) + len(CAT_FEATURES)
    for name, sign in MONOTONE.items():
        assert vec[NUM_FEATURES.index(name)] == sign
