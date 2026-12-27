"""FastAPI backend para inferencia de xG.

Modos de predicción:
  * Penal (shot_type="Penalty"): el modelo no se entrena con penales (son un tiro fijo desde 12 yd
    sin defensores); se devuelve su tasa de conversión histórica (models/metadata.json:penalty_xg).
  * Con `players` (posiciones de portero, defensores y compañeros): se construye un freeze frame
    y las features se calculan con exactamente el mismo código que en entrenamiento
    (src.features.build_features). Se usa el modelo completo.
  * Sin `players`: se usa el modelo sin freeze frame, entrenado solo con geometría, tipo de tiro
    y contexto. Es el xG "medio" para esa situación, sin inventar posiciones de defensores.

Configuración por variables de entorno:
  MODEL_PATH         modelo completo                (def.: models/xg_model.joblib)
  SIMPLE_MODEL_PATH  modelo sin freeze frame        (def.: models/xg_model_simple.joblib)
  MODEL_VERSION      etiqueta de versión            (def.: la de models/metadata.json o "dev")
  CORS_ORIGINS       orígenes permitidos, coma      (def.: http://localhost:5173,http://127.0.0.1:5173)
  LOG_LEVEL          INFO | DEBUG ...               (def.: INFO)
  DISABLE_DOCS       "1" desactiva /docs            (def.: docs activas)
"""
import json
import logging
import os
import sys
from pathlib import Path
from typing import Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # para importar src.* (y para deserializar el modelo)

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from src.features import CAT_FEATURES, FREEZE_COLS, NUM_FEATURES, build_features
from src.preprocessing import BOOL_COLS, CAT_COLS, CONTEXT_BOOL, CONTEXT_CAT, CONTEXT_NUM

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
log = logging.getLogger("xg-api")

# ---------------------------------------------------------------------------
# Artefactos (se cargan una vez; si falta el modelo principal el servicio no arranca)
# ---------------------------------------------------------------------------
API_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "xg_model.joblib"))
SIMPLE_MODEL_PATH = Path(os.getenv("SIMPLE_MODEL_PATH", MODELS_DIR / "xg_model_simple.joblib"))
METADATA_PATH = MODEL_PATH.parent / "metadata.json"
CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

OPTIONS = json.loads((API_DIR / "feature_options.json").read_text(encoding="utf-8"))
METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
MODEL_VERSION = os.getenv("MODEL_VERSION") or METADATA.get("version", "dev")
# Conversión de penales en StatsBomb Open Data (sin tandas): 852/1117 = 0,763
PENALTY_XG = float(METADATA.get("penalty_xg", 0.763))
PENALTY_SPOT = (108.0, 40.0)
# "Penalty" no está en las categorías de entrenamiento: se resuelve antes del modelo
OPTIONS["shot_type"] = [t for t in OPTIONS["shot_type"] if t != "Penalty"] + ["Penalty"]

if not MODEL_PATH.exists():
    raise RuntimeError(f"No existe el modelo en {MODEL_PATH}. Define MODEL_PATH o ejecuta "
                       "scripts/export_api_assets.py.")
model = joblib.load(MODEL_PATH)
simple_model = joblib.load(SIMPLE_MODEL_PATH) if SIMPLE_MODEL_PATH.exists() else None
log.info("Modelo cargado: %s | sin freeze frame: %s | versión %s", MODEL_PATH.name,
         SIMPLE_MODEL_PATH.name if simple_model is not None else "NO", MODEL_VERSION)
if simple_model is None:
    log.warning("Sin modelo simple: las peticiones sin `players` usarán el modelo completo "
                "con el freeze frame vacío (menos fiable).")

app = FastAPI(
    title="xG Model API",
    version="2.0",
    docs_url=None if os.getenv("DISABLE_DOCS") == "1" else "/docs",
    redoc_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

CATEGORICAL_FIELDS = CAT_COLS + CONTEXT_CAT
KP_NUM = ["kp_length", "kp_angle", "kp_start_x", "kp_start_y"]
KP_BOOL = ["kp_cross", "kp_through_ball", "kp_cut_back", "kp_switch"]
KP_CAT = ["kp_height", "kp_type", "kp_technique"]


# ---------------------------------------------------------------------------
# Esquema de entrada
# ---------------------------------------------------------------------------
class PlayerInput(BaseModel):
    """Un jugador del freeze frame (coordenadas StatsBomb)."""
    x: float = Field(..., ge=0, le=120)
    y: float = Field(..., ge=0, le=80)
    teammate: bool = False
    goalkeeper: bool = False

    @model_validator(mode="after")
    def _gk_is_rival(self):
        if self.goalkeeper and self.teammate:
            raise ValueError("el portero del freeze frame debe ser rival (teammate=false)")
        return self


class ShotInput(BaseModel):
    """Un tiro simulado (coordenadas StatsBomb: campo 120x80, portería en x=120)."""
    x: float = Field(..., ge=0, le=120, description="Posición X del tiro (0-120 yardas)")
    y: float = Field(..., ge=0, le=80, description="Posición Y del tiro (0-80 yardas)")

    minute: int = Field(default=45, ge=0, le=130)
    period: int = Field(default=1, ge=1, le=4)

    under_pressure: bool = False
    shot_first_time: bool = False
    shot_one_on_one: bool = False
    shot_open_goal: bool = False
    shot_redirect: bool = False
    shot_follows_dribble: bool = False
    shot_aerial_won: bool = False

    play_pattern: str = "Regular Play"
    shot_body_part: str = "Right Foot"
    shot_technique: str = "Normal"
    shot_type: str = "Open Play"

    score_diff: int = Field(default=0, ge=-15, le=15)
    secs_since_prev_event: float = Field(default=5.0, ge=0, le=3600)
    poss_elapsed_s: float = Field(default=10.0, ge=0, le=3600)
    poss_n_passes: int = Field(default=3, ge=0, le=200)
    poss_progress_x: float = Field(default=30.0, ge=-120, le=120)
    secs_since_team_last_shot: Optional[float] = Field(default=120.0, ge=0, le=10000)
    carry_length: float = Field(default=0.0, ge=0, le=120)

    has_key_pass: bool = True
    kp_length: float = Field(default=10.0, ge=0, le=130)
    kp_angle: float = Field(default=0.5, ge=-3.5, le=3.5)
    kp_start_x: float = Field(default=90.0, ge=0, le=120)
    kp_start_y: float = Field(default=40.0, ge=0, le=80)
    kp_cross: bool = False
    kp_through_ball: bool = False
    kp_cut_back: bool = False
    kp_switch: bool = False
    prev_same_team: bool = True
    prev_type: str = "Pass"
    kp_height: str = "Ground Pass"
    kp_type: str = "None"
    kp_technique: str = "None"

    players: Optional[list[PlayerInput]] = Field(
        default=None, max_length=21,
        description="Freeze frame: jugadores visibles (sin el tirador). Si se omite o está vacío, "
                    "se usa el modelo sin freeze frame.")

    @model_validator(mode="after")
    def _check(self):
        """Rechaza categorías que el modelo no vio al entrenar."""
        for field in CATEGORICAL_FIELDS:
            value = getattr(self, field)
            if value not in OPTIONS[field]:
                raise ValueError(f"{field}='{value}' no es válido; opciones: {OPTIONS[field]}")
        if self.players and sum(p.goalkeeper for p in self.players) > 1:
            raise ValueError("solo puede haber un portero rival en el freeze frame")
        return self


class ShotResult(BaseModel):
    xg: float
    model_used: Literal["full", "simple", "full_sin_freeze_frame", "penalty"]
    model_version: str
    geometry: dict
    freeze_frame: Optional[dict] = None


# ---------------------------------------------------------------------------
# Construcción de features: una fila con el mismo formato que la salida de clean_shots y
# luego src.features.build_features (mismo código que en entrenamiento)
# ---------------------------------------------------------------------------
def _freeze_frame(players):
    if not players:
        return None
    return [{"location": [p.x, p.y], "teammate": p.teammate,
             "position_name": "Goalkeeper" if p.goalkeeper else None} for p in players]


def raw_row(shot: ShotInput) -> dict:
    row = {"x": shot.x, "y": shot.y, "minute": shot.minute,
           "shot_freeze_frame": _freeze_frame(shot.players)}
    for c in BOOL_COLS + ["has_key_pass", "prev_same_team"]:
        row[c] = int(getattr(shot, c))
    for c in CAT_COLS + ["prev_type"]:
        row[c] = getattr(shot, c)
    for c in CONTEXT_NUM:
        if c not in KP_NUM:
            row[c] = getattr(shot, c)
    if shot.secs_since_team_last_shot is None:
        row["secs_since_team_last_shot"] = np.nan   # build_features lo trata como "hace mucho"
    if shot.has_key_pass:
        row.update({c: getattr(shot, c) for c in KP_NUM + KP_CAT})
        row.update({c: int(getattr(shot, c)) for c in KP_BOOL})
    else:
        # Igual que en entrenamiento: sin pase clave, los datos del pase no existen
        row.update({c: np.nan for c in KP_NUM})
        row.update({c: "None" for c in KP_CAT})
        row.update({c: 0 for c in KP_BOOL})
    missing = set(CONTEXT_NUM + CONTEXT_BOOL + CONTEXT_CAT) - set(row)
    assert not missing, f"faltan columnas de contexto: {missing}"
    return row


def build_frame(shot: ShotInput) -> pd.DataFrame:
    df = pd.DataFrame([raw_row(shot)])
    df["shot_freeze_frame"] = df["shot_freeze_frame"].astype(object)
    return build_features(df, verbose=False)[NUM_FEATURES + CAT_FEATURES]


def _native(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    return v.item() if hasattr(v, "item") else v


def predict_xg_value(shot: ShotInput) -> ShotResult:
    if shot.shot_type == "Penalty":
        x, y = PENALTY_SPOT
        return ShotResult(xg=round(PENALTY_XG, 4), model_used="penalty", model_version=MODEL_VERSION,
                          geometry={"x": x, "y": y, "distancia_arco": 12.0, "angulo": 36.8699})
    frame = build_frame(shot)
    if shot.players:
        used, m = "full", model
    elif simple_model is not None:
        used, m = "simple", simple_model
    else:
        used, m = "full_sin_freeze_frame", model
    xg = float(m.predict_proba(frame)[0, 1])
    row = frame.iloc[0]
    return ShotResult(
        xg=round(xg, 4),
        model_used=used,
        model_version=MODEL_VERSION,
        geometry={k: _native(row[k]) for k in ("x", "y", "distancia_arco", "angulo")},
        freeze_frame={k: _native(row[k]) for k in FREEZE_COLS} if shot.players else None,
    )


# Autocomprobación al arrancar: si las features no coinciden con el modelo, falla ahora
_check = [predict_xg_value(ShotInput(x=108, y=40)),
          predict_xg_value(ShotInput(x=108, y=40, players=[PlayerInput(x=118, y=40, goalkeeper=True)]))]
log.info("Autocomprobación OK (xG de prueba = %.4f / %.4f)", _check[0].xg, _check[1].xg)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=ShotResult)
def predict_xg(shot: ShotInput):
    try:
        return predict_xg_value(shot)
    except Exception:
        log.exception("Error al predecir")
        raise HTTPException(status_code=500, detail="Error interno al calcular el xG")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH.name, "simple_model": simple_model is not None,
            "version": MODEL_VERSION}


@app.get("/model-info")
def model_info():
    return {
        "version": MODEL_VERSION,
        "model_file": MODEL_PATH.name,
        "model": METADATA.get("best_model", type(model).__name__),
        "members": getattr(model, "names", [type(model).__name__]),
        "weights": getattr(model, "weights", None),
        "simple_model": METADATA.get("simple_model") if simple_model is not None else None,
        "n_features": len(NUM_FEATURES) + len(CAT_FEATURES),
        "trained_at": METADATA.get("creado"),
        "note": "Con `players` se usa el modelo completo; sin ellos, el modelo sin freeze frame.",
    }


@app.get("/feature-options")
def feature_options():
    """Opciones válidas de los campos categóricos (las categorías vistas en entrenamiento)."""
    return OPTIONS
