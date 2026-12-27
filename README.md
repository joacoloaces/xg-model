# xG model — StatsBomb Open Data

Modelo de expected goals entrenado con tiros de todas las competiciones abiertas de StatsBomb
(hombres y mujeres, sin juveniles ni penales), con un simulador web (React + FastAPI).

## Resultados

<!-- RESULTADOS -->

## Estructura

```
main.py                     orquestador: download -> features -> train -> evaluate -> robustness (extra: loco)
config.yaml                 competiciones, split, modelos, Optuna, bootstrap, rutas
src/data_loader.py          descarga paralela con caché por partido + contexto previo al tiro
src/preprocessing.py        limpieza, booleanos, target, filtros (tandas de penales, penales)
src/features.py             geometría, interacciones, freeze frame, derivadas; conjuntos full/simple
src/split.py                split por partido (group), temporal o por competición
src/models.py               preprocesado por tipo de modelo, restricciones monótonas, espacios de Optuna
src/train.py                Optuna + StratifiedGroupKFold, OOF, stacking, modelo sin freeze frame
src/ensemble.py             StackingEnsemble (regresión logística sobre logits OOF)
src/evaluate.py             métricas en test, bootstrap por partido vs StatsBomb, género, calibración
src/robustness.py           reentrena el mejor modelo con split temporal y por competición
src/loco.py                 leave-one-competition-out
scripts/export_api_assets.py copia el modelo a models/ y regenera api/feature_options.json
api/server.py               API de inferencia
frontend/                   simulador (React/Vite)
tests/                      pytest (features, modelos, contexto, API)
```

## Uso

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python main.py
```

Prueba rápida:

```
python main.py --competitions "FIFA World Cup" --max-matches 40 --n-trials 3
```

Reentrenar sin volver a descargar ni recalcular features:

```
python main.py --steps train evaluate robustness
```

Otros: `--split temporal|competition`, `--cv-group competition`, `--no-monotone`, `--steps loco`.

Los datos pueden vivir fuera del proyecto (p. ej. fuera de OneDrive, que sincroniza cientos de
parquets): `set XG_DATA_ROOT=D:\xg_data` y `raw/`, `interim/`, `processed/` se leen de ahí.

## Metodología

- **Features** (`src/features.py`): geometría (distancia, ángulo, zonas), interacciones, freeze frame
  (rivales en el cono y en un cono ampliado, fracción de portería visible, posición del portero,
  presión), contexto previo (marcador, pase clave, posesión) y derivadas (desvío del portero
  relativo a la distancia, velocidad de la posesión, cabezazo tras centro / pase alto).
- **Modelos**: regresión logística, XGBoost, LightGBM y CatBoost (categóricas nativas). XGBoost y
  LightGBM llevan restricciones monótonas (`MONOTONE` en `src/features.py`): con todo lo demás
  fijo, más distancia nunca sube el xG y más ángulo o portería libre nunca lo baja.
- **Búsqueda de hiperparámetros**: Optuna (TPE) sobre el log loss de una `StratifiedGroupKFold` por
  partido, con poda de trials que van peor que la mediana.
- **Stacking**: regresión logística sobre los logits OOF de los cuatro modelos. Se mide con su
  propio OOF y es una única decisión, en lugar de probar todas las combinaciones.
- **Modelo sin freeze frame**: mismo procedimiento sin las features de posiciones. Lo usa el
  simulador cuando no se colocan jugadores.
- **Evaluación**: test por partido (20 %), y además split temporal (desde 2021) y por competición
  (torneos de selecciones). La diferencia de log loss frente a StatsBomb lleva un IC 95 % por
  bootstrap de partidos, y se desglosa por género.

## Salidas (`outputs/`)

- `models/`: `{logreg,xgboost,lightgbm,catboost,stacking}.joblib`, `best_model.joblib`,
  `simple_model.joblib`, `metadata.json` (features, versiones de librerías y métricas).
- `reports/`: `cv_leaderboard.csv`, `optuna_<modelo>.csv`, `test_metrics.csv` (con IC frente a
  StatsBomb), `test_por_genero.csv`, `test_por_competicion.csv`, `robustez.csv`,
  `feature_importance.csv`, `calibracion.png`, `scatter_best_vs_sb.png`,
  `loco_por_competicion.csv` (con `--steps loco`).

## Usar el modelo

```python
import joblib
from src.features import CAT_FEATURES, NUM_FEATURES, build_features

model = joblib.load("outputs/models/best_model.joblib")
xg = model.predict_proba(build_features(df)[NUM_FEATURES + CAT_FEATURES])[:, 1]
```

## Simulador xG

```
python scripts/export_api_assets.py         # copia el modelo entrenado a models/
uvicorn api.server:app --reload             # http://localhost:8000  (docs en /docs)
cd frontend ; npm install ; npm run dev     # http://localhost:5173
```

En Windows, `.\iniciar_backend.ps1` crea el `.venv`, instala `requirements-api.txt` y levanta la API.

En el campo se puede tirar y también colocar y arrastrar al portero, los defensores y los
compañeros. Con jugadores colocados, la API calcula el freeze frame con el mismo código que el
entrenamiento y usa el modelo completo. Sin jugadores, usa el modelo sin freeze frame.

Los penales no entran en el entrenamiento (son un tiro fijo desde 12 yardas, sin defensores). Con
`shot_type: "Penalty"` la API devuelve su tasa de conversión histórica: 76,3 % en 1117 penales sin
tandas. `scripts/export_api_assets.py` la recalcula y la guarda en `models/metadata.json`.

`POST /predict` admite `players: [{"x", "y", "teammate", "goalkeeper"}]`. La respuesta indica
`model_used` (`full` / `simple`) y las features del freeze frame calculadas.

Despliegue: ver [DEPLOY.md](DEPLOY.md).

## Tests

```
pytest
```

En Windows, `pytest.ini` usa `--capture=sys`, porque con la captura por descriptor CatBoost se
bloquea al predecir.

Datos: [StatsBomb Open Data](https://github.com/statsbomb/open-data). Si publicas resultados
basados en ellos, cita a StatsBomb como fuente.
