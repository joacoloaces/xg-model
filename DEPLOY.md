# Llevar el xG Simulator a producción

Arquitectura: **frontend estático** (React/Vite) + **API en un contenedor** (FastAPI + modelo `.joblib`).
El modelo pesa ~2 MB y predice en milisegundos con CPU: no hace falta GPU ni nada especial.

## 0. Qué se despliega

| Archivo | Para qué |
|---|---|
| `api/server.py` | Backend FastAPI |
| `api/feature_options.json` | Categorías vistas en entrenamiento (las valida la API) |
| `models/xg_model.joblib` | Modelo completo (con freeze frame): copia de `outputs/models/best_model.joblib` |
| `models/xg_model_simple.joblib` | Modelo sin freeze frame (peticiones sin `players`) |
| `models/metadata.json` | Versión, fecha, features, versiones de librerías y métricas |
| `scripts/export_api_assets.py` | Genera los tres archivos de `models/` y `feature_options.json` tras reentrenar |
| `tests/` | Tests de features, modelos, contexto y API (`pytest`) |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-api.txt` | Contenedor del backend |
| `.github/workflows/ci.yml` | Tests + build + arranque del contenedor en cada push |

## 1. Exportar el modelo y versionarlo

```powershell
python main.py                                   # entrena, evalúa y comprueba robustez
python scripts/export_api_assets.py --version 2.0.0
git add models api/feature_options.json ; git commit -m "Modelo 2.0.0"
```

`models/` **debe ir en el repositorio** (unos MB). `.gitignore` ignora `outputs/` y `data/`, pero no `models/`.

## 2. Probar en local

Con Docker (recomendado, es lo mismo que correrá en producción):

```powershell
docker compose up --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"x\":108,\"y\":40}"
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"x\":108,\"y\":40,\"players\":[{\"x\":118,\"y\":40,\"goalkeeper\":true}]}"
```

Frontend contra ese backend: `cd frontend ; npm install ; npm run dev` (en desarrollo usa `http://localhost:8000`).

> El contenedor usa **Python 3.12** con las mismas versiones fijadas que `requirements.txt` (la CI comprueba que
> coinciden). El `.joblib` solo es fiable con las versiones de scikit-learn / xgboost / lightgbm / catboost con que se guardó;
> `models/metadata.json` registra cuáles fueron.

## 3. Desplegar el backend

Cualquier plataforma que ejecute un `Dockerfile` sirve (Render, Railway, Fly.io, Google Cloud Run, Azure Container Apps…). Los pasos exactos cambian en cada una, pero siempre son los mismos:

1. Conecta el repositorio y elige **Dockerfile** como método de build.
2. Variables de entorno:
   - `MODEL_VERSION` (opcional): por defecto se usa la de `models/metadata.json`
   - `CORS_ORIGINS` = la URL **exacta** de tu frontend (p. ej. `https://xg.tudominio.com`), sin barra final
   - `DISABLE_DOCS` = `1` (opcional: oculta `/docs`)
3. Health check en la ruta `/health`.
4. Región en la UE (latencia desde España).
5. Anota la URL pública del backend (p. ej. `https://xg-api.tudominio.com`).

## 4. Desplegar el frontend

En Vercel, Netlify o Cloudflare Pages:

- Directorio raíz: `frontend` · comando: `npm run build` · salida: `dist`
- Variable de entorno de build: `VITE_API_URL` = URL pública del backend (paso 3.5)

Luego vuelve al backend y pon en `CORS_ORIGINS` la URL final del frontend (si es otra distinta de la que pusiste).

## 5. Prueba tras el despliegue

```powershell
curl https://TU-BACKEND/health
curl -X POST https://TU-BACKEND/predict -H "Content-Type: application/json" -d "{\"x\":108,\"y\":40}"
```

Debe devolver `{"xg": ..., "model_used": "simple", ...}` (con `players`, `"model_used": "full"`). Abre el frontend, pulsa en el campo y comprueba que el indicador de API pasa a **Online**. Si el navegador muestra un error de CORS, `CORS_ORIGINS` no coincide con la URL del frontend.

## 6. Antes de abrirlo al público

- **Atribución a StatsBomb**: sus datos abiertos exigen citar a StatsBomb como fuente y mostrar su logo cuando publicas resultados o aplicaciones basados en ellos. Añade un pie de página con ambos. Lee también su acuerdo de uso (`LICENSE.pdf` del repositorio `statsbomb/open-data`): una documentación de terceros lo describe como de uso no comercial, así que confirma que tu caso lo permite.
- **Aviso en la interfaz**: es un *simulador*. Sin jugadores colocados el xG es el medio para esa situación (modelo sin freeze frame); con jugadores, depende de dónde se coloquen. El contexto (pase clave, posesión…) se toma de los controles.
- **Límite de peticiones**: ponlo en la plataforma o delante con Cloudflare. La API no lo implementa.
- **HTTPS** en ambos dominios (las plataformas lo dan por defecto).

## 7. Mantenimiento

- **Cambiar de modelo**: `python main.py` → revisa `outputs/reports/test_metrics.csv` y `robustez.csv` → `python scripts/export_api_assets.py --version X.Y.Z` → commit y push. La CI arranca el contenedor con el modelo nuevo antes de desplegar.
- **Actualizar librerías**: cambia las versiones en `requirements.txt` **y** `requirements-api.txt` a la vez (la CI falla si difieren), reentrena y exporta.
- **Volver atrás**: redespliega el commit anterior (las plataformas lo hacen con un clic).
- **Vigilancia**: revisa los logs (la API registra los errores con traza y no los muestra al usuario). Si añades registro de predicciones, compara cada cierto tiempo el xG medio con los goles reales.
