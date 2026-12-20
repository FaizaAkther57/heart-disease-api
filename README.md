# Heart Disease Prediction API

FastAPI service that serves a Random Forest classifier trained on the
[Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset).
Dockerized and deployable to Render.

**Live URL:** https://heart-disease-api-4zvj.onrender.com (fill in after deploying)

## Project layout

```
app/            FastAPI app (main.py) and Pydantic schemas (schemas.py)
model/          Trained model (heart_model.joblib)
scripts/        train.py - retrains the model from data/heart.csv
data/           heart.csv (training data, not copied into the image)
Dockerfile
docker-compose.yml
requirements.txt
```

## Endpoints

| Method | Path       | Description                                   |
|--------|------------|-----------------------------------------------|
| GET    | `/health`  | Liveness check                                |
| GET    | `/info`    | Model type and feature list                   |
| POST   | `/predict` | Returns `heart_disease` (true/false) + probability |
| GET    | `/docs`    | Swagger UI                                    |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
# {"heart_disease":true,"probability":0.6175}
```

## Run with Docker

```bash
docker-compose build
docker-compose up
# Swagger UI: http://localhost:8000/docs
```

## Run without Docker

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Retrain the model

```bash
python scripts/train.py            # reads data/heart.csv, writes model/heart_model.joblib
```

`requirements.txt` pins `scikit-learn` to the version used for training; if you
retrain with a different version, update the pin so the pickled model loads.

## Deploy on Render

1. Push this repo to GitHub (make sure `model/heart_model.joblib` is committed).
2. On Render: **New > Web Service**, connect the repo.
3. **Language/Environment:** Docker. Leave Root Directory empty (Dockerfile is at the root).
4. Create the service. Render sets `$PORT`, which the Dockerfile's `CMD` honours.
5. Optional: set **Health Check Path** to `/health`.
6. Test: `curl https://<your-service>.onrender.com/health`

Note: the free tier sleeps after inactivity, so the first request can take ~50s.

## Disclaimer

Educational project only; not a medical device.
