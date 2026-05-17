# NoShowIQ

Predict patient appointment no-shows for a Brazilian-clinic dataset. Built as
the MLOps midterm project (Riphah, Spring 2026).

> **Live URL:** _TBD — will appear here after Hugging Face Spaces deploy._

![CI](https://github.com/USERNAME/noshow-iq/actions/workflows/ci-cd.yml/badge.svg)

## What it does

A clinic POSTs one appointment record. The service returns:

```json
{
  "risk_level": "HIGH",
  "probability": 0.71,
  "recommendation": "Call the patient to confirm and prepare a same-day waitlist replacement.",
  "timestamp": "2026-05-17T09:00:00Z"
}
```

Every prediction is persisted to MongoDB so the `/history` and `/stats`
endpoints can serve recent activity and aggregate metrics.

## Endpoints

| Method | Path        | Description                                    |
|--------|-------------|------------------------------------------------|
| GET    | `/`         | Simple browser UI                              |
| GET    | `/health`   | Liveness probe                                 |
| POST   | `/predict`  | Predict one appointment                        |
| GET    | `/history`  | Last 20 predictions from MongoDB               |
| GET    | `/stats`    | Aggregate stats (Mongo aggregation pipeline)   |
| GET    | `/docs`     | OpenAPI / Swagger UI (FastAPI built-in)        |

## Local quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then edit MONGO_URI if you have one

# Train a model (uses Kaggle CSV if present, otherwise synthetic data)
python -m noshow_iq.model --csv data/KaggleV2-May-2016.csv

# Run the API + UI
python -m noshow_iq.api
# open http://localhost:7860
```

`MONGO_URI` is read from the environment. With no URI set, the app falls back
to an in-memory `mongomock` instance — handy for local dev and tests.

## Tests

```bash
pytest -v
```

## Project layout

```
noshow_iq/        Installable package
  preprocess.py   Clean dataset + engineer features (days_in_advance, age_group, ...)
  model.py        train / predict / evaluate / save / load
  db.py           MongoDB layer + aggregation pipeline for /stats
  api.py          FastAPI app + simple UI
  schemas.py      Pydantic request/response models
static/           HTML + CSS + JS for the UI
tests/            pytest suite (preprocess, model, api)
```

## Imbalance handling

Roughly 80% of patients show up. We use
`LogisticRegression(class_weight="balanced")` so the model is penalised more
for missing a no-show than a show-up. Evaluation reports precision, recall,
and F1 for **both** classes — accuracy alone is misleading here.

## License

MIT — see [LICENSE](LICENSE).
