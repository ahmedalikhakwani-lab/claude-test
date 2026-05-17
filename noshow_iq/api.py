"""FastAPI app exposing the NoShowIQ prediction service."""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from noshow_iq import __version__
from noshow_iq.db import Database
from noshow_iq.model import DEFAULT_MODEL_PATH, NoShowModel
from noshow_iq.preprocess import synthetic_dataset, transform_record
from noshow_iq.schemas import AppointmentIn, HealthOut, PredictionOut

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load_or_train_model() -> NoShowModel:
    """Load the persisted model. If missing, train one on synthetic data
    so the API still boots in fresh environments (CI, first deploy)."""
    path = Path(DEFAULT_MODEL_PATH)
    if path.exists():
        return NoShowModel.load(path)
    model = NoShowModel()
    model.train(synthetic_dataset(n=4000))
    model.save(path)
    return model


def create_app(database: Database | None = None,
               model: NoShowModel | None = None) -> FastAPI:
    app = FastAPI(
        title="NoShowIQ",
        version=__version__,
        description="Predict patient appointment no-shows.",
    )

    app.state.db = database or Database()
    app.state.model = model or _load_or_train_model()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>NoShowIQ</h1><p>UI not bundled.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthOut)
    def health() -> HealthOut:
        return HealthOut(
            status="ok",
            model_loaded=app.state.model.pipeline is not None,
            version=__version__,
        )

    @app.post("/predict", response_model=PredictionOut)
    def predict(payload: AppointmentIn, request: Request) -> PredictionOut:
        raw = payload.model_dump(mode="json")
        try:
            features_df = transform_record(raw)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        result = app.state.model.predict(features_df)
        now = _utcnow()
        doc: Dict[str, Any] = {
            "timestamp": now,
            "raw_input": raw,
            "features": features_df.iloc[0].to_dict(),
            "risk_level": result["risk_level"],
            "probability": result["probability"],
            "recommendation": result["recommendation"],
        }
        try:
            app.state.db.log_prediction(doc)
        except Exception as exc:  # noqa: BLE001
            # We never want a Mongo outage to break the prediction response.
            request.app.logger = getattr(request.app, "logger", None)
            print(f"[warn] failed to log prediction to mongo: {exc}")

        return PredictionOut(
            risk_level=result["risk_level"],
            probability=result["probability"],
            recommendation=result["recommendation"],
            timestamp=now,
        )

    @app.get("/history")
    def history() -> JSONResponse:
        items: List[Dict[str, Any]] = app.state.db.recent_predictions(limit=20)
        # datetime → ISO string for JSON serialisation
        for item in items:
            ts = item.get("timestamp")
            if isinstance(ts, datetime):
                item["timestamp"] = ts.isoformat()
        return JSONResponse(items)

    @app.get("/stats")
    def stats() -> JSONResponse:
        return JSONResponse(app.state.db.stats())

    return app


app = create_app()


def cli_serve() -> None:  # console_scripts entry point
    parser = argparse.ArgumentParser(description="Run the NoShowIQ API")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()
    import uvicorn
    uvicorn.run("noshow_iq.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    cli_serve()
