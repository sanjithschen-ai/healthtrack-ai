"""FastAPI application: wires the model, storage, routes, static pages and
error handling together.

Run (from the project root):
    python -m app
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import STATIC_DIR, Settings, get_settings
from app.routes import router
from app.schemas import MAX_SYMPTOMS
from app.storage import ResultStore
from ml.src.inference import (
    EMPTY_INPUT_MESSAGE,
    InvalidInputError,
    PredictionError,
    SymptomPredictor,
)

logger = logging.getLogger("healthtrack.app")

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; style-src 'self'; script-src 'self'; "
                               "img-src 'self' data:; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _validation_message(exc: RequestValidationError) -> str:
    """Turn schema errors into short, user-facing messages."""
    for err in exc.errors():
        location, kind = err.get("loc", ()), err.get("type", "")
        if "symptoms" in location:
            if kind == "too_long":
                return f"Please enter no more than {MAX_SYMPTOMS} symptoms"
            if kind in {"missing", "list_type"} and err.get("input") in (None, "", []):
                return EMPTY_INPUT_MESSAGE
            return "Symptoms must be a list of text"
        if "note" in location:
            return "The note must be text of at most 200 characters"
    return "Invalid request"


def _load_predictor(settings: Settings) -> tuple[SymptomPredictor | None, str | None]:
    """Load the model; on failure the app still starts and reports the problem."""
    try:
        predictor = SymptomPredictor.load(settings.artifacts_dir)
        metadata = json.loads(
            (settings.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
        return predictor, metadata.get("created_at_utc")
    except Exception:  # missing or corrupt artifacts must not crash the server
        logger.exception("Model could not be loaded from %s", settings.artifacts_dir)
        return None, None


def create_app(settings: Settings | None = None,
               predictor: SymptomPredictor | None = None,
               load_model: bool = True) -> FastAPI:
    """Application factory. Tests inject their own settings and predictor."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            app.state.predictor, app.state.model_version = predictor, None
        elif load_model:
            app.state.predictor, app.state.model_version = _load_predictor(settings)
        else:
            app.state.predictor, app.state.model_version = None, None
        app.state.store = ResultStore(settings.db_path)
        yield

    app = FastAPI(title="HealthTrack AI", version="1.0.0", lifespan=lifespan,
                  description="Educational symptom checker. Not a diagnostic tool.")
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/saved", include_in_schema=False)
    def saved_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "saved.html")

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(InvalidInputError)
    async def invalid_input(_: Request, exc: InvalidInputError) -> JSONResponse:
        return _error(400, str(exc))

    @app.exception_handler(PredictionError)
    async def prediction_failed(_: Request, exc: PredictionError) -> JSONResponse:
        return _error(503, str(exc))

    @app.exception_handler(RequestValidationError)
    async def validation_failed(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(400, _validation_message(exc))

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return _error(500, "Something went wrong. Please try again.")

    return app
