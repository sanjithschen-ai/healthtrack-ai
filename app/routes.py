"""HTTP routes: thin layer that validates requests and delegates to the
inference module and the result store."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.schemas import (
    ErrorResponse,
    PredictRequest,
    PredictResponse,
    SavedResult,
    SaveRequest,
    SymptomOut,
)
from app.storage import ResultStore
from ml.src.inference import PredictionError, SymptomPredictor

router = APIRouter(prefix="/api")
ERRORS = {400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


def get_predictor(request: Request) -> SymptomPredictor:
    """The loaded model; if loading failed at startup, predictions are unavailable."""
    predictor = request.app.state.predictor
    if predictor is None:
        raise PredictionError()
    return predictor


def get_store(request: Request) -> ResultStore:
    return request.app.state.store


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    return {"status": "ok", "model_loaded": request.app.state.predictor is not None}


@router.get("/symptoms", response_model=list[SymptomOut], responses=ERRORS)
def list_symptoms(request: Request) -> list[dict[str, str]]:
    """Symptoms the model recognises, for the input form."""
    return get_predictor(request).available_symptoms()


@router.post("/predict", response_model=PredictResponse, responses=ERRORS)
def predict(body: PredictRequest, request: Request) -> dict[str, object]:
    """Top three suggested conditions for the given symptoms."""
    return get_predictor(request).predict(body.symptoms).to_dict()


@router.post("/results", response_model=SavedResult, status_code=status.HTTP_201_CREATED,
             responses=ERRORS)
def save_result(body: SaveRequest, request: Request) -> dict[str, object]:
    """Save a result. The prediction is recomputed on the server, so saved
    results always come from the model and cannot be altered by the client."""
    result = get_predictor(request).predict(body.symptoms).to_dict()
    note = body.note.strip() if body.note and body.note.strip() else None
    return get_store(request).save(body.symptoms, result, note, request.app.state.model_version)


@router.get("/results", response_model=list[SavedResult])
def list_results(request: Request) -> list[dict[str, object]]:
    return get_store(request).list()


@router.get("/results/{result_id}", response_model=SavedResult,
            responses={404: {"model": ErrorResponse}})
def get_result(result_id: int, request: Request) -> dict[str, object]:
    item = get_store(request).get(result_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Saved result not found")
    return item


@router.delete("/results/{result_id}", status_code=status.HTTP_204_NO_CONTENT,
               responses={404: {"model": ErrorResponse}})
def delete_result(result_id: int, request: Request) -> Response:
    if not get_store(request).delete(result_id):
        raise HTTPException(status_code=404, detail="Saved result not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)

