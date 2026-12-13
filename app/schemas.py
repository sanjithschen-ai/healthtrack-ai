"""Request and response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictStr

MAX_SYMPTOMS = 50
MAX_NOTE_LENGTH = 200


class PredictRequest(BaseModel):
    """Symptoms entered by the user. Detailed validation happens in the inference module."""

    model_config = ConfigDict(extra="ignore")
    symptoms: list[StrictStr] = Field(default_factory=list, max_length=MAX_SYMPTOMS)


class SaveRequest(PredictRequest):
    """Symptoms to save; the server recomputes the prediction rather than trusting the client."""

    note: StrictStr | None = Field(default=None, max_length=MAX_NOTE_LENGTH)


class ConditionOut(BaseModel):
    condition: str
    confidence: float = Field(description="Calibrated model confidence in percent (0-100)")


class PredictResponse(BaseModel):
    status: str = Field(description="ok | low_confidence | insufficient_information")
    predictions: list[ConditionOut]
    recognised_symptoms: list[str]
    unknown_symptoms: list[str]
    message: str | None = None


class SavedResult(PredictResponse):
    id: int
    created_at: str
    note: str | None = None
    symptoms: list[str]
    model_version: str | None = None


class SymptomOut(BaseModel):
    id: str
    name: str


class ErrorResponse(BaseModel):
    error: str
