"""
Pydantic response schemas for the Diabetes Prediction API.
"""

from pydantic import BaseModel, Field
from datetime import datetime


class PredictionResult(BaseModel):
    """Single prediction result."""

    prediction: int = Field(..., description="0 = No Diabetes, 1 = Diabetes")
    prediction_label: str = Field(..., description="Human-readable label")
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of diabetes (0-1)"
    )
    risk_group: str = Field(..., description="Risk group: Low / Medium / High")
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Risk score based on probability"
    )


class PredictionResponse(BaseModel):
    """Response for single prediction."""

    success: bool = True
    data: PredictionResult


class BatchPredictionResponse(BaseModel):
    """Response for batch prediction."""

    success: bool = True
    predictions: list[PredictionResult]
    total: int = Field(..., description="Total number of predictions")


class FeatureListResponse(BaseModel):
    """Response for feature list endpoint."""

    features: list[str]
    total: int


class HealthResponse(BaseModel):
    """Response for health check."""

    status: str = Field(..., description="Server status")
    model_loaded: bool = Field(..., description="Whether prediction model is loaded")
    cluster_model_loaded: bool = Field(
        ..., description="Whether clustering model is loaded"
    )
    version: str


class ModelInfoResponse(BaseModel):
    """Response for model info."""

    model_type: str = Field(..., description="Type of ML model")
    n_features: int = Field(..., description="Number of input features")
    training_accuracy: float | None = Field(
        None, description="Model accuracy on test set"
    )
    training_f1: float | None = Field(None, description="Model F1 score on test set")
    training_roc_auc: float | None = Field(
        None, description="Model ROC-AUC on test set"
    )
    last_updated: str | None = Field(None, description="Last model update timestamp")


class ReloadResponse(BaseModel):
    """Response for model reload."""

    status: str
    model_type: str
    message: str


class ErrorResponse(BaseModel):
    """Standard error response."""

    success: bool = False
    error: str
    detail: str | None = None
