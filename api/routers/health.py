"""
Health check and model management endpoints.
"""

from fastapi import APIRouter, HTTPException

from api.core.config import API_VERSION
from api.schemas.response import (
    HealthResponse,
    ModelInfoResponse,
    ReloadResponse,
    ErrorResponse,
)
from api.services.model_service import model_service
from api.services.cluster_service import cluster_service

router = APIRouter(prefix="/api/v1", tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Kiểm tra trạng thái server và models.",
)
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=model_service.is_loaded,
        cluster_model_loaded=cluster_service.is_loaded,
        version=API_VERSION,
    )


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Thông tin model",
    description="Trả về metadata của model đang được sử dụng.",
)
async def get_model_info():
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )
    return ModelInfoResponse(**model_service.get_info())


@router.post(
    "/model/reload",
    response_model=ReloadResponse,
    summary="Hot-reload model",
    description="Reload model từ file .joblib. Dùng khi Kiên/Tú cập nhật model mới.",
)
async def reload_models():
    pred_success = model_service.reload()
    cluster_success = cluster_service.reload()

    messages = []
    if pred_success:
        messages.append("Prediction model reloaded")
    else:
        messages.append("Prediction model reload failed (file may not exist)")

    if cluster_success:
        messages.append("Clustering model reloaded")
    else:
        messages.append("Clustering model reload failed (file may not exist)")

    return ReloadResponse(
        status="reloaded" if pred_success else "partial",
        model_type=model_service.model_type if pred_success else "N/A",
        message=". ".join(messages),
    )
