"""
Clustering / Risk Group endpoints.
"""

from fastapi import APIRouter, HTTPException

from api.schemas.request import PredictionRequest
from api.schemas.response import ErrorResponse
from api.services.cluster_service import cluster_service
from api.services.model_service import model_service

router = APIRouter(prefix="/api/v1", tags=["Clustering"])


@router.post(
    "/cluster",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Phân nhóm nguy cơ",
    description="Phân loại 1 mẫu vào nhóm nguy cơ Low / Medium / High dựa trên clustering model.",
)
async def predict_cluster(request: PredictionRequest):
    try:
        if cluster_service.is_loaded:
            result = cluster_service.predict_risk_group(request.features)
            return {
                "success": True,
                "data": {
                    "cluster_id": result["cluster_id"],
                    "risk_group": result["risk_group"],
                    "method": "clustering_model",
                },
            }
        else:
            # Fallback: use prediction probability
            if not model_service.is_loaded:
                raise HTTPException(
                    status_code=503,
                    detail="Neither clustering model nor prediction model is loaded.",
                )

            pred_result = model_service.predict(request.features)
            risk_group = cluster_service.predict_risk_group_from_probability(
                pred_result["probability"]
            )

            return {
                "success": True,
                "data": {
                    "risk_group": risk_group,
                    "probability": pred_result["probability"],
                    "method": "probability_fallback",
                    "note": "Clustering model not loaded. Using prediction probability as fallback.",
                },
            }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clustering failed: {e}")
