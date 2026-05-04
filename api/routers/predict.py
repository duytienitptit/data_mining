"""
Prediction endpoints.
"""

from fastapi import APIRouter, HTTPException

from api.schemas.request import PredictionRequest, BatchPredictionRequest
from api.schemas.response import (
    PredictionResponse,
    PredictionResult,
    BatchPredictionResponse,
    FeatureListResponse,
    ErrorResponse,
)
from api.services.model_service import model_service
from api.services.cluster_service import cluster_service
from api.services.preprocessing_service import preprocessing_service
from api.utils.feature_names import FEATURE_NAMES

router = APIRouter(prefix="/api/v1", tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Dự đoán nguy cơ tiểu đường (1 mẫu)",
    description="Nhận Raw Patient Data, tự động tiền xử lý (Impute, Scale, Encoding) và trả về kết quả dự đoán.",
)
async def predict_single(request: PredictionRequest):
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded. Please load a model first.",
        )

    try:
        # Preprocess raw data
        features = preprocessing_service.transform(request.patient_data)

        # Get prediction
        result = model_service.predict(features)

        # Get risk group
        risk_group = cluster_service.get_risk_group(features, result["probability"])

        return PredictionResponse(
            data=PredictionResult(
                prediction=result["prediction"],
                prediction_label=result["prediction_label"],
                probability=result["probability"],
                risk_group=risk_group,
                risk_score=result["probability"],
            )
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Dự đoán hàng loạt",
    description="Nhận danh sách Raw Patient Data, trả về danh sách kết quả dự đoán.",
)
async def predict_batch(request: BatchPredictionRequest):
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    try:
        # Preprocess batch
        samples_features = preprocessing_service.transform_batch(request.samples)
        
        # Predict
        results = model_service.predict_batch(samples_features)

        predictions = []
        for i, result in enumerate(results):
            risk_group = cluster_service.get_risk_group(samples_features[i], result["probability"])

            predictions.append(
                PredictionResult(
                    prediction=result["prediction"],
                    prediction_label=result["prediction_label"],
                    probability=result["probability"],
                    risk_group=risk_group,
                    risk_score=result["probability"],
                )
            )

        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")


@router.get(
    "/features",
    response_model=FeatureListResponse,
    summary="Lấy danh sách feature names",
    description="Trả về danh sách 154 feature names theo đúng thứ tự mà API yêu cầu.",
)
async def get_features():
    return FeatureListResponse(
        features=FEATURE_NAMES,
        total=len(FEATURE_NAMES),
    )
