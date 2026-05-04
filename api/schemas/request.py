"""
Pydantic request schemas for the Diabetes Prediction API.
"""

from pydantic import BaseModel, Field
from api.schemas.patient import PatientRawData


class PredictionRequest(BaseModel):
    """Request body for single prediction."""

    patient_data: PatientRawData = Field(
        ...,
        description="Raw patient data containing vitals, demographics, and labs."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "patient_data": {
                        "age": 60,
                        "bmi": 28.5,
                        "gender": "M",
                        "d1_glucose_max": 210.0,
                        "glucose_apache": 195.0
                    }
                }
            ]
        }
    }


class BatchPredictionRequest(BaseModel):
    """Request body for batch prediction."""

    samples: list[PatientRawData] = Field(
        ...,
        description="List of raw patient data to predict",
        min_length=1,
        max_length=1000,
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "samples": [
                        {
                            "age": 60,
                            "bmi": 28.5,
                            "gender": "M",
                            "d1_glucose_max": 210.0,
                            "glucose_apache": 195.0
                        },
                        {
                            "age": 45,
                            "bmi": 22.1,
                            "gender": "F",
                            "d1_glucose_max": 110.0,
                            "glucose_apache": 105.0
                        }
                    ]
                }
            ]
        }
    }
