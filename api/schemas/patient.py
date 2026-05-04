"""
Pydantic schemas for Raw Patient Data from Frontend.
"""

from pydantic import BaseModel, Field


class PatientRawData(BaseModel):
    """Raw patient data submitted from the Frontend."""

    # Demographics
    age: float | None = Field(None, ge=0, le=130, description="Age of the patient")
    bmi: float | None = Field(None, ge=10, le=150, description="Body Mass Index")
    gender: str | None = Field(
        None, description="Gender (M, F, Unknown)"
    )
    ethnicity: str | None = Field(
        None, description="Ethnicity (Caucasian, Asian, Hispanic, Native American, Other/Unknown)"
    )
    
    # Hospital / ICU
    hospital_admit_source: str | None = Field(None, description="Source of hospital admission")
    icu_admit_source: str | None = Field(None, description="Source of ICU admission")
    icu_type: str | None = Field(None, description="Type of ICU")
    icu_stay_type: str | None = Field(None, description="ICU Stay type (transfer, readmit, etc.)")

    # Top Features (from EDA)
    d1_glucose_max: float | None = Field(None, ge=0, description="Day 1 Max Glucose")
    glucose_apache: float | None = Field(None, ge=0, description="Glucose APACHE score")
    h1_glucose_max: float | None = Field(None, ge=0, description="Hour 1 Max Glucose")
    h1_glucose_min: float | None = Field(None, ge=0, description="Hour 1 Min Glucose")
    
    # Vitals & Labs (optional, can be passed dynamically via extra="allow")
    d1_heartrate_max: float | None = Field(None, ge=0, description="Day 1 Max Heart Rate")
    d1_sysbp_max: float | None = Field(None, ge=0, description="Day 1 Max Systolic Blood Pressure")

    model_config = {
        "extra": "allow",  # Allow any other raw features to be sent (e.g., d1_calcium_max)
        "json_schema_extra": {
            "examples": [
                {
                    "age": 55.5,
                    "bmi": 26.1,
                    "gender": "M",
                    "ethnicity": "Asian",
                    "d1_glucose_max": 200.0,
                    "glucose_apache": 190.0,
                    "icu_type": "MICU"
                }
            ]
        }
    }
