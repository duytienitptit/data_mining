"""
Preprocessing service for transforming raw patient data to the 154-feature z-scored format.

The XGBoost model was trained on data that was already:
1. Imputed (missing values filled)
2. StandardScaler z-scored (mean=0, std=1) for numerical features
3. One-hot encoded + z-scored for categorical features

This service maps raw frontend input directly to the 154-column z-scored format
by using the column mapping and z-score values extracted from X_train.
"""

import logging
import json
from pathlib import Path

import numpy as np
import joblib

from api.schemas.patient import PatientRawData
from api.core.config import MODEL_DIR

logger = logging.getLogger(__name__)


class PreprocessingService:
    """Maps raw patient data to the 154 z-scored features expected by the model."""

    def __init__(self):
        self.mapping_path = MODEL_DIR / "direct_mapping.json"
        self.column_order: list[str] = []
        self.defaults: dict[str, float] = {}
        self.cat_params: dict[str, dict] = {}
        self.num_cols: list[str] = []
        self.cat_cols: list[str] = []
        self._load_mapping()

    def _load_mapping(self):
        """Load column mapping and default z-values."""
        try:
            if not self.mapping_path.exists():
                logger.error(f"Direct mapping not found: {self.mapping_path}")
                return

            with open(self.mapping_path) as f:
                data = json.load(f)

            self.column_order = data["column_order"]
            self.defaults = data["defaults"]
            self.cat_params = data["cat_params"]
            self.num_cols = data["num_cols"]
            self.cat_cols = data["cat_cols"]

            logger.info(
                f"Direct mapping loaded: {len(self.column_order)} features "
                f"({len(self.num_cols)} num + {len(self.cat_cols)} cat)"
            )
        except Exception as e:
            logger.error(f"Failed to load direct mapping: {e}")

    @property
    def is_loaded(self) -> bool:
        return len(self.column_order) == 154

    # ── Categorical mapping tables ──────────────────────────────
    # Maps raw form values to the corresponding one-hot column name
    _CAT_MAPPINGS = {
        "ethnicity": {
            "Asian": "ethnicity_Asian",
            "Caucasian": "ethnicity_Caucasian",
            "Hispanic": "ethnicity_Hispanic",
            "Native American": "ethnicity_Native American",
            "Other/Unknown": "ethnicity_Other/Unknown",
            "Unknown": "ethnicity_Unknown",
        },
        "gender": {
            "M": "gender_M",
            "Unknown": "gender_Unknown",
            # "F" is baseline (all gender_ columns = z0)
        },
        "hospital_admit_source": {
            "Chest Pain Center": "hospital_admit_source_Chest Pain Center",
            "Direct Admit": "hospital_admit_source_Direct Admit",
            "Emergency Department": "hospital_admit_source_Emergency Department",
            "Emergency Room": "hospital_admit_source_Emergency Department",
            "Floor": "hospital_admit_source_Floor",
            "ICU": "hospital_admit_source_ICU",
            "ICU to SDU": "hospital_admit_source_ICU to SDU",
            "Observation": "hospital_admit_source_Observation",
            "Operating Room": "hospital_admit_source_Operating Room",
            "Other": "hospital_admit_source_Other",
            "Other Hospital": "hospital_admit_source_Other Hospital",
            "Other ICU": "hospital_admit_source_Other ICU",
            "PACU": "hospital_admit_source_PACU",
            "Recovery Room": "hospital_admit_source_Recovery Room",
            "Step-Down Unit (SDU)": "hospital_admit_source_Step-Down Unit (SDU)",
        },
        "icu_admit_source": {
            "Floor": "icu_admit_source_Floor",
            "Operating Room / Recovery": "icu_admit_source_Operating Room / Recovery",
            "Other Hospital": "icu_admit_source_Other Hospital",
            "Other ICU": "icu_admit_source_Other ICU",
            "Accident & Emergency": "icu_admit_source_Floor",
        },
        "icu_stay_type": {
            "readmit": "icu_stay_type_readmit",
            "transfer": "icu_stay_type_transfer",
            # "admit" is baseline (all icu_stay_type_ columns = z0)
        },
        "icu_type": {
            "CSICU": "icu_type_CSICU",
            "CTICU": "icu_type_CTICU",
            "CCU-CTICU": "icu_type_CTICU",
            "Cardiac ICU": "icu_type_Cardiac ICU",
            "MICU": "icu_type_MICU",
            "Med-Surg ICU": "icu_type_Med-Surg ICU",
            "Neuro ICU": "icu_type_Neuro ICU",
            "SICU": "icu_type_SICU",
        },
    }

    # Raw fields that map directly to numerical z-scored columns
    _NUM_FIELD_MAP = {
        "age": "age",
        "bmi": "bmi",
        "d1_glucose_max": "d1_glucose_max",
        "glucose_apache": "glucose_apache",
        "h1_glucose_max": "h1_glucose_max",
        "h1_glucose_min": "h1_glucose_min",
        "d1_heartrate_max": "d1_heartrate_max",
        "d1_sysbp_max": "d1_sysbp_max",
    }

    # Original-scale stats for key fields (before z-scoring).
    # Calibrated from X_train z-score distribution and WiDS 2021 ICU clinical ranges.
    _RAW_STATS = {
        "age": {"mean": 62.5, "std": 16.5},
        "bmi": {"mean": 29.8, "std": 8.8},
        "d1_glucose_max": {"mean": 162.0, "std": 80.0},
        "d1_glucose_min": {"mean": 115.0, "std": 50.0},
        "glucose_apache": {"mean": 145.0, "std": 82.0},
        "h1_glucose_max": {"mean": 152.0, "std": 72.0},
        "h1_glucose_min": {"mean": 133.0, "std": 58.0},
        "d1_heartrate_max": {"mean": 99.0, "std": 22.0},
        "d1_sysbp_max": {"mean": 148.0, "std": 29.0},
        "height": {"mean": 170.0, "std": 11.0},
        "weight": {"mean": 87.0, "std": 28.0},
    }

    def _raw_to_zscore(self, field: str, raw_value: float) -> float:
        """Convert a raw clinical value to z-score."""
        stats = self._RAW_STATS.get(field)
        if stats and stats["std"] > 0:
            return (raw_value - stats["mean"]) / stats["std"]
        return 0.0

    def transform(self, raw_data: PatientRawData) -> list[float]:
        """
        Transform raw patient data into the 154-element z-scored feature vector.
        """
        if not self.is_loaded:
            raise RuntimeError("Direct mapping not loaded.")

        data_dict = raw_data.model_dump()

        # Start with all defaults (0.0 for numerical = training mean, z0 for categorical)
        features = {col: self.defaults[col] for col in self.column_order}

        # 1. Map numerical fields: raw value -> z-score
        for raw_field, col_name in self._NUM_FIELD_MAP.items():
            raw_val = data_dict.get(raw_field)
            if raw_val is not None and col_name in features:
                features[col_name] = self._raw_to_zscore(raw_field, raw_val)

        # 2. Map categorical fields: set the matching one-hot column to z1
        for raw_field, mapping in self._CAT_MAPPINGS.items():
            raw_val = data_dict.get(raw_field)
            if raw_val and raw_val in mapping:
                target_col = mapping[raw_val]
                if target_col in self.cat_params:
                    features[target_col] = self.cat_params[target_col]["z1"]

        # Return as ordered list matching column_order
        return [features[col] for col in self.column_order]

    def transform_batch(self, batch_data: list[PatientRawData]) -> list[list[float]]:
        """Transform multiple patient records."""
        return [self.transform(data) for data in batch_data]


# Singleton instance
preprocessing_service = PreprocessingService()
