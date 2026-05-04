"""
Preprocessing service for transforming raw patient data to the required 154-feature format.
This acts as a "dummy" or "temporary" pipeline until the true Scaler/Imputer is provided.
"""

import logging
import joblib
import pandas as pd
from api.schemas.patient import PatientRawData
from api.core.config import MODEL_DIR

logger = logging.getLogger(__name__)


class PreprocessingService:
    def __init__(self):
        self.pipeline_path = MODEL_DIR / "preprocessing_pipeline.joblib"
        self.pipeline = None
        self._load_pipeline()
        
    def _load_pipeline(self):
        try:
            if self.pipeline_path.exists():
                self.pipeline = joblib.load(self.pipeline_path)
                logger.info(f"Preprocessing pipeline loaded from {self.pipeline_path}")
            else:
                logger.error(f"Preprocessing pipeline not found at {self.pipeline_path}")
        except Exception as e:
            logger.error(f"Failed to load preprocessing pipeline: {e}")

    def transform(self, raw_data: PatientRawData) -> list[float]:
        """
        Transforms raw patient data into a 154-element float list using the loaded sklearn pipeline.
        """
        if not self.pipeline:
            raise RuntimeError("Preprocessing pipeline is not loaded. Please run create_pipeline.py")
            
        # Convert Pydantic model to dictionary
        data_dict = raw_data.model_dump()
        
        # Ensure all required columns are present
        if hasattr(self.pipeline, "feature_names_in_"):
            for col in self.pipeline.feature_names_in_:
                if col not in data_dict:
                    data_dict[col] = None
        
        # Create a DataFrame with 1 row
        df = pd.DataFrame([data_dict])
        
        # Transform using the pipeline
        features_array = self.pipeline.transform(df)
        
        # Return as a flat list of floats
        return features_array[0].tolist()

    def transform_batch(self, batch_data: list[PatientRawData]) -> list[list[float]]:
        if not self.pipeline:
            raise RuntimeError("Preprocessing pipeline is not loaded. Please run create_pipeline.py")
            
        # Convert all to dicts
        data_dicts = [data.model_dump() for data in batch_data]
        
        # Ensure all required columns are present
        if hasattr(self.pipeline, "feature_names_in_"):
            for d in data_dicts:
                for col in self.pipeline.feature_names_in_:
                    if col not in d:
                        d[col] = None
                        
        # Create DataFrame
        df = pd.DataFrame(data_dicts)
        
        # Transform all at once
        features_array = self.pipeline.transform(df)
        
        return features_array.tolist()


# Singleton instance
preprocessing_service = PreprocessingService()
