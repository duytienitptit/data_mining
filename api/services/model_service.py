"""
Model service for loading and managing the prediction ML model.
Supports hot-reload: replace the .joblib file and call reload().
"""

import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib

from api.core.config import PREDICTION_MODEL_PATH, N_FEATURES

logger = logging.getLogger(__name__)


class ModelService:
    """Manages the diabetes prediction model lifecycle."""

    def __init__(self):
        self.model = None
        self.model_path: Path = PREDICTION_MODEL_PATH
        self.model_type: str = "Not loaded"
        self.last_updated: str | None = None
        self.metrics: dict = {}

    def load(self) -> bool:
        """Load model from disk. Returns True if successful."""
        try:
            if not self.model_path.exists():
                logger.warning(f"Model file not found: {self.model_path}")
                return False

            self.model = joblib.load(self.model_path)
            self.model_type = type(self.model).__name__
            self.last_updated = datetime.now().isoformat()

            # Try to load metrics if saved alongside model
            metrics_path = self.model_path.with_suffix(".metrics.joblib")
            if metrics_path.exists():
                self.metrics = joblib.load(metrics_path)

            logger.info(f"Model loaded: {self.model_type} from {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def reload(self) -> bool:
        """Hot-reload model from disk."""
        logger.info("Reloading prediction model...")
        return self.load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, features: list[float]) -> dict:
        """
        Predict diabetes risk for a single sample.

        Args:
            features: List of 154 normalized feature values

        Returns:
            dict with prediction, probability, label
        """
        if not self.is_loaded:
            raise RuntimeError("Prediction model is not loaded")

        X = np.array(features).reshape(1, -1)

        if X.shape[1] != N_FEATURES:
            raise ValueError(f"Expected {N_FEATURES} features, got {X.shape[1]}")

        prediction = int(self.model.predict(X)[0])

        # Get probability
        if hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(X)[0][1])
        else:
            probability = float(prediction)

        return {
            "prediction": prediction,
            "prediction_label": "Diabetes" if prediction == 1 else "No Diabetes",
            "probability": round(probability, 4),
        }

    def predict_batch(self, samples: list[list[float]]) -> list[dict]:
        """Predict for multiple samples."""
        if not self.is_loaded:
            raise RuntimeError("Prediction model is not loaded")

        X = np.array(samples)

        if X.shape[1] != N_FEATURES:
            raise ValueError(f"Expected {N_FEATURES} features, got {X.shape[1]}")

        predictions = self.model.predict(X).astype(int)

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(X)[:, 1]
        else:
            probabilities = predictions.astype(float)

        results = []
        for pred, prob in zip(predictions, probabilities):
            results.append(
                {
                    "prediction": int(pred),
                    "prediction_label": "Diabetes" if pred == 1 else "No Diabetes",
                    "probability": round(float(prob), 4),
                }
            )
        return results

    def get_info(self) -> dict:
        """Get model metadata."""
        return {
            "model_type": self.model_type,
            "n_features": N_FEATURES,
            "training_accuracy": self.metrics.get("accuracy"),
            "training_f1": self.metrics.get("f1"),
            "training_roc_auc": self.metrics.get("roc_auc"),
            "last_updated": self.last_updated,
        }


# Singleton instance
model_service = ModelService()
