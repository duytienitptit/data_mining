"""
Cluster service for loading and managing the risk group clustering model.
Supports hot-reload: replace the .joblib file and call reload().
"""

import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import joblib

from api.core.config import CLUSTERING_MODEL_PATH, N_FEATURES, RISK_LABELS

logger = logging.getLogger(__name__)


class ClusterService:
    """Manages the risk group clustering model lifecycle."""

    def __init__(self):
        self.model = None
        self.model_path: Path = CLUSTERING_MODEL_PATH
        self.model_type: str = "Not loaded"
        self.last_updated: str | None = None
        self.cluster_centers_: np.ndarray | None = None

    def load(self) -> bool:
        """Load clustering model from disk. Returns True if successful."""
        try:
            if not self.model_path.exists():
                logger.warning(f"Clustering model not found: {self.model_path}")
                return False

            self.model = joblib.load(self.model_path)
            self.model_type = type(self.model).__name__
            self.last_updated = datetime.now().isoformat()

            if hasattr(self.model, "cluster_centers_"):
                self.cluster_centers_ = self.model.cluster_centers_

            logger.info(
                f"Clustering model loaded: {self.model_type} from {self.model_path}"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load clustering model: {e}")
            return False

    def reload(self) -> bool:
        """Hot-reload clustering model from disk."""
        logger.info("Reloading clustering model...")
        return self.load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict_risk_group(self, features: list[float]) -> dict:
        """
        Predict risk group for a single sample.

        Args:
            features: List of 154 normalized feature values

        Returns:
            dict with cluster_id and risk_group label
        """
        if not self.is_loaded:
            raise RuntimeError("Clustering model is not loaded")

        X = np.array(features).reshape(1, -1)

        if X.shape[1] != N_FEATURES:
            raise ValueError(f"Expected {N_FEATURES} features, got {X.shape[1]}")

        cluster_id = int(self.model.predict(X)[0])
        risk_label = RISK_LABELS.get(cluster_id, f"Cluster {cluster_id}")

        return {
            "cluster_id": cluster_id,
            "risk_group": risk_label,
        }

    def predict_risk_group_from_probability(self, probability: float) -> str:
        """
        Fallback: determine risk group based on prediction probability.
        Used when clustering model is not available.

        Args:
            probability: Diabetes prediction probability (0-1)

        Returns:
            Risk group label
        """
        if probability < 0.3:
            return "Low"
        elif probability < 0.6:
            return "Medium"
        else:
            return "High"

    def get_risk_group(self, features: list[float], probability: float) -> str:
        """
        Get risk group using the clustering model if available,
        otherwise fallback to probability-based logic.
        """
        if self.is_loaded:
            try:
                cluster_result = self.predict_risk_group(features)
                return cluster_result["risk_group"]
            except Exception as e:
                logger.error(f"Cluster prediction failed: {e}. Falling back to probability.")
        
        return self.predict_risk_group_from_probability(probability)


# Singleton instance
cluster_service = ClusterService()
