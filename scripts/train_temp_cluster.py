"""
Train a temporary K-Means clustering model for risk groups.
This is a placeholder until Tú provides the final clustering model.

Usage:
    python -m scripts.train_temp_cluster

Output:
    models/clustering_model.joblib
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

from api.core.config import DATA_DIR, MODEL_DIR


def main():
    print("=" * 60)
    print("🔧 Training temporary K-Means clustering model")
    print("=" * 60)

    # Create models directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load data (use a sample for speed if dataset is large)
    print("\n📂 Loading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    print(f"   Total samples: {X_train.shape[0]:,}")

    # Sample for faster clustering if too large
    if X_train.shape[0] > 20000:
        X_sample = X_train.sample(n=20000, random_state=42)
        print(f"   Using sample of 20,000 for clustering")
    else:
        X_sample = X_train

    # Train K-Means with k=3 (Low, Medium, High risk)
    print("\n🏋️ Training K-Means (k=3)...")
    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10,
        max_iter=300,
    )
    labels = model.fit_predict(X_sample)

    # Evaluate
    sil_score = silhouette_score(X_sample, labels, sample_size=5000, random_state=42)
    print(f"\n📊 Evaluation:")
    print(f"   Silhouette Score: {sil_score:.4f}")

    # Cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n   Cluster Distribution:")
    for cluster_id, count in zip(unique, counts):
        pct = count / len(labels) * 100
        risk_label = {0: "Low", 1: "Medium", 2: "High"}.get(cluster_id, f"C{cluster_id}")
        print(f"   Cluster {cluster_id} ({risk_label:>6s}): {count:,} samples ({pct:.1f}%)")

    # Save model
    model_path = MODEL_DIR / "clustering_model.joblib"
    joblib.dump(model, model_path)
    print(f"\n💾 Clustering model saved to: {model_path}")

    print("\n✅ Done! Clustering model ready for API.")


if __name__ == "__main__":
    main()
