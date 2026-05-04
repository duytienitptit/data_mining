"""
Train a temporary XGBoost model for diabetes prediction.
This is a placeholder until Kiên provides the final model.

Usage:
    python -m scripts.train_temp_model

Output:
    models/diabetes_model.joblib
    models/diabetes_model.metrics.joblib
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from xgboost import XGBClassifier
import joblib

from api.core.config import DATA_DIR, MODEL_DIR


def main():
    print("=" * 60)
    print("🔧 Training temporary XGBoost model")
    print("=" * 60)

    # Create models directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n📂 Loading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"   Test:  {X_test.shape[0]:,} samples, {X_test.shape[1]} features")
    print(f"   Class distribution (train): {np.bincount(y_train)}")

    # Calculate scale_pos_weight for imbalanced classes
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / n_pos
    print(f"   scale_pos_weight: {scale_pos_weight:.2f}")

    # Train XGBoost
    print("\n🏋️ Training XGBoost...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Evaluate
    print("\n📊 Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   ROC-AUC:   {roc_auc:.4f}")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    # Save model
    model_path = MODEL_DIR / "diabetes_model.joblib"
    joblib.dump(model, model_path)
    print(f"\n💾 Model saved to: {model_path}")

    # Save metrics alongside model
    metrics = {
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "model_type": "XGBClassifier",
        "n_estimators": 200,
        "max_depth": 6,
        "note": "Temporary model — replace with Kiên's final model",
    }
    metrics_path = MODEL_DIR / "diabetes_model.metrics.joblib"
    joblib.dump(metrics, metrics_path)
    print(f"📋 Metrics saved to: {metrics_path}")

    # Top 10 feature importance
    print("\n🔝 Top 10 Important Features:")
    importances = model.feature_importances_
    feature_names = X_train.columns.tolist()
    top_indices = np.argsort(importances)[::-1][:10]
    for i, idx in enumerate(top_indices):
        print(f"   {i+1:2d}. {feature_names[idx]:40s} → {importances[idx]:.4f}")

    print("\n✅ Done! Model ready for API.")
    print(f"   Start API with: uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
