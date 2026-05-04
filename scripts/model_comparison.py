"""
Model Comparison cho dự án dự đoán tiểu đường.
Phần việc của Kiên — So sánh 4 mô hình ML.

Models: Logistic Regression, LinearSVC, Random Forest, XGBoost
Metrics: Accuracy, Precision, Recall, F1, ROC-AUC

Usage:
    python -m scripts.model_comparison

Output:
    models/diabetes_model.joblib         — Best model
    models/diabetes_model.metrics.joblib — Metrics
    reports/figures/models/              — Charts
    reports/model_report.md              — Report (phần model comparison)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)
from sklearn.model_selection import cross_val_score
import joblib
from datetime import datetime

from api.core.config import DATA_DIR, MODEL_DIR

# ─── Configuration ──────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_report.md"
RANDOM_STATE = 42
CV_FOLDS = 5

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
sns.set_theme(style="whitegrid", palette="husl")


def load_data():
    """Load preprocessed train/test data."""
    print("📂 Loading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"   Test:  {X_test.shape[0]:,} samples")
    print(f"   Class distribution (train): {np.bincount(y_train)}")

    # Calculate scale_pos_weight for imbalanced classes
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / n_pos
    print(f"   scale_pos_weight: {scale_pos_weight:.2f}")

    return X_train, X_test, y_train, y_test, scale_pos_weight


def get_models(scale_pos_weight):
    """Define all models to compare."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Linear SVC": CalibratedClassifierCV(
            LinearSVC(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            cv=3,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    return models


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    """Train all models and evaluate on test set."""
    print("\n" + "=" * 60)
    print("🏋️ Training & Evaluating Models")
    print("=" * 60)

    results = {}

    for name, model in models.items():
        print(f"\n{'─' * 50}")
        print(f"📌 {name}")
        print(f"{'─' * 50}")

        start = time.time()

        # Train
        if name == "XGBoost":
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        else:
            model.fit(X_train, y_train)

        train_time = time.time() - start
        print(f"   Training time: {train_time:.1f}s")

        # Predict
        y_pred = model.predict(X_test)

        # Get probabilities
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = y_pred.astype(float)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        # Store results
        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "train_time": train_time,
        }

        print(f"   Accuracy:   {accuracy:.4f}")
        print(f"   Precision:  {precision:.4f}")
        print(f"   Recall:     {recall:.4f}")
        print(f"   F1 Score:   {f1:.4f}")
        print(f"   ROC-AUC:    {roc_auc:.4f}")

    return results


def cross_validate_models(models, X_train, y_train):
    """Run cross-validation on training set."""
    print("\n" + "=" * 60)
    print("🔄 Cross-Validation (5-fold)")
    print("=" * 60)

    cv_results = {}

    for name, model in models.items():
        print(f"\n   {name}...", end=" ")
        # Use ROC AUC for CV scoring
        scores = cross_val_score(model, X_train, y_train,
                                 cv=CV_FOLDS, scoring="roc_auc", n_jobs=-1)
        cv_results[name] = {
            "mean": scores.mean(),
            "std": scores.std(),
            "scores": scores,
        }
        print(f"ROC-AUC = {scores.mean():.4f} ± {scores.std():.4f}")

    return cv_results


def plot_roc_curves(results, y_test):
    """Plot overlay ROC curves for all models."""
    print("\n📊 Plotting ROC Curves...")

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E53935"]

    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC = {res['roc_auc']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — So sánh 4 mô hình", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_roc_curves.png")
    plt.close()


def plot_confusion_matrices(results, y_test):
    """Plot confusion matrices for all models."""
    print("📊 Plotting Confusion Matrices...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for (name, res), ax in zip(results.items(), axes):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Diabetes", "Diabetes"],
                    yticklabels=["No Diabetes", "Diabetes"],
                    annot_kws={"size": 12})
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\n(Acc={res['accuracy']:.3f}, F1={res['f1']:.3f})",
                     fontweight="bold")

    fig.suptitle("Confusion Matrices — So sánh 4 mô hình", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_confusion_matrices.png")
    plt.close()


def plot_metrics_comparison(results):
    """Bar chart comparing all metrics across models."""
    print("📊 Plotting Metrics Comparison...")

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    model_names = list(results.keys())
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E53935"]

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(metrics))
    width = 0.18

    for i, (name, res) in enumerate(results.items()):
        values = [res[m] for m in metrics]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name,
                      color=colors[i], edgecolor="white", linewidth=1)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score")
    ax.set_title("So sánh Metrics giữa 4 mô hình", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.set_ylim(0, 1.15)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_metrics_comparison.png")
    plt.close()


def plot_cv_comparison(cv_results):
    """Plot cross-validation results."""
    print("📊 Plotting CV Results...")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E53935"]

    names = list(cv_results.keys())
    means = [cv_results[n]["mean"] for n in names]
    stds = [cv_results[n]["std"] for n in names]

    bars = ax.bar(names, means, yerr=stds, capsize=8,
                  color=colors[:len(names)], edgecolor="white", linewidth=1.5)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.005,
                f"{mean:.4f}\n±{std:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")

    ax.set_ylabel("ROC-AUC Score")
    ax.set_title(f"Cross-Validation ({CV_FOLDS}-Fold) — ROC-AUC", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_cross_validation.png")
    plt.close()


def select_best_model(results, cv_results):
    """Select best model based on ROC-AUC + F1 (weighted)."""
    print("\n🏆 Selecting Best Model...")

    # Score = 0.5 * ROC-AUC + 0.3 * F1 + 0.2 * CV_ROC-AUC
    scores = {}
    for name in results:
        test_roc = results[name]["roc_auc"]
        test_f1 = results[name]["f1"]
        cv_roc = cv_results[name]["mean"]
        combined = 0.5 * test_roc + 0.3 * test_f1 + 0.2 * cv_roc
        scores[name] = {
            "test_roc_auc": test_roc,
            "test_f1": test_f1,
            "cv_roc_auc": cv_roc,
            "combined_score": combined,
        }
        print(f"   {name:25s} → Combined = {combined:.4f} "
              f"(ROC={test_roc:.4f}, F1={test_f1:.4f}, CV={cv_roc:.4f})")

    best_name = max(scores, key=lambda x: scores[x]["combined_score"])
    print(f"\n   🏆 Best model: {best_name}")

    return best_name, scores


def save_best_model(best_name, results):
    """Save the best model to disk."""
    print(f"\n💾 Saving best model ({best_name})...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_model = results[best_name]["model"]
    best_res = results[best_name]

    # Save model
    model_path = MODEL_DIR / "diabetes_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"   Model saved to: {model_path}")

    # Save metrics
    metrics = {
        "model_type": type(best_model).__name__,
        "model_name": best_name,
        "accuracy": round(best_res["accuracy"], 4),
        "precision": round(best_res["precision"], 4),
        "recall": round(best_res["recall"], 4),
        "f1": round(best_res["f1"], 4),
        "roc_auc": round(best_res["roc_auc"], 4),
        "note": f"Best model selected by Kiên — {best_name}",
    }
    metrics_path = MODEL_DIR / "diabetes_model.metrics.joblib"
    joblib.dump(metrics, metrics_path)
    print(f"   Metrics saved to: {metrics_path}")

    return metrics


def generate_report(results, cv_results, best_name, scores, y_test):
    """Generate model comparison report section."""
    print("\n📝 Generating model report...")

    # Classification reports
    class_reports = {}
    for name, res in results.items():
        class_reports[name] = classification_report(y_test, res["y_pred"],
                                                    target_names=["No Diabetes", "Diabetes"])

    report = f"""# Báo cáo: Mô hình & Đánh giá
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Kiên  
**Ngày:** {datetime.now().strftime("%d/%m/%Y")}  
**Phiên bản:** 1.0.0

---

## 1. Phương pháp

### 1.1 Các mô hình được so sánh

| # | Mô hình | Loại | Ghi chú |
|---|---------|------|---------|
| 1 | Logistic Regression | Linear | Baseline, class_weight="balanced" |
| 2 | Linear SVC | Linear SVM | CalibratedClassifierCV cho probabilities |
| 3 | Random Forest | Ensemble | 200 trees, max_depth=15 |
| 4 | XGBoost | Gradient Boosting | 200 estimators, scale_pos_weight |

### 1.2 Metrics
- **Accuracy**: Tỷ lệ dự đoán đúng
- **Precision**: Trong các dự đoán Diabetes, bao nhiêu % đúng
- **Recall**: Trong các ca Diabetes thực tế, bao nhiêu % được phát hiện
- **F1 Score**: Trung bình điều hòa của Precision và Recall
- **ROC-AUC**: Khả năng phân biệt giữa 2 lớp

---

## 2. Kết quả Test Set

### 2.1 Bảng so sánh tổng hợp

| Mô hình | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Time (s) |
|---------|----------|-----------|--------|----------|---------|----------|
"""
    for name, res in results.items():
        marker = " ⭐" if name == best_name else ""
        report += (f"| {name}{marker} | {res['accuracy']:.4f} | {res['precision']:.4f} | "
                   f"{res['recall']:.4f} | {res['f1']:.4f} | {res['roc_auc']:.4f} | "
                   f"{res['train_time']:.1f} |\n")

    report += f"""
> ⭐ **Best model: {best_name}**

![ROC Curves](figures/models/01_roc_curves.png)

![Metrics Comparison](figures/models/03_metrics_comparison.png)

### 2.2 Confusion Matrices

![Confusion Matrices](figures/models/02_confusion_matrices.png)

### 2.3 Classification Reports

"""
    for name, cr in class_reports.items():
        report += f"#### {name}\n```\n{cr}```\n\n"

    report += f"""---

## 3. Cross-Validation ({CV_FOLDS}-Fold)

| Mô hình | ROC-AUC (mean) | Std |
|---------|---------------|-----|
"""
    for name, cv in cv_results.items():
        report += f"| {name} | {cv['mean']:.4f} | ±{cv['std']:.4f} |\n"

    report += """
![Cross Validation](figures/models/04_cross_validation.png)

---

## 4. Chọn mô hình tốt nhất

### 4.1 Tiêu chí chọn

Combined Score = 0.5 × ROC-AUC (test) + 0.3 × F1 (test) + 0.2 × ROC-AUC (CV)

| Mô hình | Test ROC-AUC | Test F1 | CV ROC-AUC | Combined Score |
|---------|-------------|---------|-----------|---------------|
"""
    for name, s in scores.items():
        marker = " ⭐" if name == best_name else ""
        report += (f"| {name}{marker} | {s['test_roc_auc']:.4f} | {s['test_f1']:.4f} | "
                   f"{s['cv_roc_auc']:.4f} | **{s['combined_score']:.4f}** |\n")

    report += f"""
### 4.2 Kết luận

**Mô hình được chọn: {best_name}**

Model đã được lưu tại `models/diabetes_model.joblib` và có thể hot-reload vào API 
bằng endpoint `POST /api/v1/model/reload`.

---

*Phần SHAP & Feature Importance xem tiếp trong section dưới (được append bởi `shap_analysis.py`)*

---

*Báo cáo được tạo tự động bởi `scripts/model_comparison.py`*
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"   ✅ Report saved to: {REPORT_PATH}")


def main():
    print("=" * 60)
    print("🤖 Model Comparison — Phần việc của Kiên")
    print("=" * 60)

    # Create output directory
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X_train, X_test, y_train, y_test, scale_pos_weight = load_data()

    # Get models
    models = get_models(scale_pos_weight)

    # Train & Evaluate
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    # Cross-Validation
    cv_results = cross_validate_models(models, X_train, y_train)

    # Plot ROC Curves
    plot_roc_curves(results, y_test)

    # Plot Confusion Matrices
    plot_confusion_matrices(results, y_test)

    # Plot Metrics Comparison
    plot_metrics_comparison(results)

    # Plot CV Results
    plot_cv_comparison(cv_results)

    # Select Best Model
    best_name, scores = select_best_model(results, cv_results)

    # Save Best Model
    metrics = save_best_model(best_name, results)

    # Generate Report
    generate_report(results, cv_results, best_name, scores, y_test)

    print("\n" + "=" * 60)
    print("✅ Model Comparison Complete!")
    print(f"   🏆 Best: {best_name} (ROC-AUC = {results[best_name]['roc_auc']:.4f})")
    print(f"   📁 Figures: {FIGURES_DIR}")
    print(f"   📄 Report:  {REPORT_PATH}")
    print(f"   🤖 Model:   {MODEL_DIR / 'diabetes_model.joblib'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
