"""
SHAP & Feature Importance Analysis cho dự án dự đoán tiểu đường.
Phần việc của Kiên — Giải thích mô hình.

Usage:
    python -m scripts.shap_analysis

Prerequisite:
    Chạy model_comparison.py trước để tạo models/diabetes_model.joblib

Output:
    reports/figures/shap/       — SHAP charts
    reports/model_report.md     — Append SHAP section vào report
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from datetime import datetime

from api.core.config import DATA_DIR, MODEL_DIR

# ─── Configuration ──────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "shap"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_report.md"
SHAP_SAMPLE_SIZE = 2000  # For SHAP computation (can be slow)
RANDOM_STATE = 42

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
sns.set_theme(style="whitegrid", palette="husl")


def load_model_and_data():
    """Load best model and test data."""
    print("📂 Loading model and data...")

    # Load model
    model_path = MODEL_DIR / "diabetes_model.joblib"
    if not model_path.exists():
        print("❌ Model not found! Run model_comparison.py first.")
        sys.exit(1)

    model = joblib.load(model_path)
    print(f"   Model: {type(model).__name__}")

    # Load metrics
    metrics_path = MODEL_DIR / "diabetes_model.metrics.joblib"
    metrics = joblib.load(metrics_path) if metrics_path.exists() else {}
    print(f"   Model name: {metrics.get('model_name', 'Unknown')}")

    # Load data
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

    print(f"   Test data: {X_test.shape[0]:,} samples, {X_test.shape[1]} features")

    return model, metrics, X_train, X_test, y_test


def plot_feature_importance(model, feature_names):
    """Plot built-in feature importance from tree-based models."""
    print("\n📊 1. Feature Importance (built-in)...")

    if not hasattr(model, "feature_importances_"):
        # For non-tree models, try to get coefficients
        if hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            print("   ⚠️ Model doesn't support built-in feature importance, skipping...")
            return None

    else:
        importances = model.feature_importances_

    # Sort and get top 25
    indices = np.argsort(importances)[::-1][:25]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(12, 10))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))

    bars = ax.barh(range(len(top_features)), top_importances[::-1],
                   color=colors[::-1], edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1], fontsize=9)
    ax.set_xlabel("Importance Score")
    ax.set_title("Top 25 Feature Importance (Built-in)", fontsize=14, fontweight="bold")

    # Add value labels
    for bar, val in zip(bars, top_importances[::-1]):
        ax.text(val + max(top_importances) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_feature_importance.png")
    plt.close()

    return list(zip(top_features, top_importances.tolist()))


def compute_shap_values(model, X_test, feature_names):
    """Compute SHAP values."""
    print(f"\n📊 2. Computing SHAP values (sample={SHAP_SAMPLE_SIZE})...")

    # Sample for speed
    np.random.seed(RANDOM_STATE)
    if len(X_test) > SHAP_SAMPLE_SIZE:
        idx = np.random.choice(len(X_test), SHAP_SAMPLE_SIZE, replace=False)
        X_shap = X_test.iloc[idx].reset_index(drop=True)
    else:
        X_shap = X_test.copy()

    print(f"   Using {len(X_shap):,} samples for SHAP computation...")

    # Choose explainer based on model type
    model_type = type(model).__name__

    if model_type in ["XGBClassifier", "RandomForestClassifier", "GradientBoostingClassifier"]:
        print(f"   Using TreeExplainer for {model_type}...")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    else:
        print(f"   Using KernelExplainer for {model_type} (may be slow)...")
        # Use a background summary for kernel explainer
        background = shap.sample(X_shap, min(100, len(X_shap)))
        if hasattr(model, "predict_proba"):
            explainer = shap.KernelExplainer(model.predict_proba, background)
        else:
            explainer = shap.KernelExplainer(model.predict, background)
        shap_values = explainer.shap_values(X_shap)

    # Handle different SHAP output shapes
    if isinstance(shap_values, list):
        # Binary classification: use positive class (index 1)
        shap_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = shap_values

    print(f"   SHAP values shape: {shap_vals.shape}")
    return shap_vals, X_shap, explainer


def plot_shap_summary(shap_vals, X_shap):
    """SHAP Summary Plot (beeswarm)."""
    print("📊 3. SHAP Summary Plot (Beeswarm)...")

    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_vals, X_shap, max_display=20, show=False, plot_size=None)
    plt.title("SHAP Summary — Top 20 Features ảnh hưởng đến dự đoán Diabetes",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_shap_summary_beeswarm.png")
    plt.close()


def plot_shap_bar(shap_vals, X_shap):
    """SHAP Bar Plot (mean |SHAP|)."""
    print("📊 4. SHAP Bar Plot...")

    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_vals, X_shap, plot_type="bar", max_display=20,
                      show=False, plot_size=None)
    plt.title("SHAP Feature Importance — Mean |SHAP value|",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_shap_bar.png")
    plt.close()


def plot_shap_dependence(shap_vals, X_shap):
    """SHAP Dependence Plots for top 5 features."""
    print("📊 5. SHAP Dependence Plots (top 5 features)...")

    # Get top 5 by mean |SHAP|
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top5_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_features = X_shap.columns[top5_idx].tolist()

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    for i, (feat, ax_idx) in enumerate(zip(top5_features, axes)):
        plt.sca(ax_idx)
        feat_idx = X_shap.columns.get_loc(feat)
        shap.dependence_plot(feat_idx, shap_vals, X_shap, show=False, ax=ax_idx)
        ax_idx.set_title(feat, fontsize=10, fontweight="bold")

    fig.suptitle("SHAP Dependence Plots — Top 5 Features",
                 fontsize=14, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_shap_dependence.png")
    plt.close()

    return top5_features


def plot_shap_waterfall(shap_vals, X_shap, explainer, y_test_sample=None):
    """SHAP Waterfall plots for sample predictions."""
    print("📊 6. SHAP Waterfall Plots (2 examples)...")

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Find one positive and one negative prediction
    mean_shap_per_sample = shap_vals.sum(axis=1)
    high_risk_idx = np.argmax(mean_shap_per_sample)
    low_risk_idx = np.argmin(mean_shap_per_sample)

    examples = [
        (high_risk_idx, "High Risk Example"),
        (low_risk_idx, "Low Risk Example"),
    ]

    for i, (idx, title) in enumerate(examples):
        plt.sca(axes[i])

        # Create SHAP Explanation object
        if hasattr(explainer, "expected_value"):
            base_value = explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1] if len(base_value) > 1 else base_value[0]
        else:
            base_value = 0

        explanation = shap.Explanation(
            values=shap_vals[idx],
            base_values=base_value,
            data=X_shap.iloc[idx].values,
            feature_names=X_shap.columns.tolist(),
        )

        shap.waterfall_plot(explanation, max_display=15, show=False)
        axes[i].set_title(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_shap_waterfall.png")
    plt.close()


def get_top_features_summary(shap_vals, feature_names):
    """Get summary of top features by SHAP importance."""
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    indices = np.argsort(mean_abs_shap)[::-1][:20]

    summary = []
    for idx in indices:
        summary.append({
            "feature": feature_names[idx],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 6),
        })

    return summary


def append_shap_report(feature_importance, shap_summary, top5_features):
    """Append SHAP section to model report."""
    print("\n📝 Appending SHAP analysis to report...")

    shap_section = f"""

---

## 5. SHAP & Feature Importance — Giải thích mô hình

**Ngày phân tích:** {datetime.now().strftime("%d/%m/%Y")}

### 5.1 Feature Importance (Built-in)

"""
    if feature_importance:
        shap_section += "| Rank | Feature | Importance |\n|------|---------|------------|\n"
        for i, (feat, imp) in enumerate(feature_importance[:15]):
            shap_section += f"| {i+1} | `{feat}` | {imp:.4f} |\n"

    shap_section += """
![Feature Importance](figures/shap/01_feature_importance.png)

### 5.2 SHAP Analysis

#### 5.2.1 SHAP Summary (Beeswarm Plot)

Mỗi điểm đại diện cho 1 mẫu. Trục X là SHAP value (ảnh hưởng đến dự đoán).
Màu đỏ = giá trị feature cao, màu xanh = giá trị feature thấp.

![SHAP Summary](figures/shap/02_shap_summary_beeswarm.png)

#### 5.2.2 SHAP Feature Importance

Mean |SHAP value| — đo lường mức độ ảnh hưởng trung bình của từng feature.

![SHAP Bar](figures/shap/03_shap_bar.png)

### 5.3 Top 20 Features theo SHAP

| Rank | Feature | Mean |SHAP| |
|------|---------|-------------|
"""
    for i, item in enumerate(shap_summary[:20]):
        shap_section += f"| {i+1} | `{item['feature']}` | {item['mean_abs_shap']:.6f} |\n"

    shap_section += f"""
### 5.4 SHAP Dependence Plots

Top 5 features: `{'`, `'.join(top5_features)}`

![SHAP Dependence](figures/shap/04_shap_dependence.png)

### 5.5 SHAP Waterfall — Giải thích từng dự đoán

2 ví dụ: 1 high risk + 1 low risk, cho thấy features nào đóng góp nhiều nhất.

![SHAP Waterfall](figures/shap/05_shap_waterfall.png)

---

## 6. Trả lời câu hỏi nghiên cứu

### Câu hỏi 1: Những yếu tố nào ảnh hưởng mạnh nhất đến nguy cơ mắc tiểu đường?

Dựa trên SHAP analysis, **Top 5 features quan trọng nhất:**

"""
    for i, item in enumerate(shap_summary[:5]):
        shap_section += f"{i+1}. **`{item['feature']}`** (Mean |SHAP| = {item['mean_abs_shap']:.6f})\n"

    shap_section += """

### Câu hỏi 2: Mô hình nào cho kết quả tốt nhất?

→ Xem Section 4 ở trên (Model Selection).

### Câu hỏi 3: Làm thế nào để giải thích kết quả dự đoán?

- **SHAP values** cho phép giải thích từng dự đoán cụ thể
- **Waterfall plot** cho thấy từng feature đóng góp bao nhiêu vào kết quả
- Có thể tích hợp SHAP vào API để frontend hiển thị giải thích cho người dùng

---

*SHAP Analysis được tạo bởi `scripts/shap_analysis.py`*
"""

    # Append to existing report
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        # Remove the trailing auto-gen line to append cleanly
        if "*Báo cáo được tạo tự động bởi" in existing:
            existing = existing[:existing.rfind("*Báo cáo được tạo tự động bởi")]
        full_report = existing.rstrip() + "\n" + shap_section
    else:
        full_report = shap_section

    REPORT_PATH.write_text(full_report, encoding="utf-8")
    print(f"   ✅ SHAP section appended to: {REPORT_PATH}")


def main():
    print("=" * 60)
    print("🔍 SHAP & Feature Importance — Phần việc của Kiên")
    print("=" * 60)

    # Create output directory
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load model and data
    model, metrics, X_train, X_test, y_test = load_model_and_data()
    feature_names = X_test.columns.tolist()

    # 1. Feature Importance (built-in)
    feature_importance = plot_feature_importance(model, feature_names)

    # 2. Compute SHAP values
    shap_vals, X_shap, explainer = compute_shap_values(model, X_test, feature_names)

    # 3. SHAP Summary Plot
    plot_shap_summary(shap_vals, X_shap)

    # 4. SHAP Bar Plot
    plot_shap_bar(shap_vals, X_shap)

    # 5. SHAP Dependence Plots
    top5_features = plot_shap_dependence(shap_vals, X_shap)

    # 6. SHAP Waterfall
    plot_shap_waterfall(shap_vals, X_shap, explainer)

    # Get summary
    shap_summary = get_top_features_summary(shap_vals, feature_names)

    # 7. Append to report
    append_shap_report(feature_importance, shap_summary, top5_features)

    print("\n" + "=" * 60)
    print("✅ SHAP Analysis Complete!")
    print(f"   📁 Figures: {FIGURES_DIR}")
    print(f"   📄 Report:  {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
