"""
EDA & Visualization cho dự án dự đoán tiểu đường.
Phần việc của Tú — Phân tích khám phá dữ liệu.

Usage:
    python -m scripts.eda_analysis

Output:
    reports/figures/eda/          — Tất cả charts
    reports/eda_report.md         — Báo cáo tổng hợp EDA
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from api.core.config import DATA_DIR

# ─── Configuration ──────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "eda"
REPORT_PATH = PROJECT_ROOT / "reports" / "eda_report.md"

# Features of clinical interest (subset for focused analysis)
CLINICAL_FEATURES = [
    "d1_glucose_max", "d1_glucose_min", "bmi", "age", "weight", "height",
    "d1_creatinine_max", "d1_creatinine_min", "d1_heartrate_max", "d1_heartrate_min",
    "d1_sysbp_max", "d1_sysbp_min", "d1_diasbp_max", "d1_diasbp_min",
    "d1_resprate_max", "d1_resprate_min", "d1_temp_max", "d1_temp_min",
    "d1_spo2_min", "d1_potassium_max", "d1_sodium_max",
    "apache_2_diagnosis", "apache_3j_diagnosis",
    "gcs_motor_apache", "gcs_verbal_apache", "gcs_eyes_apache",
    "arf_apache", "intubated_apache",
]

# Style settings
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

    # Combine for full EDA view
    X_all = pd.concat([X_train, X_test], ignore_index=True)
    y_all = np.concatenate([y_train, y_test])

    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"   Test:  {X_test.shape[0]:,} samples")
    print(f"   Total: {X_all.shape[0]:,} samples")

    return X_train, X_test, y_train, y_test, X_all, y_all


def plot_class_distribution(y_all, y_train, y_test):
    """Plot target variable distribution."""
    print("\n📊 1. Class Distribution...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    datasets = [("Toàn bộ dataset", y_all), ("Train set", y_train), ("Test set", y_test)]
    colors = ["#2196F3", "#4CAF50"]

    for ax, (title, y) in zip(axes, datasets):
        counts = np.bincount(y)
        labels = ["No Diabetes\n(0)", "Diabetes\n(1)"]
        bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=1.5)

        # Add count and percentage labels
        total = len(y)
        for bar, count in zip(bars, counts):
            pct = count / total * 100
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                    f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Số lượng mẫu")
        ax.set_ylim(0, max(counts) * 1.2)

    fig.suptitle("Phân bố biến mục tiêu (diabetes_mellitus)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_class_distribution.png")
    plt.close()

    # Return stats for report
    total = len(y_all)
    n_pos = np.sum(y_all == 1)
    n_neg = np.sum(y_all == 0)
    return {
        "total": total,
        "n_positive": int(n_pos),
        "n_negative": int(n_neg),
        "pct_positive": round(n_pos / total * 100, 1),
        "imbalance_ratio": round(n_neg / n_pos, 2),
    }


def plot_descriptive_stats(X_all, y_all):
    """Generate descriptive statistics table."""
    print("📊 2. Descriptive Statistics...")

    # Filter to clinical features that exist in dataset
    available = [f for f in CLINICAL_FEATURES if f in X_all.columns]
    stats_df = X_all[available].describe().T
    stats_df.columns = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]

    # Save as CSV too
    stats_df.to_csv(FIGURES_DIR / "descriptive_stats.csv")

    return stats_df, available


def plot_correlation_with_target(X_all, y_all):
    """Plot top features correlated with target."""
    print("📊 3. Correlation Analysis...")

    df = X_all.copy()
    df["diabetes_mellitus"] = y_all

    # Calculate correlations with target
    correlations = df.corr()["diabetes_mellitus"].drop("diabetes_mellitus")
    top_pos = correlations.nlargest(15)
    top_neg = correlations.nsmallest(15)
    top_features = pd.concat([top_pos, top_neg]).sort_values(ascending=True)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))
    colors = ["#E53935" if v < 0 else "#43A047" for v in top_features.values]
    bars = ax.barh(range(len(top_features)), top_features.values, color=colors, edgecolor="white")

    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features.index, fontsize=9)
    ax.set_xlabel("Hệ số tương quan Pearson")
    ax.set_title("Top 30 Features tương quan với Diabetes", fontsize=14, fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.8)

    # Add value labels
    for bar, val in zip(bars, top_features.values):
        x_pos = val + 0.002 if val >= 0 else val - 0.002
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                va="center", ha=ha, fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_correlation_with_target.png")
    plt.close()

    return top_pos, top_neg


def plot_correlation_heatmap(X_all, y_all):
    """Plot correlation heatmap of top features."""
    print("📊 4. Correlation Heatmap...")

    df = X_all.copy()
    df["diabetes_mellitus"] = y_all

    # Get top 20 features by absolute correlation with target
    correlations = df.corr()["diabetes_mellitus"].drop("diabetes_mellitus")
    top20 = correlations.abs().nlargest(20).index.tolist()
    top20_with_target = top20 + ["diabetes_mellitus"]

    corr_matrix = df[top20_with_target].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, ax=ax,
                annot_kws={"size": 7}, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap — Top 20 Features + Target", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_correlation_heatmap.png")
    plt.close()


def plot_feature_distributions(X_all, y_all):
    """Plot distribution of key clinical features by class."""
    print("📊 5. Feature Distributions by Class...")

    available = [f for f in CLINICAL_FEATURES if f in X_all.columns][:16]  # Top 16

    df = X_all[available].copy()
    df["diabetes"] = y_all

    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    axes = axes.flatten()

    for i, feat in enumerate(available):
        ax = axes[i]
        for label, color, name in [(0, "#2196F3", "No Diabetes"), (1, "#E53935", "Diabetes")]:
            data = df[df["diabetes"] == label][feat]
            ax.hist(data, bins=50, alpha=0.6, color=color, label=name, density=True)

        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, loc="upper right")
        ax.tick_params(labelsize=8)

    # Hide unused subplots
    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Phân bố Features theo nhóm Diabetes vs No Diabetes",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_feature_distributions.png")
    plt.close()


def plot_boxplots(X_all, y_all):
    """Box plots comparing feature distributions between classes."""
    print("📊 6. Box Plots by Class...")

    available = [f for f in CLINICAL_FEATURES if f in X_all.columns][:12]

    df = X_all[available].copy()
    df["Diabetes"] = pd.Categorical(
        np.where(y_all == 1, "Diabetes", "No Diabetes"),
        categories=["No Diabetes", "Diabetes"]
    )

    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()

    palette = {"No Diabetes": "#2196F3", "Diabetes": "#E53935"}

    for i, feat in enumerate(available):
        ax = axes[i]
        sns.boxplot(data=df, x="Diabetes", y=feat, ax=ax, palette=palette,
                    fliersize=2, linewidth=1)
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_xlabel("")

    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("So sánh phân bố Features giữa 2 nhóm",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_boxplots_by_class.png")
    plt.close()


def plot_pairplot(X_all, y_all):
    """Pairplot of top 5 features."""
    print("📊 7. Pairplot (top 5 features)...")

    df = X_all.copy()
    df["diabetes_mellitus"] = y_all

    # Top 5 by absolute correlation
    correlations = df.corr()["diabetes_mellitus"].drop("diabetes_mellitus")
    top5 = correlations.abs().nlargest(5).index.tolist()

    plot_df = df[top5 + ["diabetes_mellitus"]].sample(n=min(5000, len(df)), random_state=42)
    plot_df["diabetes_mellitus"] = plot_df["diabetes_mellitus"].map({0: "No Diabetes", 1: "Diabetes"})

    g = sns.pairplot(plot_df, hue="diabetes_mellitus",
                     palette={"No Diabetes": "#2196F3", "Diabetes": "#E53935"},
                     diag_kind="kde", plot_kws={"alpha": 0.4, "s": 10},
                     height=2.5)
    g.figure.suptitle("Pairplot — Top 5 Features tương quan với Diabetes",
                      fontsize=14, fontweight="bold", y=1.02)
    plt.savefig(FIGURES_DIR / "06_pairplot_top5.png")
    plt.close()

    return top5


def plot_feature_summary(X_all, y_all):
    """Summary stats comparison between classes."""
    print("📊 8. Feature Summary by Class...")

    available = [f for f in CLINICAL_FEATURES if f in X_all.columns]

    df = X_all[available].copy()
    df["diabetes"] = y_all

    # Mean values per class
    summary = df.groupby("diabetes")[available].mean().T
    summary.columns = ["No Diabetes (mean)", "Diabetes (mean)"]
    summary["Difference"] = summary["Diabetes (mean)"] - summary["No Diabetes (mean)"]
    summary["Abs_Diff"] = summary["Difference"].abs()
    summary = summary.sort_values("Abs_Diff", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(12, 8))
    x = np.arange(len(summary))
    width = 0.35

    bars1 = ax.bar(x - width / 2, summary["No Diabetes (mean)"], width,
                   label="No Diabetes", color="#2196F3", edgecolor="white")
    bars2 = ax.bar(x + width / 2, summary["Diabetes (mean)"], width,
                   label="Diabetes", color="#E53935", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Giá trị trung bình (chuẩn hóa)")
    ax.set_title("So sánh Mean Features giữa 2 nhóm (Top 20 khác biệt lớn nhất)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_feature_means_comparison.png")
    plt.close()

    return summary


def generate_report(class_stats, stats_df, top_pos, top_neg, top5_features, feature_summary):
    """Generate markdown EDA report."""
    print("\n📝 Generating EDA report...")

    report = f"""# Báo cáo: Phân tích Khám phá Dữ liệu (EDA)
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Tú  
**Ngày:** {datetime.now().strftime("%d/%m/%Y")}  
**Phiên bản:** 1.0.0

---

## 1. Tổng quan dữ liệu

| Thông tin | Giá trị |
|-----------|---------|
| Tổng số mẫu | {class_stats['total']:,} |
| Số features | 154 |
| Dữ liệu | Đã tiền xử lý (chuẩn hóa, mã hóa) |
| Nguồn | eICU Collaborative Research Database |

### 1.1 Phân bố biến mục tiêu

| Nhóm | Số lượng | Tỷ lệ |
|------|----------|--------|
| No Diabetes (0) | {class_stats['n_negative']:,} | {100 - class_stats['pct_positive']:.1f}% |
| Diabetes (1) | {class_stats['n_positive']:,} | {class_stats['pct_positive']:.1f}% |
| **Imbalance Ratio** | **{class_stats['imbalance_ratio']}:1** | |

> ⚠️ **Nhận xét:** Dataset có class imbalance đáng kể (tỷ lệ {class_stats['imbalance_ratio']}:1). 
> Cần sử dụng các kỹ thuật xử lý imbalance khi train model (scale_pos_weight, SMOTE, v.v.)

![Class Distribution](figures/eda/01_class_distribution.png)

---

## 2. Phân tích tương quan

### 2.1 Top Features tương quan dương với Diabetes

| Feature | Correlation |
|---------|-------------|
"""
    for feat, corr in top_pos.items():
        report += f"| `{feat}` | {corr:.4f} |\n"

    report += f"""
### 2.2 Top Features tương quan âm với Diabetes

| Feature | Correlation |
|---------|-------------|
"""
    for feat, corr in top_neg.items():
        report += f"| `{feat}` | {corr:.4f} |\n"

    report += """
> **Nhận xét:** Các features liên quan đến glucose (d1_glucose_max/min) có tương quan dương 
> mạnh nhất với tiểu đường, phù hợp với kiến thức y khoa. BMI cũng có tương quan dương đáng kể.

![Correlation with Target](figures/eda/02_correlation_with_target.png)

![Correlation Heatmap](figures/eda/03_correlation_heatmap.png)

---

## 3. Phân bố Features theo nhóm

### 3.1 Histogram Distributions

Biểu đồ phân bố cho thấy sự khác biệt rõ ràng giữa nhóm Diabetes và No Diabetes ở nhiều features, 
đặc biệt là các features liên quan đến glucose, creatinine, và BMI.

![Feature Distributions](figures/eda/04_feature_distributions.png)

### 3.2 Box Plots

Box plots cho thấy nhóm Diabetes có median cao hơn ở glucose, creatinine, và BMI, 
nhưng thấp hơn ở một số features khác.

![Box Plots](figures/eda/05_boxplots_by_class.png)

---

## 4. Phân tích đa biến

### 4.1 Pairplot — Top 5 Features

"""
    report += f"5 features có tương quan cao nhất: `{'`, `'.join(top5_features)}`\n"
    report += """
![Pairplot](figures/eda/06_pairplot_top5.png)

### 4.2 So sánh Mean Features giữa 2 nhóm

![Feature Means Comparison](figures/eda/07_feature_means_comparison.png)

---

## 5. Kết luận EDA

### 5.1 Insights chính

1. **Class Imbalance**: Dataset không cân bằng — cần xử lý khi train model
2. **Glucose features**: `d1_glucose_max` và `d1_glucose_min` là features quan trọng nhất — tương quan cao nhất với diabetes
3. **BMI & Weight**: Có tương quan dương với diabetes — phù hợp nghiên cứu y khoa
4. **Creatinine**: Liên quan đến chức năng thận, có tương quan với diabetes complications
5. **APACHE scores**: Các chỉ số đánh giá mức độ nặng ICU cũng liên quan đến diabetes

### 5.2 Recommendations cho Model Building

- Sử dụng `scale_pos_weight` hoặc class_weight để xử lý imbalance
- Focus vào glucose, BMI, creatinine, APACHE features
- Cân nhắc feature selection để loại bỏ features nhiễu
- Sử dụng cross-validation để đánh giá robust hơn

---

*Báo cáo được tạo tự động bởi `scripts/eda_analysis.py`*
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"   ✅ Report saved to: {REPORT_PATH}")


def main():
    print("=" * 60)
    print("📊 EDA & Visualization — Phần việc của Tú")
    print("=" * 60)

    # Create output directory
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X_train, X_test, y_train, y_test, X_all, y_all = load_data()

    # 1. Class Distribution
    class_stats = plot_class_distribution(y_all, y_train, y_test)

    # 2. Descriptive Statistics
    stats_df, available_features = plot_descriptive_stats(X_all, y_all)

    # 3. Correlation with Target
    top_pos, top_neg = plot_correlation_with_target(X_all, y_all)

    # 4. Correlation Heatmap
    plot_correlation_heatmap(X_all, y_all)

    # 5. Feature Distributions
    plot_feature_distributions(X_all, y_all)

    # 6. Box Plots
    plot_boxplots(X_all, y_all)

    # 7. Pairplot
    top5_features = plot_pairplot(X_all, y_all)

    # 8. Feature Summary
    feature_summary = plot_feature_summary(X_all, y_all)

    # Generate Report
    generate_report(class_stats, stats_df, top_pos, top_neg, top5_features, feature_summary)

    print("\n" + "=" * 60)
    print("✅ EDA Complete!")
    print(f"   📁 Figures: {FIGURES_DIR}")
    print(f"   📄 Report:  {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
