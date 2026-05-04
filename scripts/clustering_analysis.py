"""
K-Means Clustering & Risk Group Analysis cho dự án dự đoán tiểu đường.
Phần việc của Tú — Phân cụm và xây dựng Risk Groups.

Usage:
    python -m scripts.clustering_analysis

Output:
    models/clustering_model.joblib      — Final clustering model
    reports/figures/clustering/         — Tất cả charts
    reports/clustering_report.md        — Báo cáo clustering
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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
import joblib
from datetime import datetime

from api.core.config import DATA_DIR, MODEL_DIR

# ─── Configuration ──────────────────────────────────────────────
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "clustering"
REPORT_PATH = PROJECT_ROOT / "reports" / "clustering_report.md"
K_RANGE = range(2, 11)  # Test k from 2 to 10
SAMPLE_SIZE = 20000  # For faster computation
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

# ─── Clinical features for profile analysis ─────────────────────
PROFILE_FEATURES = [
    "d1_glucose_max", "d1_glucose_min", "bmi", "age",
    "d1_creatinine_max", "d1_heartrate_max", "d1_sysbp_max",
    "d1_diasbp_max", "d1_resprate_max", "d1_temp_max",
    "d1_spo2_min", "d1_potassium_max",
]


def load_data():
    """Load preprocessed data."""
    print("📂 Loading data...")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()

    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")

    # Sample for faster clustering
    if X_train.shape[0] > SAMPLE_SIZE:
        np.random.seed(RANDOM_STATE)
        idx = np.random.choice(X_train.shape[0], SAMPLE_SIZE, replace=False)
        X_sample = X_train.iloc[idx].reset_index(drop=True)
        y_sample = y_train[idx]
        print(f"   Using sample of {SAMPLE_SIZE:,} for clustering analysis")
    else:
        X_sample = X_train
        y_sample = y_train

    return X_train, y_train, X_sample, y_sample


def elbow_method(X_sample):
    """Run Elbow Method to find optimal k."""
    print("\n📊 1. Elbow Method...")

    inertias = []
    for k in K_RANGE:
        print(f"   Training K-Means with k={k}...", end=" ")
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        km.fit(X_sample)
        inertias.append(km.inertia_)
        print(f"Inertia: {km.inertia_:,.0f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(list(K_RANGE), inertias, "o-", color="#2196F3", linewidth=2, markersize=8)
    ax.set_xlabel("Số cụm (k)")
    ax.set_ylabel("Inertia (SSE)")
    ax.set_title("Elbow Method — Chọn số cụm tối ưu", fontsize=14, fontweight="bold")
    ax.set_xticks(list(K_RANGE))

    # Mark elbow point (k=3 expected)
    ax.axvline(x=3, color="#E53935", linestyle="--", alpha=0.7, label="k = 3 (suggested)")
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_elbow_method.png")
    plt.close()

    return inertias


def silhouette_analysis(X_sample):
    """Compute silhouette scores for different k values."""
    print("\n📊 2. Silhouette Analysis...")

    sil_scores = []
    # Use a smaller subsample for silhouette to keep it fast
    sil_sample_size = min(5000, len(X_sample))
    np.random.seed(RANDOM_STATE)
    sil_idx = np.random.choice(len(X_sample), sil_sample_size, replace=False)
    X_sil = X_sample.iloc[sil_idx]

    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        labels = km.fit_predict(X_sil)
        score = silhouette_score(X_sil, labels)
        sil_scores.append(score)
        print(f"   k={k}: Silhouette Score = {score:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(list(K_RANGE), sil_scores, color="#4CAF50", edgecolor="white", linewidth=1.5)

    # Highlight best k
    best_k_idx = np.argmax(sil_scores)
    bars[best_k_idx].set_color("#E53935")

    for bar, score in zip(bars, sil_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{score:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlabel("Số cụm (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Analysis — Đánh giá chất lượng phân cụm", fontsize=14, fontweight="bold")
    ax.set_xticks(list(K_RANGE))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_silhouette_scores.png")
    plt.close()

    best_k = list(K_RANGE)[best_k_idx]
    print(f"\n   🏆 Best k = {best_k} (Silhouette = {sil_scores[best_k_idx]:.4f})")

    return sil_scores, best_k


def train_final_model(X_train, X_sample, y_sample, best_k):
    """Train final K-Means model with optimal k."""
    print(f"\n🏋️ 3. Training final K-Means (k={best_k})...")

    model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=20,  # More init for final model
        max_iter=500,
    )

    # Fit on full training data
    labels_all = model.fit_predict(X_train)
    labels_sample = model.predict(X_sample)

    # Evaluate
    sil_sample_size = min(10000, len(X_train))
    np.random.seed(RANDOM_STATE)
    sil_idx = np.random.choice(len(X_train), sil_sample_size, replace=False)
    final_sil = silhouette_score(X_train.iloc[sil_idx], labels_all[sil_idx])
    print(f"   Final Silhouette Score: {final_sil:.4f}")

    # Cluster distribution
    unique, counts = np.unique(labels_all, return_counts=True)
    print(f"\n   Cluster Distribution (full training set):")
    for cluster_id, count in zip(unique, counts):
        pct = count / len(labels_all) * 100
        print(f"   Cluster {cluster_id}: {count:,} samples ({pct:.1f}%)")

    return model, labels_all, labels_sample, final_sil


def analyze_risk_groups(X_train, y_train, model, labels_all):
    """Analyze clusters and assign risk labels based on diabetes rate."""
    print("\n📊 4. Risk Group Analysis...")

    # Calculate diabetes rate per cluster
    cluster_stats = []
    for cluster_id in range(model.n_clusters):
        mask = labels_all == cluster_id
        n_samples = mask.sum()
        n_diabetes = y_train[mask].sum()
        diabetes_rate = n_diabetes / n_samples

        cluster_stats.append({
            "cluster_id": cluster_id,
            "n_samples": int(n_samples),
            "n_diabetes": int(n_diabetes),
            "diabetes_rate": round(diabetes_rate, 4),
            "pct_of_total": round(n_samples / len(y_train) * 100, 1),
        })

    cluster_df = pd.DataFrame(cluster_stats)
    cluster_df = cluster_df.sort_values("diabetes_rate")

    # Assign risk labels: lowest diabetes rate = Low, highest = High
    risk_mapping = {}
    sorted_clusters = cluster_df["cluster_id"].values
    risk_names = ["Low", "Medium", "High"]

    if model.n_clusters == 2:
        risk_names = ["Low", "High"]
    elif model.n_clusters > 3:
        risk_names = [f"Level_{i}" for i in range(model.n_clusters)]
        risk_names[0] = "Low"
        risk_names[-1] = "High"

    for i, cluster_id in enumerate(sorted_clusters):
        if i < len(risk_names):
            risk_mapping[int(cluster_id)] = risk_names[i]
        else:
            risk_mapping[int(cluster_id)] = f"Level_{i}"

    cluster_df["risk_group"] = cluster_df["cluster_id"].map(risk_mapping)

    print("\n   Risk Group Mapping:")
    for _, row in cluster_df.iterrows():
        print(f"   Cluster {row['cluster_id']} → {row['risk_group']:>8s}: "
              f"{row['n_samples']:>6,} samples, "
              f"diabetes rate = {row['diabetes_rate']:.1%}")

    return cluster_df, risk_mapping


def plot_pca_clusters(X_sample, labels_sample, risk_mapping):
    """PCA 2D visualization of clusters."""
    print("\n📊 5. PCA Visualization...")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_sample)

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["#4CAF50", "#FF9800", "#E53935", "#9C27B0", "#00BCD4"]

    for cluster_id in sorted(np.unique(labels_sample)):
        mask = labels_sample == cluster_id
        risk_label = risk_mapping.get(int(cluster_id), f"Cluster {cluster_id}")
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=colors[cluster_id % len(colors)],
                   label=f"{risk_label} (Cluster {cluster_id})",
                   alpha=0.4, s=10, edgecolors="none")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title("PCA 2D — Phân cụm Risk Groups", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, markerscale=3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_pca_clusters.png")
    plt.close()

    return pca


def plot_cluster_profiles(X_train, labels_all, risk_mapping):
    """Radar chart / bar chart of cluster profiles."""
    print("📊 6. Cluster Profiles...")

    available = [f for f in PROFILE_FEATURES if f in X_train.columns]
    if not available:
        # Fallback to first 12 features
        available = X_train.columns[:12].tolist()

    profiles = []
    for cluster_id in sorted(risk_mapping.keys()):
        mask = labels_all == cluster_id
        means = X_train.loc[mask, available].mean()
        means.name = f"{risk_mapping[cluster_id]} (C{cluster_id})"
        profiles.append(means)

    profile_df = pd.DataFrame(profiles)

    # Grouped bar chart
    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(available))
    width = 0.8 / len(profiles)
    colors = ["#4CAF50", "#FF9800", "#E53935", "#9C27B0", "#00BCD4"]

    for i, (idx, row) in enumerate(profile_df.iterrows()):
        offset = (i - len(profiles) / 2 + 0.5) * width
        ax.bar(x + offset, row.values, width, label=idx,
               color=colors[i % len(colors)], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(available, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Giá trị trung bình (chuẩn hóa)")
    ax.set_title("Cluster Profiles — So sánh mean features giữa các nhóm nguy cơ",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_cluster_profiles.png")
    plt.close()

    return profile_df


def plot_cluster_distribution(cluster_df):
    """Pie chart and bar chart of cluster sizes."""
    print("📊 7. Cluster Distribution Charts...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    colors = ["#4CAF50", "#FF9800", "#E53935", "#9C27B0", "#00BCD4"]
    labels = [f"{row['risk_group']}\n({row['n_samples']:,})" for _, row in cluster_df.iterrows()]
    axes[0].pie(cluster_df["n_samples"], labels=labels,
                colors=colors[:len(cluster_df)],
                autopct="%1.1f%%", startangle=90, textprops={"fontsize": 10})
    axes[0].set_title("Phân bố số lượng mẫu theo Risk Group", fontweight="bold")

    # Diabetes rate bar chart
    bars = axes[1].bar(cluster_df["risk_group"], cluster_df["diabetes_rate"] * 100,
                       color=colors[:len(cluster_df)], edgecolor="white", linewidth=1.5)
    for bar, rate in zip(bars, cluster_df["diabetes_rate"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{rate:.1%}", ha="center", va="bottom", fontweight="bold")

    axes[1].set_ylabel("Tỷ lệ Diabetes (%)")
    axes[1].set_title("Tỷ lệ Diabetes trong mỗi Risk Group", fontweight="bold")

    fig.suptitle("Risk Group Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_cluster_distribution.png")
    plt.close()


def save_model(model, risk_mapping, final_sil, cluster_df):
    """Save final clustering model and metadata."""
    print("\n💾 Saving model...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = MODEL_DIR / "clustering_model.joblib"
    joblib.dump(model, model_path)
    print(f"   Model saved to: {model_path}")

    # Save metadata
    metadata = {
        "model_type": "KMeans",
        "n_clusters": model.n_clusters,
        "silhouette_score": round(final_sil, 4),
        "risk_mapping": risk_mapping,
        "cluster_stats": cluster_df.to_dict("records"),
        "note": "Final clustering model by Tú",
    }
    meta_path = MODEL_DIR / "clustering_model.metadata.joblib"
    joblib.dump(metadata, meta_path)
    print(f"   Metadata saved to: {meta_path}")

    return metadata


def generate_report(cluster_df, risk_mapping, sil_scores, best_k, final_sil, profile_df):
    """Generate markdown clustering report."""
    print("\n📝 Generating clustering report...")

    report = f"""# Báo cáo: Phân cụm & Risk Groups (Clustering)
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Tú  
**Ngày:** {datetime.now().strftime("%d/%m/%Y")}  
**Phiên bản:** 1.0.0

---

## 1. Phương pháp

### 1.1 Thuật toán
- **K-Means Clustering** (scikit-learn)
- Đánh giá: **Elbow Method** + **Silhouette Analysis**
- Phân cụm trên toàn bộ 154 features đã chuẩn hóa

### 1.2 Chọn số cụm tối ưu

| k | Silhouette Score |
|---|-----------------|
"""
    for k, score in zip(K_RANGE, sil_scores):
        marker = " ⭐" if k == best_k else ""
        report += f"| {k} | {score:.4f}{marker} |\n"

    report += f"""
> **Kết luận:** Chọn **k = {best_k}** dựa trên Silhouette Score tối ưu.

![Elbow Method](figures/clustering/01_elbow_method.png)

![Silhouette Scores](figures/clustering/02_silhouette_scores.png)

---

## 2. Kết quả phân cụm

### 2.1 Final Model Metrics
- **Số cụm:** {best_k}
- **Silhouette Score (final):** {final_sil:.4f}
- **Model:** K-Means, n_init=20, max_iter=500

### 2.2 Risk Group Mapping

| Cluster ID | Risk Group | Số mẫu | % Tổng | Tỷ lệ Diabetes |
|-----------|------------|--------|--------|-----------------|
"""
    for _, row in cluster_df.iterrows():
        report += (f"| {row['cluster_id']} | **{row['risk_group']}** | "
                   f"{row['n_samples']:,} | {row['pct_of_total']}% | "
                   f"{row['diabetes_rate']:.1%} |\n")

    report += f"""
> **Logic gán Risk Label:** Sắp xếp các cluster theo tỷ lệ diabetes tăng dần → 
> cluster có tỷ lệ thấp nhất = Low, cao nhất = High.

![Cluster Distribution](figures/clustering/05_cluster_distribution.png)

---

## 3. Visualizations

### 3.1 PCA 2D — Phân cụm

![PCA Clusters](figures/clustering/03_pca_clusters.png)

### 3.2 Cluster Profiles

![Cluster Profiles](figures/clustering/04_cluster_profiles.png)

---

## 4. Kết luận

### 4.1 Đặc điểm các nhóm nguy cơ

"""
    for _, row in cluster_df.iterrows():
        report += f"- **{row['risk_group']} Risk (Cluster {row['cluster_id']})**: "
        report += f"{row['n_samples']:,} mẫu ({row['pct_of_total']}%), "
        report += f"tỷ lệ diabetes {row['diabetes_rate']:.1%}\n"

    report += """
### 4.2 Ứng dụng

- Risk groups được tích hợp vào API endpoint `/api/v1/cluster`
- Khi Phú xây dựng frontend, có thể hiển thị risk group bằng:
  - 🟢 Low Risk — Nguy cơ thấp
  - 🟡 Medium Risk — Nguy cơ trung bình  
  - 🔴 High Risk — Nguy cơ cao

### 4.3 Risk Mapping cho API

```python
RISK_LABELS = {
"""
    for cluster_id, label in sorted(risk_mapping.items()):
        report += f'    {cluster_id}: "{label}",\n'

    report += """}
```

---

*Báo cáo được tạo tự động bởi `scripts/clustering_analysis.py`*
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"   ✅ Report saved to: {REPORT_PATH}")


def main():
    print("=" * 60)
    print("🔬 Clustering Analysis — Phần việc của Tú")
    print("=" * 60)

    # Create output directory
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X_train, y_train, X_sample, y_sample = load_data()

    # 1. Elbow Method
    inertias = elbow_method(X_sample)

    # 2. Silhouette Analysis
    sil_scores, best_k = silhouette_analysis(X_sample)

    # 3. Train Final Model
    model, labels_all, labels_sample, final_sil = train_final_model(
        X_train, X_sample, y_sample, best_k
    )

    # 4. Analyze Risk Groups
    cluster_df, risk_mapping = analyze_risk_groups(X_train, y_train, model, labels_all)

    # 5. PCA Visualization
    plot_pca_clusters(X_sample, labels_sample, risk_mapping)

    # 6. Cluster Profiles
    profile_df = plot_cluster_profiles(X_train, labels_all, risk_mapping)

    # 7. Cluster Distribution
    plot_cluster_distribution(cluster_df)

    # 8. Save Model
    save_model(model, risk_mapping, final_sil, cluster_df)

    # 9. Generate Report
    generate_report(cluster_df, risk_mapping, sil_scores, best_k, final_sil, profile_df)

    print("\n" + "=" * 60)
    print("✅ Clustering Analysis Complete!")
    print(f"   📁 Figures: {FIGURES_DIR}")
    print(f"   📄 Report:  {REPORT_PATH}")
    print(f"   🤖 Model:   {MODEL_DIR / 'clustering_model.joblib'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
