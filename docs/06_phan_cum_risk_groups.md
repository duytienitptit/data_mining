# 6. Phân cụm & Risk Groups (Clustering)

> **Script**: `scripts/clustering_analysis.py` | **Tác giả**: Tú | **Report**: `reports/clustering_report.md`

## 6.1 Mục tiêu

Phân nhóm bệnh nhân thành các **nhóm nguy cơ** (risk groups) dựa trên dữ liệu sức khỏe, sử dụng thuật toán **K-Means Clustering**.

### Chạy script
```bash
python -m scripts.clustering_analysis
```

### Output
- `models/clustering_model.joblib` — Model K-Means
- `models/clustering_model.metadata.joblib` — Metadata (risk mapping, silhouette score)
- `reports/figures/clustering/` — 5 charts
- `reports/clustering_report.md` — Báo cáo

---

## 6.2 Phương pháp

### Bước 1: Chọn số cụm (k)
Sử dụng 2 phương pháp đánh giá:

**Elbow Method**: Vẽ đồ thị Inertia (SSE) theo k → tìm "khuỷu tay"

**Silhouette Analysis**: Tính Silhouette Score cho k = 2→10

| k | Silhouette Score |
|---|-----------------|
| **2** | **0.0679 ⭐** |
| 3 | 0.0534 |
| 4 | 0.0294 |
| 5 | 0.0317 |

→ **k = 2** cho Silhouette Score cao nhất

### Bước 2: Train Final Model
- K-Means với k=2, `n_init=20`, `max_iter=500`
- Fit trên toàn bộ training set (104,125 mẫu)
- Final Silhouette Score: **0.0687**

### Bước 3: Gán Risk Labels
Logic: Sắp xếp clusters theo tỷ lệ diabetes tăng dần → cluster thấp nhất = Low, cao nhất = High

---

## 6.3 Kết quả

| Cluster | Risk Group | Số mẫu | % Tổng | Tỷ lệ Diabetes |
|---------|-----------|--------|--------|----------------|
| 0 | **Low** | 49,078 | 47.1% | 20.4% |
| 1 | **High** | 55,047 | 52.9% | 22.7% |

### Risk Mapping trong code
```python
# api/core/config.py
RISK_LABELS = {
    0: "Low",
    1: "High",
}
```

---

## 6.4 Visualizations

| Chart | File | Nội dung |
|-------|------|---------|
| Elbow Method | `01_elbow_method.png` | Inertia vs k |
| Silhouette Scores | `02_silhouette_scores.png` | Score vs k |
| PCA 2D Clusters | `03_pca_clusters.png` | Scatter plot 2 clusters |
| Cluster Profiles | `04_cluster_profiles.png` | Mean features so sánh |
| Distribution | `05_cluster_distribution.png` | Pie chart + diabetes rate |

## 6.5 Tích hợp với API

Cluster model được load tự động khi API khởi động. Endpoint:
- `POST /api/v1/cluster` — Phân nhóm 1 mẫu
- Fallback: Nếu model không tải được, dùng probability-based mapping
