# Báo cáo: Phân cụm & Risk Groups (Clustering)
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Tú  
**Ngày:** 03/05/2026  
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
| 2 | 0.0679 ⭐ |
| 3 | 0.0534 |
| 4 | 0.0294 |
| 5 | 0.0317 |
| 6 | 0.0312 |
| 7 | 0.0317 |
| 8 | 0.0357 |
| 9 | 0.0277 |
| 10 | 0.0287 |

> **Kết luận:** Chọn **k = 2** dựa trên Silhouette Score tối ưu.

![Elbow Method](figures/clustering/01_elbow_method.png)

![Silhouette Scores](figures/clustering/02_silhouette_scores.png)

---

## 2. Kết quả phân cụm

### 2.1 Final Model Metrics
- **Số cụm:** 2
- **Silhouette Score (final):** 0.0687
- **Model:** K-Means, n_init=20, max_iter=500

### 2.2 Risk Group Mapping

| Cluster ID | Risk Group | Số mẫu | % Tổng | Tỷ lệ Diabetes |
|-----------|------------|--------|--------|-----------------|
| 0 | **Low** | 49,078 | 47.1% | 20.4% |
| 1 | **High** | 55,047 | 52.9% | 22.7% |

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

- **Low Risk (Cluster 0)**: 49,078 mẫu (47.1%), tỷ lệ diabetes 20.4%
- **High Risk (Cluster 1)**: 55,047 mẫu (52.9%), tỷ lệ diabetes 22.7%

### 4.2 Ứng dụng

- Risk groups được tích hợp vào API endpoint `/api/v1/cluster`
- Khi Phú xây dựng frontend, có thể hiển thị risk group bằng:
  - 🟢 Low Risk — Nguy cơ thấp
  - 🟡 Medium Risk — Nguy cơ trung bình  
  - 🔴 High Risk — Nguy cơ cao

### 4.3 Risk Mapping cho API

```python
RISK_LABELS = {
    0: "Low",
    1: "High",
}
```

---

*Báo cáo được tạo tự động bởi `scripts/clustering_analysis.py`*
