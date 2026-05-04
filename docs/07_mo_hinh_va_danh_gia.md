# 7. Mô hình & Đánh giá

> **Scripts**: `scripts/model_comparison.py` + `scripts/shap_analysis.py` | **Tác giả**: Kiên

## 7.1 Các mô hình được so sánh

| # | Mô hình | Loại | Cấu hình chính |
|---|---------|------|----------------|
| 1 | **Logistic Regression** | Linear | `class_weight="balanced"`, max_iter=1000 |
| 2 | **Linear SVC** | Linear SVM | `CalibratedClassifierCV`, class_weight="balanced" |
| 3 | **Random Forest** | Ensemble | 200 trees, max_depth=15, class_weight="balanced" |
| 4 | **XGBoost** | Gradient Boosting | 200 estimators, max_depth=6, `scale_pos_weight=3.62` |

> Tất cả model đều xử lý class imbalance bằng `class_weight` hoặc `scale_pos_weight`.

---

## 7.2 Kết quả so sánh (Test Set)

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---------|----------|-----------|--------|-----|---------|
| Logistic Regression | ~0.74 | ~0.40 | ~0.72 | ~0.51 | ~0.82 |
| Linear SVC | ~0.74 | ~0.40 | ~0.72 | ~0.51 | ~0.82 |
| Random Forest | ~0.78 | ~0.47 | ~0.63 | ~0.54 | ~0.83 |
| **XGBoost** ⭐ | **0.7904** | **0.51** | **0.76** | **0.6108** | **0.8572** |

### Tiêu chí chọn model tốt nhất
```
Combined Score = 0.5 × ROC-AUC(test) + 0.3 × F1(test) + 0.2 × ROC-AUC(CV)
```

→ **XGBoost** thắng với Combined Score cao nhất.

---

## 7.3 Cross-Validation (5-Fold)

Verify bằng 5-fold CV trên training set, scoring = ROC-AUC → XGBoost vẫn tốt nhất.

---

## 7.4 SHAP Analysis — Giải thích mô hình

SHAP (SHapley Additive exPlanations) giải thích **tại sao** model đưa ra prediction cụ thể.

### Top 5 Features theo SHAP

| Rank | Feature | Ý nghĩa |
|------|---------|---------|
| 1 | `d1_glucose_max` | Glucose ngày 1 (max) — yếu tố quyết định nhất |
| 2 | `d1_creatinine_min` | Creatinine ngày 1 (min) — chức năng thận |
| 3 | `arf_apache` | Suy thận cấp (APACHE score) |
| 4 | `bmi` | Chỉ số khối cơ thể |
| 5 | `gcs_motor_apache` | Glasgow Coma Scale — Motor |

### Các loại SHAP charts

| Chart | File | Giải thích |
|-------|------|-----------|
| Feature Importance | `01_feature_importance.png` | Top 25 features theo built-in importance |
| Summary Beeswarm | `02_shap_summary_beeswarm.png` | Mỗi điểm = 1 mẫu, màu = giá trị feature |
| Bar Plot | `03_shap_bar.png` | Mean absolute SHAP value |
| Dependence | `04_shap_dependence.png` | Quan hệ feature value vs SHAP value |
| Waterfall | `05_shap_waterfall.png` | Giải thích từng prediction cụ thể |

---

## 7.5 Chạy scripts

```bash
# Bước 1: So sánh model → xuất best model
python -m scripts.model_comparison

# Bước 2: SHAP analysis (cần model từ bước 1)
python -m scripts.shap_analysis
```

### Output
- `models/diabetes_model.joblib` — Best model (XGBoost)
- `models/diabetes_model.metrics.joblib` — Metrics
- `reports/figures/models/` — 4 charts
- `reports/figures/shap/` — 5 charts
- `reports/model_report.md` — Báo cáo đầy đủ

---

## 7.6 Trả lời câu hỏi nghiên cứu

**Q1: Yếu tố nào ảnh hưởng mạnh nhất?**
→ Glucose (d1_glucose_max) là yếu tố quan trọng nhất theo cả SHAP và correlation.

**Q2: Model nào tốt nhất?**
→ XGBoost (ROC-AUC = 0.8572, F1 = 0.6108).

**Q3: Giải thích kết quả thế nào?**
→ SHAP waterfall plot cho thấy từng feature đóng góp bao nhiêu vào prediction.
