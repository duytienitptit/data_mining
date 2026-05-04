# Báo cáo: Mô hình & Đánh giá
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Kiên  
**Ngày:** 03/05/2026  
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
| Logistic Regression | 0.7671 | 0.4746 | 0.7194 | 0.5719 | 0.8238 | 2.0 |
| Linear SVC | 0.8110 | 0.6324 | 0.3012 | 0.4081 | 0.8224 | 6.5 |
| Random Forest | 0.8097 | 0.5588 | 0.5710 | 0.5649 | 0.8293 | 8.3 |
| XGBoost ⭐ | 0.7904 | 0.5103 | 0.7606 | 0.6108 | 0.8572 | 1.8 |

> ⭐ **Best model: XGBoost**

![ROC Curves](figures/models/01_roc_curves.png)

![Metrics Comparison](figures/models/03_metrics_comparison.png)

### 2.2 Confusion Matrices

![Confusion Matrices](figures/models/02_confusion_matrices.png)

### 2.3 Classification Reports

#### Logistic Regression
```
              precision    recall  f1-score   support

 No Diabetes       0.91      0.78      0.84     20402
    Diabetes       0.47      0.72      0.57      5630

    accuracy                           0.77     26032
   macro avg       0.69      0.75      0.71     26032
weighted avg       0.82      0.77      0.78     26032
```

#### Linear SVC
```
              precision    recall  f1-score   support

 No Diabetes       0.83      0.95      0.89     20402
    Diabetes       0.63      0.30      0.41      5630

    accuracy                           0.81     26032
   macro avg       0.73      0.63      0.65     26032
weighted avg       0.79      0.81      0.78     26032
```

#### Random Forest
```
              precision    recall  f1-score   support

 No Diabetes       0.88      0.88      0.88     20402
    Diabetes       0.56      0.57      0.56      5630

    accuracy                           0.81     26032
   macro avg       0.72      0.72      0.72     26032
weighted avg       0.81      0.81      0.81     26032
```

#### XGBoost
```
              precision    recall  f1-score   support

 No Diabetes       0.92      0.80      0.86     20402
    Diabetes       0.51      0.76      0.61      5630

    accuracy                           0.79     26032
   macro avg       0.72      0.78      0.73     26032
weighted avg       0.83      0.79      0.80     26032
```

---

## 3. Cross-Validation (5-Fold)

| Mô hình | ROC-AUC (mean) | Std |
|---------|---------------|-----|
| Logistic Regression | 0.8232 | ±0.0028 |
| Linear SVC | 0.8218 | ±0.0029 |
| Random Forest | 0.8293 | ±0.0015 |
| XGBoost | 0.8563 | ±0.0022 |

![Cross Validation](figures/models/04_cross_validation.png)

---

## 4. Chọn mô hình tốt nhất

### 4.1 Tiêu chí chọn

Combined Score = 0.5 × ROC-AUC (test) + 0.3 × F1 (test) + 0.2 × ROC-AUC (CV)

| Mô hình | Test ROC-AUC | Test F1 | CV ROC-AUC | Combined Score |
|---------|-------------|---------|-----------|---------------|
| Logistic Regression | 0.8238 | 0.5719 | 0.8232 | **0.7481** |
| Linear SVC | 0.8224 | 0.4081 | 0.8218 | **0.6980** |
| Random Forest | 0.8293 | 0.5649 | 0.8293 | **0.7500** |
| XGBoost ⭐ | 0.8572 | 0.6108 | 0.8563 | **0.7831** |

### 4.2 Kết luận

**Mô hình được chọn: XGBoost**

Model đã được lưu tại `models/diabetes_model.joblib` và có thể hot-reload vào API 
bằng endpoint `POST /api/v1/model/reload`.

---

*Phần SHAP & Feature Importance xem tiếp trong section dưới (được append bởi `shap_analysis.py`)*

---


---

## 5. SHAP & Feature Importance — Giải thích mô hình

**Ngày phân tích:** 03/05/2026

### 5.1 Feature Importance (Built-in)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `d1_glucose_max` | 0.1256 |
| 2 | `d1_creatinine_min` | 0.0245 |
| 3 | `arf_apache` | 0.0244 |
| 4 | `bmi` | 0.0226 |
| 5 | `gcs_motor_apache` | 0.0195 |
| 6 | `ventilated_apache` | 0.0187 |
| 7 | `age` | 0.0184 |
| 8 | `ethnicity_Caucasian` | 0.0167 |
| 9 | `icu_id` | 0.0148 |
| 10 | `d1_glucose_min` | 0.0144 |
| 11 | `intubated_apache` | 0.0137 |
| 12 | `weight` | 0.0118 |
| 13 | `d1_hemaglobin_max` | 0.0118 |
| 14 | `apache_2_diagnosis` | 0.0108 |
| 15 | `hospital_id` | 0.0100 |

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
| 1 | `d1_glucose_max` | 1.009506 |
| 2 | `age` | 0.283180 |
| 3 | `bmi` | 0.254780 |
| 4 | `d1_glucose_min` | 0.200620 |
| 5 | `icu_id` | 0.193338 |
| 6 | `glucose_apache` | 0.157681 |
| 7 | `d1_hemaglobin_max` | 0.114344 |
| 8 | `weight` | 0.104688 |
| 9 | `d1_wbc_max` | 0.100832 |
| 10 | `hospital_id` | 0.094756 |
| 11 | `d1_creatinine_min` | 0.091972 |
| 12 | `apache_3j_diagnosis` | 0.085184 |
| 13 | `ethnicity_Caucasian` | 0.080490 |
| 14 | `pre_icu_los_days` | 0.074231 |
| 15 | `apache_2_diagnosis` | 0.067975 |
| 16 | `d1_calcium_min` | 0.067816 |
| 17 | `d1_sysbp_max` | 0.066656 |
| 18 | `d1_bun_min` | 0.062822 |
| 19 | `d1_platelets_min` | 0.058496 |
| 20 | `d1_heartrate_min` | 0.053445 |

### 5.4 SHAP Dependence Plots

Top 5 features: `d1_glucose_max`, `age`, `bmi`, `d1_glucose_min`, `icu_id`

![SHAP Dependence](figures/shap/04_shap_dependence.png)

### 5.5 SHAP Waterfall — Giải thích từng dự đoán

2 ví dụ: 1 high risk + 1 low risk, cho thấy features nào đóng góp nhiều nhất.

![SHAP Waterfall](figures/shap/05_shap_waterfall.png)

---

## 6. Trả lời câu hỏi nghiên cứu

### Câu hỏi 1: Những yếu tố nào ảnh hưởng mạnh nhất đến nguy cơ mắc tiểu đường?

Dựa trên SHAP analysis, **Top 5 features quan trọng nhất:**

1. **`d1_glucose_max`** (Mean |SHAP| = 1.009506)
2. **`age`** (Mean |SHAP| = 0.283180)
3. **`bmi`** (Mean |SHAP| = 0.254780)
4. **`d1_glucose_min`** (Mean |SHAP| = 0.200620)
5. **`icu_id`** (Mean |SHAP| = 0.193338)


### Câu hỏi 2: Mô hình nào cho kết quả tốt nhất?

→ Xem Section 4 ở trên (Model Selection).

### Câu hỏi 3: Làm thế nào để giải thích kết quả dự đoán?

- **SHAP values** cho phép giải thích từng dự đoán cụ thể
- **Waterfall plot** cho thấy từng feature đóng góp bao nhiêu vào kết quả
- Có thể tích hợp SHAP vào API để frontend hiển thị giải thích cho người dùng

---

*SHAP Analysis được tạo bởi `scripts/shap_analysis.py`*
