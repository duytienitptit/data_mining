# Báo cáo: Phân tích Khám phá Dữ liệu (EDA)
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Tú  
**Ngày:** 03/05/2026  
**Phiên bản:** 1.0.0

---

## 1. Tổng quan dữ liệu

| Thông tin | Giá trị |
|-----------|---------|
| Tổng số mẫu | 130,157 |
| Số features | 154 |
| Dữ liệu | Đã tiền xử lý (chuẩn hóa, mã hóa) |
| Nguồn | eICU Collaborative Research Database |

### 1.1 Phân bố biến mục tiêu

| Nhóm | Số lượng | Tỷ lệ |
|------|----------|--------|
| No Diabetes (0) | 102,006 | 78.4% |
| Diabetes (1) | 28,151 | 21.6% |
| **Imbalance Ratio** | **3.62:1** | |

> ⚠️ **Nhận xét:** Dataset có class imbalance đáng kể (tỷ lệ 3.62:1). 
> Cần sử dụng các kỹ thuật xử lý imbalance khi train model (scale_pos_weight, SMOTE, v.v.)

![Class Distribution](figures/eda/01_class_distribution.png)

---

## 2. Phân tích tương quan

### 2.1 Top Features tương quan dương với Diabetes

| Feature | Correlation |
|---------|-------------|
| `d1_glucose_max` | 0.3961 |
| `glucose_apache` | 0.3516 |
| `h1_glucose_max` | 0.3187 |
| `h1_glucose_min` | 0.3086 |
| `bmi` | 0.1664 |
| `weight` | 0.1532 |
| `d1_bun_max` | 0.1441 |
| `bun_apache` | 0.1406 |
| `d1_bun_min` | 0.1346 |
| `d1_glucose_min` | 0.1312 |
| `d1_creatinine_max` | 0.1243 |
| `d1_creatinine_min` | 0.1219 |
| `creatinine_apache` | 0.1194 |
| `arf_apache` | 0.1085 |
| `d1_potassium_max` | 0.0969 |

### 2.2 Top Features tương quan âm với Diabetes

| Feature | Correlation |
|---------|-------------|
| `d1_hemaglobin_max` | -0.0738 |
| `d1_arterial_ph_min` | -0.0680 |
| `d1_hematocrit_max` | -0.0637 |
| `d1_hemaglobin_min` | -0.0600 |
| `h1_diasbp_min` | -0.0598 |
| `h1_diasbp_noninvasive_min` | -0.0573 |
| `d1_arterial_ph_max` | -0.0534 |
| `d1_hematocrit_min` | -0.0517 |
| `d1_sodium_min` | -0.0513 |
| `d1_diasbp_min` | -0.0500 |
| `d1_hco3_min` | -0.0496 |
| `hematocrit_apache` | -0.0495 |
| `d1_diasbp_noninvasive_min` | -0.0489 |
| `ethnicity_Caucasian` | -0.0477 |
| `sodium_apache` | -0.0436 |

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

5 features có tương quan cao nhất: `d1_glucose_max`, `glucose_apache`, `h1_glucose_max`, `h1_glucose_min`, `bmi`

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
