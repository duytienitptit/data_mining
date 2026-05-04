# 5. Phân tích Dữ liệu (EDA)

> **Script**: `scripts/eda_analysis.py` | **Tác giả**: Tú | **Report**: `reports/eda_report.md`

## 5.1 Tổng quan

EDA script phân tích dữ liệu đã tiền xử lý, tạo **7 biểu đồ** và 1 báo cáo markdown tự động.

### Chạy script
```bash
python -m scripts.eda_analysis
```

### Output
- `reports/figures/eda/` — 7 charts PNG
- `reports/eda_report.md` — Báo cáo tổng hợp

---

## 5.2 Các phân tích thực hiện

### 1. Phân bố biến mục tiêu (Class Distribution)
- Dataset **không cân bằng**: 78.4% No Diabetes / 21.6% Diabetes
- Imbalance ratio **3.62:1** → cần `scale_pos_weight` khi train model
- Chart: `01_class_distribution.png`

### 2. Thống kê mô tả (Descriptive Statistics)
- Tính mean, std, min, max, quartiles cho 28 clinical features
- Xuất CSV: `descriptive_stats.csv`

### 3. Phân tích tương quan (Correlation Analysis)
- Top **30 features** tương quan với biến mục tiêu
- `d1_glucose_max` tương quan cao nhất (r = 0.3961)
- Chart: `02_correlation_with_target.png`

### 4. Correlation Heatmap
- Ma trận tương quan **top 20 features** + target
- Phát hiện multicollinearity giữa glucose features
- Chart: `03_correlation_heatmap.png`

### 5. Phân bố Features theo nhóm
- Histogram overlay so sánh Diabetes vs No Diabetes
- 16 clinical features được plot
- Chart: `04_feature_distributions.png`

### 6. Box Plots
- So sánh phân bố 12 features giữa 2 nhóm
- Diabetes có median glucose, creatinine, BMI cao hơn
- Chart: `05_boxplots_by_class.png`

### 7. Pairplot — Top 5 Features
- Scatter plot matrix cho 5 features tương quan cao nhất
- Sample 5000 mẫu cho tốc độ
- Chart: `06_pairplot_top5.png`

### 8. So sánh Mean Features
- Grouped bar chart so sánh mean giữa 2 nhóm
- Top 20 features có khác biệt lớn nhất
- Chart: `07_feature_means_comparison.png`

---

## 5.3 Insights chính

1. **Class Imbalance**: Cần xử lý khi train model
2. **Glucose features** (`d1_glucose_max`, `glucose_apache`): Tương quan mạnh nhất
3. **BMI & Weight**: Tương quan dương — phù hợp y khoa
4. **Creatinine**: Liên quan chức năng thận, tương quan với diabetes
5. **APACHE scores**: Các chỉ số ICU cũng liên quan đến diabetes
