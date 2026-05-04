# 4. Dữ liệu & Tiền xử lý

## 4.1 Nguồn dữ liệu

- **Database**: eICU Collaborative Research Database
- **Bối cảnh**: Dữ liệu bệnh nhân ICU (Intensive Care Unit)
- **Biến mục tiêu**: `diabetes_mellitus` (0 / 1)

## 4.2 Thống kê dataset

| Thông tin | Train | Test | Tổng |
|-----------|-------|------|------|
| Số mẫu | 104,125 | 26,032 | 130,157 |
| Số features | 154 | 154 | 154 |
| No Diabetes (0) | ~81,600 | ~20,400 | 102,006 (78.4%) |
| Diabetes (1) | ~22,500 | ~5,600 | 28,151 (21.6%) |
| Imbalance ratio | 3.62:1 | 3.62:1 | 3.62:1 |

## 4.3 Các nhóm Features (154 tổng cộng)

| Nhóm | Số lượng | Ví dụ |
|------|----------|-------|
| Hospital & Demographics | 9 | `age`, `bmi`, `weight`, `height`, `hospital_id` |
| APACHE Scores | 23 | `glucose_apache`, `creatinine_apache`, `gcs_motor_apache` |
| Day 1 Vitals | 20 | `d1_heartrate_max`, `d1_sysbp_max`, `d1_temp_max` |
| Hour 1 Vitals | 20 | `h1_heartrate_max`, `h1_sysbp_max` |
| Day 1 Labs | 32 | `d1_glucose_max`, `d1_creatinine_max`, `d1_bun_max` |
| Hour 1 Labs | 4 | `h1_glucose_max`, `h1_glucose_min` |
| Arterial Blood Gas | 6 | `d1_arterial_ph_max`, `d1_arterial_po2_max` |
| Comorbidities | 7 | `aids`, `cirrhosis`, `hepatic_failure` |
| Ethnicity (one-hot) | 6 | `ethnicity_Caucasian`, `ethnicity_Asian` |
| Gender (one-hot) | 2 | `gender_M`, `gender_Unknown` |
| Hospital Source (one-hot) | 15 | `hospital_admit_source_Emergency Department` |
| ICU Source (one-hot) | 5 | `icu_admit_source_Floor` |
| ICU Stay/Type (one-hot) | 9 | `icu_type_MICU`, `icu_stay_type_readmit` |

## 4.4 Quy trình tiền xử lý (Tường)

```
Raw Data (từ eICU)
    │
    ├── 1. Xử lý missing values → KNN Imputer
    ├── 2. Xử lý outliers
    ├── 3. Chuẩn hóa (Standardization)
    ├── 4. Mã hóa biến categorical → One-hot Encoding
    └── 5. Chia train/test (80/20) → Data/X_train.csv, X_test.csv, ...
```

> Dữ liệu trong `Data/` đã được tiền xử lý hoàn chỉnh (chuẩn hóa, mã hóa). Các scripts EDA/Model chỉ cần đọc trực tiếp, không cần xử lý thêm.
>
> ⚠️ **LƯU Ý QUAN TRỌNG:** Hiện tại nhóm chưa lưu lại các bộ chuyển đổi (Scaler, KNN Imputer) thành file `.joblib`. Điều này dẫn đến khó khăn khi ứng dụng thực tế trên Web (API phải tự mô phỏng chuẩn hóa Dummy Pipeline). Tường cần xây dựng `sklearn.pipeline.Pipeline` và xuất file `preprocessor.joblib` để ghép vào Backend.
## 4.5 Top 5 Features quan trọng nhất

| Rank | Feature | Tương quan | SHAP |
|------|---------|-----------|------|
| 1 | `d1_glucose_max` | 0.3961 | Top 1 |
| 2 | `glucose_apache` | 0.3516 | Top 2 |
| 3 | `h1_glucose_max` | 0.3187 | Top 3 |
| 4 | `h1_glucose_min` | 0.3086 | Top 4 |
| 5 | `bmi` | 0.1664 | Top 5 |

> Glucose là yếu tố ảnh hưởng lớn nhất — phù hợp với kiến thức y khoa.
