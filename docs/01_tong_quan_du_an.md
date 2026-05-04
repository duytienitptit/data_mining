# 1. Tổng quan Dự án

## 1.1 Bối cảnh

Tiểu đường (Diabetes Mellitus) là một trong những bệnh mãn tính phổ biến nhất trên thế giới. Bệnh xảy ra khi cơ thể không sản xuất đủ insulin hoặc không sử dụng insulin hiệu quả, dẫn đến tăng đường huyết kéo dài.

Nếu không được phát hiện kịp thời, tiểu đường gây ra nhiều biến chứng nghiêm trọng: bệnh tim mạch, suy thận, tổn thương thần kinh, mù lòa. Tuy nhiên, trong giai đoạn đầu bệnh thường tiến triển âm thầm.

→ **Dự án này** ứng dụng **khai phá dữ liệu (Data Mining)** và **học máy (Machine Learning)** để dự đoán sớm nguy cơ mắc tiểu đường dựa trên các chỉ số sức khỏe từ dữ liệu ICU.

---

## 1.2 Mục tiêu

Xây dựng một hệ thống phân tích dữ liệu y tế hoàn chỉnh, bao gồm:

1. **Tiền xử lý dữ liệu** — Xử lý dữ liệu thiếu (KNN Imputer), chuẩn hóa, mã hóa, chia train/test
2. **EDA (Exploratory Data Analysis)** — Phân tích khám phá để hiểu dữ liệu
3. **Phân cụm (Clustering)** — Phân nhóm bệnh nhân theo mức nguy cơ (Low/High)
4. **Xây dựng mô hình ML** — So sánh 4 thuật toán: Logistic Regression, SVM, Random Forest, XGBoost
5. **Giải thích mô hình** — Sử dụng SHAP để giải thích từng dự đoán
6. **API phục vụ dự đoán** — FastAPI server cho phép gọi model qua HTTP
7. **Giao diện web** — Frontend nhập dữ liệu và hiển thị kết quả (phần của Phú)

---

## 1.3 Câu hỏi nghiên cứu

| # | Câu hỏi | Trả lời bởi |
|---|---------|-------------|
| 1 | Những yếu tố nào ảnh hưởng mạnh nhất đến nguy cơ tiểu đường? | SHAP Analysis (Kiên) |
| 2 | Có thể phân nhóm bệnh nhân theo mức nguy cơ không? | K-Means Clustering (Tú) |
| 3 | Mô hình ML nào cho kết quả tốt nhất? | Model Comparison (Kiên) |
| 4 | Làm thế nào giải thích kết quả dự đoán? | SHAP Waterfall (Kiên) |

---

## 1.4 Thành viên nhóm & Phân công

| Thành viên | Vai trò | Phần việc chính |
|-----------|---------|----------------|
| **Tiến** | Kiến trúc hệ thống | Thiết kế & xây dựng API FastAPI, Docker, kiến trúc tổng thể |
| **Tường** | Tiền xử lý dữ liệu | Thu thập dataset, KNN Imputer, chuẩn hóa, mã hóa, chia train/test |
| **Tú** | EDA & Clustering | Phân tích khám phá dữ liệu, K-Means clustering, risk groups |
| **Kiên** | Mô hình ML | So sánh 4 model, SHAP analysis, feature importance |
| **Phú** | Giao diện web | Frontend web nhập dữ liệu, hiển thị kết quả, kết nối API |

### Quy trình làm việc

```
Tường (Dữ liệu)
    ↓  Xuất Data/ (X_train, X_test, y_train, y_test)
Tú (EDA + Clustering)  &  Kiên (Models + SHAP)
    ↓  Xuất models/ + reports/
Tiến (API FastAPI)
    ↓  Xuất api/ chạy trên port 8000
Phú (Frontend Web)
    ↓  Gọi API hiển thị kết quả
```

---

## 1.5 Dataset

- **Nguồn**: eICU Collaborative Research Database (dữ liệu ICU)
- **Tổng mẫu**: 130,157 bệnh nhân
- **Số features**: 154 (đã tiền xử lý)
- **Biến mục tiêu**: `diabetes_mellitus` (0 = Không tiểu đường, 1 = Tiểu đường)
- **Class distribution**: 78.4% No Diabetes / 21.6% Diabetes (imbalance ratio 3.62:1)

---

## 1.6 Kết quả chính

| Hạng mục | Kết quả |
|----------|---------|
| **Model tốt nhất** | XGBoost (ROC-AUC = 0.8572, F1 = 0.6108) |
| **Clustering** | K-Means k=2 → Low Risk / High Risk |
| **Top feature** | `d1_glucose_max` (Glucose ngày 1 - max) |
| **API** | FastAPI trên port 8000, hỗ trợ predict đơn lẻ & batch |
| **Frontend** | Giao diện Web Vanilla HTML/CSS/JS (Glassmorphism), hiển thị xác suất & mức độ rủi ro trực quan |
