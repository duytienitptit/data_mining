# 🎤 Kịch bản Thuyết trình — Dự đoán nguy cơ Tiểu đường bằng Khai phá Dữ liệu

> **Thời lượng ước tính:** 25–30 phút | **Số phần:** 8 | **Ngôn ngữ demo:** Tiếng Việt

---

## PHẦN 1: GIỚI THIỆU ĐỀ TÀI (3 phút) — *Cả nhóm*

### Lời dẫn

> "Kính chào thầy/cô và các bạn. Nhóm chúng em xin trình bày đề tài **Ứng dụng Khai phá Dữ liệu dự đoán nguy cơ mắc tiểu đường**."
>
> "Tiểu đường (Diabetes Mellitus) là bệnh mãn tính phổ biến nhất thế giới — xảy ra khi cơ thể không sản xuất đủ insulin hoặc không sử dụng hiệu quả, gây tăng đường huyết kéo dài. Nếu không phát hiện sớm, bệnh dẫn đến tim mạch, suy thận, mù lòa. **Tuy nhiên giai đoạn đầu bệnh tiến triển âm thầm.**"
>
> "Do đó nhóm đề xuất ứng dụng **Data Mining + Machine Learning** để dự đoán sớm nguy cơ từ các chỉ số sức khỏe ICU."

### Mục tiêu dự án (trình bày nhanh)
1. Tiền xử lý dữ liệu y tế (KNN Imputer, chuẩn hóa, mã hóa)
2. Phân tích khám phá EDA
3. Phân cụm bệnh nhân theo nhóm nguy cơ (K-Means)
4. So sánh 4 mô hình ML → chọn tốt nhất
5. Giải thích mô hình bằng SHAP
6. Xây API + Giao diện Web + Hệ thống phản hồi Human-in-the-Loop

### 4 câu hỏi nghiên cứu
| # | Câu hỏi |
|---|---------|
| 1 | Yếu tố nào ảnh hưởng mạnh nhất đến nguy cơ tiểu đường? |
| 2 | Có thể phân nhóm bệnh nhân theo mức nguy cơ không? |
| 3 | Mô hình ML nào cho kết quả tốt nhất? |
| 4 | Làm thế nào giải thích kết quả dự đoán? |

### Phân công nhóm
| Thành viên | Vai trò |
|-----------|---------|
| Tường | Thu thập & tiền xử lý dữ liệu |
| Tú | EDA & Clustering |
| Kiên | Mô hình ML & SHAP |
| Tiến | Kiến trúc API & hệ thống |
| Phú | Frontend Web |

---

## PHẦN 2: DỮ LIỆU & TIỀN XỬ LÝ (4 phút) — *Tường*

### Lời dẫn

> "Em xin trình bày phần Dữ liệu và Tiền xử lý."

**Nguồn dữ liệu:**
> "Nhóm sử dụng **eICU Collaborative Research Database** — bộ dữ liệu bệnh nhân ICU gồm **130,157 mẫu**, **154 features**, biến mục tiêu `diabetes_mellitus` (0/1). Phân bố: 78.4% không tiểu đường, 21.6% tiểu đường — **tỷ lệ mất cân bằng 3.62:1**."

**Các nhóm features:**
> "154 features chia thành: Demographics (tuổi, BMI, cân nặng), APACHE Scores (23 chỉ số), Day 1 Vitals & Labs (chỉ số sinh tồn ngày 1), Comorbidities (bệnh kèm theo), và các biến categorical đã one-hot encoding."

### Quy trình tiền xử lý (5 bước)

**Bước 1 — Xử lý Missing Values bằng KNN Imputer:**
> "Dữ liệu y tế thường có nhiều giá trị thiếu. Thay vì dùng mean/median đơn giản, nhóm chọn **KNN Imputer**."

> [!NOTE]
> **Kiến thức: KNN Imputer**
> - Thuật toán tìm **K bệnh nhân tương tự nhất** (dựa trên khoảng cách Euclidean) với bệnh nhân có giá trị thiếu
> - Lấy **trung bình có trọng số** giá trị của K neighbors để điền vào
> - **Ưu điểm so với mean/median:** Bảo toàn được mối quan hệ giữa các features, ví dụ: bệnh nhân béo phì sẽ được điền giá trị glucose tương tự các bệnh nhân béo phì khác
> - **Nhược điểm:** Tốn thời gian tính toán trên dataset lớn (130K mẫu)

**Bước 2 — Xử lý Outliers**

**Bước 3 — Chuẩn hóa (Standardization):**
> "Sau khi xử lý missing, nhóm chuẩn hóa dữ liệu bằng **StandardScaler** — biến đổi mỗi feature về mean=0, std=1."

> [!NOTE]
> **Kiến thức: Standardization (Z-score)**
> - Công thức: `z = (x - μ) / σ`
> - **Tại sao cần?** Các features có đơn vị khác nhau (tuổi: 0–100, glucose: 0–500). Nếu không chuẩn hóa, features có giá trị lớn sẽ chi phối mô hình
> - Đặc biệt quan trọng cho KNN, SVM, K-Means

**Bước 4 — Mã hóa biến Categorical (One-hot Encoding):**
> "Biến phân loại như giới tính, dân tộc được mã hóa thành các cột nhị phân."

> [!NOTE]
> **Kiến thức: One-hot Encoding**
> - Biến `gender = {M, F}` → 2 cột: `gender_M`, `gender_F` (giá trị 0/1)
> - **Tại sao không dùng Label Encoding?** Vì sẽ tạo ra thứ tự giả (Asian=0 < Caucasian=1) khiến model hiểu sai

**Bước 5 — Chia Train/Test 80/20:**
> "Cuối cùng chia 80/20 → 104,125 train, 26,032 test. Đảm bảo tỷ lệ class giữ nguyên 3.62:1 ở cả hai tập (stratified split)."

---

## PHẦN 3: PHÂN TÍCH KHÁM PHÁ — EDA (4 phút) — *Tú*

### Lời dẫn

> "Em xin trình bày phần Phân tích Khám phá Dữ liệu — EDA."

> [!NOTE]
> **Kiến thức: EDA (Exploratory Data Analysis)**
> - Bước **bắt buộc** trước khi xây dựng model — giúp hiểu bản chất dữ liệu
> - Phát hiện patterns, anomalies, kiểm tra assumptions
> - Hỗ trợ quyết định feature selection và chọn thuật toán phù hợp

### Phân tích 1: Class Distribution
> "Dataset **không cân bằng**: 78.4% No Diabetes / 21.6% Diabetes — tỷ lệ 3.62:1. Đây là vấn đề **class imbalance** phổ biến trong y tế."

> [!NOTE]
> **Kiến thức: Class Imbalance**
> - Model có xu hướng thiên lệch về class đa số → predict tất cả là "No Diabetes" cũng đạt 78% accuracy
> - **Giải pháp:** `scale_pos_weight` (XGBoost), `class_weight="balanced"` (sklearn) — tăng trọng số cho class thiểu số
> - **Metric đánh giá:** Không dùng accuracy đơn thuần → dùng F1, ROC-AUC

### Phân tích 2: Correlation Analysis
> "`d1_glucose_max` tương quan cao nhất (r = 0.3961), tiếp theo `glucose_apache` (0.3516), `bmi` (0.1664). Glucose là yếu tố quyết định — **phù hợp y khoa**."

> [!NOTE]
> **Kiến thức: Pearson Correlation**
> - Đo mối quan hệ tuyến tính giữa 2 biến, giá trị từ -1 đến +1
> - r > 0: tương quan dương (glucose tăng → nguy cơ tiểu đường tăng)
> - r = 0.39 là tương quan trung bình-mạnh trong dữ liệu y tế

### Phân tích 3: Multicollinearity
> "Heatmap cho thấy các glucose features tương quan cao với nhau (multicollinearity). Điều này cần lưu ý khi chọn model."

### Phân tích 4: Box Plots & Distributions
> "So sánh phân bố giữa 2 nhóm cho thấy nhóm Diabetes có **median glucose, creatinine, BMI cao hơn rõ rệt** — xác nhận giá trị phân biệt của các features này."

### Insights chính
1. Glucose features quan trọng nhất
2. BMI & Weight tương quan dương — phù hợp y khoa
3. Creatinine liên quan chức năng thận → biến chứng tiểu đường
4. Class imbalance cần xử lý khi train model

---

## PHẦN 4: PHÂN CỤM — CLUSTERING (4 phút) — *Tú*

### Lời dẫn

> "Tiếp theo, em trình bày phần Phân cụm bệnh nhân theo nhóm nguy cơ."

> [!NOTE]
> **Kiến thức: K-Means Clustering**
> - Thuật toán **học không giám sát (Unsupervised Learning)** — không cần label
> - **Mục tiêu:** Chia N điểm dữ liệu thành K cụm sao cho các điểm trong cùng cụm giống nhau nhất
> - **Cách hoạt động:**
>   1. Khởi tạo K centroids ngẫu nhiên
>   2. Gán mỗi điểm vào centroid gần nhất
>   3. Cập nhật centroid = trung bình các điểm trong cụm
>   4. Lặp lại bước 2-3 cho đến khi hội tụ
> - **Ứng dụng ở đây:** Phân bệnh nhân thành nhóm Low Risk / High Risk

### Bước 1: Chọn số cụm k

**Elbow Method:**
> "Vẽ đồ thị Inertia (tổng khoảng cách bình phương trong cụm) theo k. Điểm 'khuỷu tay' là nơi giảm chậm lại → k tối ưu."

**Silhouette Analysis:**
> "Silhouette Score đo mức độ phân tách giữa các cụm. k=2 cho score cao nhất (0.0679)."

> [!NOTE]
> **Kiến thức: Silhouette Score**
> - Giá trị từ -1 đến +1
> - **Gần 1:** Điểm nằm đúng cụm, xa cụm khác
> - **Gần 0:** Điểm nằm ở ranh giới
> - **Âm:** Điểm có thể bị gán sai cụm
> - Score 0.068 tương đối thấp → cụm không tách biệt rõ ràng, nhưng vẫn có ý nghĩa phân nhóm nguy cơ

### Bước 2: Kết quả

| Cluster | Risk Group | Số mẫu | Tỷ lệ Diabetes |
|---------|-----------|--------|----------------|
| 0 | **Low** | 49,078 (47.1%) | 20.4% |
| 1 | **High** | 55,047 (52.9%) | 22.7% |

> "Logic gán label: sắp xếp clusters theo tỷ lệ diabetes tăng dần → thấp nhất = Low, cao nhất = High."

### PCA Visualization
> "Dùng PCA giảm 154 chiều xuống 2 chiều để trực quan hóa kết quả phân cụm."

> [!NOTE]
> **Kiến thức: PCA (Principal Component Analysis)**
> - Kỹ thuật **giảm chiều dữ liệu** — chiếu dữ liệu lên các trục chính giữ lại nhiều thông tin nhất
> - Ở đây: 154D → 2D để vẽ scatter plot

---

## PHẦN 5: MÔ HÌNH ML & ĐÁNH GIÁ (5 phút) — *Kiên*

### Lời dẫn

> "Em xin trình bày phần xây dựng và đánh giá mô hình Machine Learning."

### 4 mô hình được so sánh

**1. Logistic Regression:**
> [!NOTE]
> **Kiến thức:** Mô hình tuyến tính dùng hàm sigmoid biến đổi output thành xác suất (0–1). Đơn giản, nhanh, dễ giải thích. Dùng `class_weight="balanced"` để xử lý imbalance.

**2. Linear SVC (Support Vector Machine):**
> [!NOTE]
> **Kiến thức:** Tìm **siêu phẳng (hyperplane)** tối ưu phân tách 2 lớp với margin lớn nhất. Dùng `CalibratedClassifierCV` để có probability output.

**3. Random Forest:**
> [!NOTE]
> **Kiến thức:** **Ensemble method** — kết hợp 200 Decision Trees, mỗi tree train trên subset ngẫu nhiên (Bootstrap). Kết quả cuối = majority voting. Giảm overfitting so với 1 tree đơn lẻ.

**4. XGBoost (Extreme Gradient Boosting):**
> [!NOTE]
> **Kiến thức:** Cũng là ensemble nhưng theo cơ chế **Boosting** — train tuần tự, mỗi tree mới tập trung sửa lỗi của tree trước. Dùng `scale_pos_weight=3.62` để cân bằng class. Hiện là state-of-the-art cho tabular data.

### Kết quả Test Set

| Mô hình | Accuracy | F1 | ROC-AUC |
|---------|----------|-----|---------|
| Logistic Regression | 0.767 | 0.572 | 0.824 |
| Linear SVC | 0.811 | 0.408 | 0.822 |
| Random Forest | 0.810 | 0.565 | 0.829 |
| **XGBoost** ⭐ | **0.790** | **0.611** | **0.857** |

### Giải thích metrics

> [!NOTE]
> **Kiến thức: Các Metrics đánh giá**
> - **Accuracy:** Tỷ lệ đúng tổng thể — KHÔNG phù hợp khi imbalanced
> - **Precision:** Trong dự đoán Diabetes, bao nhiêu % đúng → Quan trọng để tránh **False Positive** (chẩn đoán nhầm)
> - **Recall:** Trong ca Diabetes thực tế, bao nhiêu % được phát hiện → Quan trọng để tránh **bỏ sót bệnh nhân**
> - **F1 Score:** Trung bình điều hòa Precision & Recall — cân bằng 2 yếu tố
> - **ROC-AUC:** Khả năng phân biệt 2 lớp ở mọi ngưỡng (0.5 = random, 1.0 = perfect)

### Tiêu chí chọn model
> "Sử dụng **Combined Score = 0.5×ROC-AUC + 0.3×F1 + 0.2×CV-AUC**. XGBoost đạt **0.7831** — cao nhất."

### Cross-Validation 5-Fold
> "Verify bằng 5-fold CV → XGBoost vẫn tốt nhất (ROC-AUC = 0.8563 ± 0.0022)."

> [!NOTE]
> **Kiến thức: K-Fold Cross-Validation**
> - Chia training set thành K phần, luân phiên dùng 1 phần để validate, K-1 phần để train
> - Đánh giá **robust** hơn — tránh kết quả phụ thuộc vào 1 lần chia train/test duy nhất

---

## PHẦN 6: SHAP — GIẢI THÍCH MÔ HÌNH (3 phút) — *Kiên*

### Lời dẫn

> "Tiếp theo em trình bày cách giải thích tại sao model đưa ra dự đoán cụ thể."

> [!NOTE]
> **Kiến thức: SHAP (SHapley Additive exPlanations)**
> - Dựa trên **Shapley Values** từ lý thuyết trò chơi (Game Theory)
> - **Ý tưởng:** Mỗi feature = 1 "người chơi", SHAP value = "đóng góp" của feature đó vào kết quả dự đoán
> - SHAP > 0: Feature đẩy dự đoán về phía Diabetes
> - SHAP < 0: Feature đẩy dự đoán về phía No Diabetes
> - **Tại sao quan trọng?** Trong y tế, bác sĩ cần biết **TẠI SAO** model dự đoán — không chỉ kết quả

### Top 5 Features theo SHAP

| Rank | Feature | Mean |SHAP| | Ý nghĩa y khoa |
|------|---------|-------------|----------------|
| 1 | `d1_glucose_max` | 1.0095 | Đường huyết cao → nguy cơ tiểu đường |
| 2 | `age` | 0.2832 | Tuổi cao → nguy cơ tăng |
| 3 | `bmi` | 0.2548 | Béo phì → kháng insulin |
| 4 | `d1_glucose_min` | 0.2006 | Glucose thấp bất thường cũng nguy hiểm |
| 5 | `icu_id` | 0.1933 | Đơn vị ICU ảnh hưởng đến chất lượng dữ liệu |

### Các loại SHAP Chart

**Beeswarm Plot:** Mỗi điểm = 1 bệnh nhân, trục X = SHAP value, màu đỏ = giá trị feature cao.
> "Nhìn vào plot thấy rõ: `d1_glucose_max` cao (đỏ) → SHAP dương lớn → predict Diabetes."

**Waterfall Plot:** Giải thích **1 ca bệnh cụ thể**.
> "Ví dụ: Bệnh nhân A có glucose_max=300, BMI=35 → SHAP cho thấy 2 features này đóng góp +2.5 vào log-odds, đẩy xác suất lên 0.92 → predict Diabetes."

---

## PHẦN 7: HỆ THỐNG & DEMO (5 phút) — *Tiến + Phú*

### Kiến trúc (Tiến)

> "Hệ thống theo kiến trúc **Client-Server 3 tầng**: Frontend → API → ML Models."

| Tầng | Công nghệ | Vai trò |
|------|----------|---------|
| Frontend | HTML/CSS/JS (Glassmorphism) | Nhập dữ liệu, hiển thị kết quả, thu thập phản hồi |
| Backend | FastAPI + Uvicorn | Xử lý request, preprocessing, gọi model |
| ML Models | XGBoost + K-Means (.joblib) | Predict + Clustering |
| Preprocessing | Direct Mapping Service | Chuyển đổi raw input → 154 z-scored features |

> [!NOTE]
> **Kiến thức: FastAPI**
> - Framework Python hiện đại, hiệu năng cao (tương đương Go/Node.js)
> - Auto-generate **Swagger documentation**
> - Type-safe với **Pydantic** validation
> - Async support cho concurrent requests

**Design Patterns sử dụng:**
- **Singleton Pattern:** ModelService khởi tạo 1 lần duy nhất
- **Lifespan Pattern:** Load model khi startup, cleanup khi shutdown
- **Router Pattern:** Endpoints modular (predict, cluster, health)
- **Direct Mapping Pattern:** Chuyển đổi raw input → z-scored features không qua pipeline trung gian

> [!NOTE]
> **Kiến thức: Preprocessing — Direct Mapping**
> - Model XGBoost được train trên dữ liệu đã **z-score normalize** (154 features)
> - Service chuyển đổi trực tiếp raw values (glucose=95, age=30...) sang z-score bằng công thức `z = (raw - μ) / σ`
> - Các giá trị μ, σ được calibrate từ phân bố training data (WiDS 2021 ICU dataset)
> - Features không được nhập → gán z=0.0 (= giá trị trung bình training) — tương đương **mean imputation**
> - Categorical features → One-hot z-values ánh xạ trực tiếp từ training data

### API Endpoints chính
| Endpoint | Chức năng |
|----------|----------|
| `POST /api/v1/predict` | Dự đoán 1 bệnh nhân |
| `POST /api/v1/predict/batch` | Dự đoán hàng loạt (max 1000) |
| `POST /api/v1/cluster` | Phân nhóm nguy cơ |
| `POST /api/v1/feedback` | Thu thập phản hồi Human-in-the-Loop |
| `POST /api/v1/model/reload` | Hot-reload model |

### Demo Frontend (Phú)
> "Em xin demo giao diện web. **Toàn bộ giao diện tiếng Việt** để phù hợp với người dùng Việt Nam. Người dùng nhập thông tin sức khỏe → hệ thống trả về xác suất mắc tiểu đường và nhóm nguy cơ."

**Luồng demo (dùng Quick Test Cases):**

> 🟢 **Case 1 — Người khỏe mạnh** (30 tuổi, BMI 22, Glucose 95):
> → Kết quả: **~2% — Không tiểu đường — Nguy cơ Thấp** ✅

> 🟡 **Case 2 — Nguy cơ trung bình** (55 tuổi, BMI 28, Glucose 160):
> → Kết quả: **~47% — Nguy cơ Trung bình** ⚠️

> 🔴 **Case 3 — Nguy cơ cao** (65 tuổi, BMI 35, Glucose 320):
> → Kết quả: **~86% — Tiểu đường — Nguy cơ Cao** 🚨

> 🔄 **Case 4 — Trường hợp đặc biệt** (25 tuổi, BMI 18, Glucose 350):
> → Kết quả: **~83% — Tiểu đường — Nguy cơ Cao** — "Cho thấy glucose là yếu tố quyết định, ngay cả với người trẻ BMI thấp"

### Tính năng Human-in-the-Loop (Phú)
> "Sau mỗi dự đoán, người dùng có thể đánh giá kết quả: **👍 Chính xác** hoặc **👎 Không chính xác**. Nếu không chính xác, có thể gửi comment và kết quả thực tế (Ground Truth). Dữ liệu phản hồi phục vụ cho việc cải thiện mô hình trong tương lai."

> [!NOTE]
> **Kiến thức: Human-in-the-Loop**
> - Mô hình ML không hoàn hảo → cần **vòng phản hồi** từ chuyên gia/người dùng
> - Dữ liệu phản hồi giúp: (1) Đánh giá hiệu quả thực tế, (2) Phát hiện drift, (3) Retrain model
> - Đây là best practice trong **MLOps** — triển khai ML trong production

---

## PHẦN 8: KẾT LUẬN & Q&A (3 phút) — *Cả nhóm*

### Tổng kết kết quả

| Hạng mục | Kết quả |
|----------|---------|
| Model tốt nhất | XGBoost (ROC-AUC = 0.857, F1 = 0.611) |
| Clustering | K-Means k=2 → Low/High Risk |
| Top feature | `d1_glucose_max` — phù hợp y khoa |
| Hệ thống | FastAPI + Web Frontend hoàn chỉnh |

### Trả lời 4 câu hỏi nghiên cứu

> **Q1:** Glucose (d1_glucose_max) ảnh hưởng mạnh nhất — SHAP value gấp 3.5 lần feature thứ 2.
>
> **Q2:** K-Means phân được 2 nhóm Low/High Risk với tỷ lệ diabetes khác biệt có ý nghĩa.
>
> **Q3:** XGBoost tốt nhất — Combined Score 0.7831.
>
> **Q4:** SHAP waterfall giải thích từng prediction — hỗ trợ bác sĩ hiểu nguyên nhân.

### Hạn chế & Hướng phát triển

**Hạn chế:**
- Silhouette Score thấp (0.068) → cụm chưa tách biệt rõ
- Raw data gốc đã bị tiền xử lý trước khi lưu → preprocessing phải reverse-engineer từ z-scored data
- Dataset chỉ từ ICU → có thể không đại diện dân số chung
- Hệ thống feedback chưa có pipeline retraining tự động

**Hướng phát triển:**
- Xây pipeline retraining tự động từ dữ liệu phản hồi Human-in-the-Loop
- Thêm SHAP explanation vào API response (giải thích từng prediction)
- Thu thập thêm dữ liệu ngoài ICU để mở rộng phạm vi ứng dụng
- Deploy lên cloud (AWS/GCP) cho sử dụng thực tế
- Tích hợp database (PostgreSQL) để lưu trữ feedback và lịch sử dự đoán

> "Nhóm xin kết thúc phần trình bày. Kính mời thầy/cô và các bạn đặt câu hỏi. Xin cảm ơn!"

---

## PHỤ LỤC: CÂU HỎI DỰ ĐOÁN & GỢI Ý TRẢ LỜI

### Q: Tại sao chọn XGBoost mà không dùng Deep Learning?
> XGBoost là state-of-the-art cho **tabular data**. Deep Learning (Neural Networks) thường tốt hơn cho ảnh, text, chuỗi thời gian. Với dữ liệu bảng 154 features, XGBoost cho hiệu suất tương đương hoặc tốt hơn DL, đồng thời nhanh hơn và dễ giải thích hơn (SHAP).

### Q: Silhouette Score 0.068 rất thấp, clustering có ý nghĩa không?
> Đúng là score thấp cho thấy ranh giới cụm không rõ ràng. Tuy nhiên mục tiêu không phải tạo cụm hoàn hảo, mà là **phân nhóm nguy cơ** — và tỷ lệ diabetes giữa 2 cụm khác biệt (20.4% vs 22.7%), cho thấy phân cụm vẫn có ý nghĩa lâm sàng.

### Q: Tại sao Recall quan trọng hơn Precision trong y tế?
> Trong y tế, **bỏ sót bệnh nhân (False Negative) nguy hiểm hơn chẩn đoán nhầm (False Positive)**. XGBoost có Recall = 0.76, nghĩa là phát hiện được 76% ca tiểu đường thực tế — cao nhất trong 4 model.

### Q: KNN Imputer chọn K bao nhiêu?
> Thường dùng K=5 (mặc định sklearn). K nhỏ → nhạy với noise; K lớn → mất đặc trưng cục bộ. K=5 là cân bằng tốt cho dataset lớn.

### Q: Tại sao không dùng SMOTE?
> Với dataset 130K mẫu và class minority 28K mẫu, `scale_pos_weight` (reweighting) hiệu quả hơn SMOTE (oversampling). SMOTE tạo mẫu synthetic có thể gây overfitting, và tăng đáng kể thời gian train trên dataset lớn.

### Q: Preprocessing pipeline hoạt động thế nào? Model được train ở đâu?
> Model XGBoost được train trên dữ liệu đã qua **StandardScaler z-score** và **One-hot Encoding** (tổng cộng 154 features). Khi deploy, PreprocessingService chuyển đổi **trực tiếp** raw input (tuổi, glucose...) sang z-scores bằng công thức `z = (raw - μ) / σ`, với μ và σ được calibrate từ phân bố training data. Các giá trị không được nhập → z=0.0 (= training mean) — tương đương mean imputation. **Model được train local** bằng script Python trên máy tính cá nhân, không dùng nền tảng thứ 3.

### Q: Human-in-the-Loop hoạt động thế nào?
> Sau mỗi dự đoán, người dùng có thể đánh giá bằng nút 👍/👎. Nếu đánh giá sai, hệ thống ghi lại: (1) dữ liệu input, (2) kết quả model, (3) kết quả thực tế (Ground Truth), (4) comment. Dữ liệu này sẽ được dùng để **retrain** model theo định kỳ, giúp cải thiện độ chính xác theo thời gian. Đây là mô hình **MLOps** chuẩn trong production.

### Q: Tại sao nhóm nguy cơ được xác định bằng probability thay vì clustering?
> Ban đầu hệ thống dùng K-Means clustering để phân nhóm nguy cơ, nhưng kết quả **không nhất quán** với probability (VD: 78% mắc bệnh nhưng nhóm "Thấp"). Nguyên nhân: K-Means phân cụm theo 154 features tổng hợp, không phản ánh trực tiếp nguy cơ tiểu đường. Nhóm đã chuyển sang dùng **probability-based risk**: <30% = Thấp, 30-60% = Trung bình, ≥60% = Cao — đảm bảo nhất quán và dễ giải thích cho bác sĩ.
