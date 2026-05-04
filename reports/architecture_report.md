# Báo cáo: Kiến trúc hệ thống & Triển khai
## Hệ thống dự đoán nguy cơ tiểu đường

**Tác giả:** Tiến  
**Ngày:** 01/05/2026  
**Phiên bản:** 1.0.0

---

## 1. Tổng quan kiến trúc

### 1.1 Mô tả hệ thống

Hệ thống dự đoán nguy cơ tiểu đường được xây dựng theo kiến trúc **Client-Server**, trong đó:

- **Frontend** (Phú): Giao diện web cho phép người dùng nhập dữ liệu sức khỏe và xem kết quả dự đoán
- **Backend API** (Tiến): Server FastAPI phục vụ các mô hình Machine Learning
- **ML Models** (Kiên & Tú): Mô hình dự đoán và phân cụm được train offline

### 1.2 Sơ đồ kiến trúc

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Phú)                           │
│                     Web UI (HTML/CSS/JS)                         │
│                                                                 │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │ Form nhập    │  │ Kết quả dự đoán  │  │ Risk Group        │  │
│  │ dữ liệu     │  │ + probability    │  │ visualization     │  │
│  └──────┬───────┘  └────────▲─────────┘  └────────▲──────────┘  │
│         │                   │                     │             │
└─────────┼───────────────────┼─────────────────────┼─────────────┘
          │ HTTP POST         │ JSON Response       │
          ▼                   │                     │
┌─────────────────────────────────────────────────────────────────┐
│                    BACKEND API (Tiến)                            │
│                   FastAPI Server :8000                           │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                    CORS Middleware                         │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────┐   │
│  │ /predict    │  │ /cluster    │  │ /health & /model     │   │
│  │ Router      │  │ Router      │  │ Router               │   │
│  └──────┬──────┘  └──────┬──────┘  └──────────────────────┘   │
│         │                │                                      │
│  ┌──────▼──────┐  ┌──────▼──────┐                              │
│  │ Model       │  │ Cluster     │                              │
│  │ Service     │  │ Service     │                              │
│  └──────┬──────┘  └──────┬──────┘                              │
│         │                │                                      │
│  ┌──────▼────────────────▼──────┐                              │
│  │      models/ directory       │                              │
│  │  diabetes_model.joblib       │                              │
│  │  clustering_model.joblib     │                              │
│  └──────────────────────────────┘                              │
└─────────────────────────────────────────────────────────────────┘
          ▲                   ▲
          │ joblib.dump()     │ joblib.dump()
          │                   │
┌─────────┴─────────┐ ┌──────┴──────────────┐
│  Kiên: Train      │ │  Tú: Train          │
│  Prediction Model │ │  Clustering Model   │
│  (XGBoost, SVM,..)│ │  (K-Means)          │
└───────────────────┘ └─────────────────────┘
```

### 1.3 Luồng dữ liệu (Data Flow)

```
Người dùng nhập dữ liệu sức khỏe
        │
        ▼
Frontend gửi 154 features (đã chuẩn hóa) → POST /api/v1/predict
        │
        ▼
FastAPI nhận request → Validate bằng Pydantic (154 floats)
        │
        ▼
ModelService.predict(features) → XGBClassifier.predict_proba()
        │
        ├── prediction: 0 hoặc 1
        ├── probability: 0.0 - 1.0
        │
        ▼
ClusterService.predict_risk_group(features) → KMeans.predict()
        │
        ├── cluster_id: 0, 1, hoặc 2
        ├── risk_group: "Low", "Medium", "High"
        │
        ▼
API trả JSON response → Frontend hiển thị kết quả
```

---

## 2. Công nghệ sử dụng

| Thành phần | Công nghệ | Phiên bản | Lý do chọn |
|-----------|-----------|-----------|------------|
| Web Framework | **FastAPI** | 0.115.12 | Hiệu năng cao, auto-generate Swagger docs, async support |
| ASGI Server | **Uvicorn** | 0.34.2 | Server tiêu chuẩn cho FastAPI, hỗ trợ hot-reload |
| Data Validation | **Pydantic** | 2.11.2 | Type-safe, tự động validate request/response |
| ML Model (tạm) | **XGBoost** | 3.0.0 | Phù hợp với dữ liệu tabular, xử lý tốt class imbalance |
| Clustering (tạm) | **K-Means** (scikit-learn) | 1.6.1 | Đơn giản, phân 3 nhóm risk |
| Data Processing | **Pandas, NumPy** | 2.2.3, 2.2.5 | Tiêu chuẩn xử lý dữ liệu Python |
| Model Serialization | **Joblib** | 1.4.2 | Tối ưu cho model ML lớn |
| Containerization | **Docker** | - | Đóng gói & triển khai thống nhất |
| Config Management | **python-dotenv** | 1.1.0 | Quản lý biến môi trường |

---

## 3. Chi tiết API

### 3.1 Base URL
```
http://localhost:8000
```

### 3.2 Swagger Documentation
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc
- **OpenAPI JSON:** http://localhost:8000/openapi.json

### 3.3 Endpoints

#### 3.3.1 Dự đoán đơn lẻ

```
POST /api/v1/predict
```

**Request Body:**
```json
{
  "features": [0.75, -0.29, 0.97, ..., -0.26]
}
```
- `features`: Mảng 154 số thực (đã chuẩn hóa)

**Response:**
```json
{
  "success": true,
  "data": {
    "prediction": 1,
    "prediction_label": "Diabetes",
    "probability": 0.8234,
    "risk_group": "High",
    "risk_score": 0.8234
  }
}
```

#### 3.3.2 Dự đoán hàng loạt

```
POST /api/v1/predict/batch
```

**Request Body:**
```json
{
  "samples": [
    {"features": [0.75, -0.29, ...]},
    {"features": [0.12, 0.45, ...]}
  ]
}
```
- Tối đa 1000 mẫu/request

**Response:**
```json
{
  "success": true,
  "predictions": [
    {"prediction": 1, "prediction_label": "Diabetes", "probability": 0.82, "risk_group": "High", "risk_score": 0.82},
    {"prediction": 0, "prediction_label": "No Diabetes", "probability": 0.23, "risk_group": "Low", "risk_score": 0.23}
  ],
  "total": 2
}
```

#### 3.3.3 Phân nhóm nguy cơ

```
POST /api/v1/cluster
```

**Request/Response:** Tương tự predict, trả thêm `method` cho biết dùng clustering model hay probability fallback.

#### 3.3.4 Danh sách Features

```
GET /api/v1/features
```

**Response:** Danh sách 154 feature names theo đúng thứ tự.

#### 3.3.5 Health Check

```
GET /api/v1/health
```

#### 3.3.6 Model Info

```
GET /api/v1/model/info
```

#### 3.3.7 Hot-Reload Model

```
POST /api/v1/model/reload
```

Reload cả prediction model và clustering model từ file `.joblib`. Dùng khi Kiên hoặc Tú cập nhật model mới.

---

## 4. Cấu trúc thư mục

```
Data_mining/
├── api/                           # FastAPI application
│   ├── main.py                    # App entry point + lifespan
│   ├── core/
│   │   └── config.py              # Configuration settings
│   ├── routers/
│   │   ├── predict.py             # /predict, /predict/batch, /features
│   │   ├── cluster.py             # /cluster
│   │   └── health.py              # /health, /model/info, /model/reload
│   ├── schemas/
│   │   ├── request.py             # Pydantic request models
│   │   └── response.py            # Pydantic response models
│   ├── services/
│   │   ├── model_service.py       # Prediction model manager
│   │   └── cluster_service.py     # Clustering model manager
│   └── utils/
│       └── feature_names.py       # 154 feature name constants
├── models/                        # Trained model files (.joblib)
├── scripts/                       # Training scripts
├── Data/                          # Dataset (CSV)
├── reports/                       # Documentation
├── Dockerfile                     # Docker build
├── docker-compose.yml             # Docker Compose
├── requirements.txt               # Python dependencies
└── .env                           # Environment variables
```

---

## 5. Hướng dẫn triển khai

### 5.1 Chạy trực tiếp (Development)

```bash
# 1. Cài đặt dependencies
pip install -r requirements.txt

# 2. Train model tạm (nếu chưa có)
python -m scripts.train_temp_model
python -m scripts.train_temp_cluster

# 3. Chạy API server
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5.2 Chạy bằng Docker

```bash
# Build và chạy
docker-compose up --build

# Chạy nền
docker-compose up -d --build

# Xem logs
docker-compose logs -f

# Dừng
docker-compose down
```

### 5.3 Thay model mới (từ Kiên / Tú)

```bash
# 1. Copy model mới vào thư mục models/
cp path/to/new_model.joblib models/diabetes_model.joblib

# 2. Hot-reload (không cần restart server)
curl -X POST http://localhost:8000/api/v1/model/reload

# 3. Verify
curl http://localhost:8000/api/v1/model/info
```

---

## 6. Khả năng mở rộng

### 6.1 Cập nhật model
- Hot-reload: Thay file `.joblib` + gọi `/model/reload`
- Không cần restart server, không downtime

### 6.2 Thêm features
- Cập nhật `api/utils/feature_names.py`
- Cập nhật `N_FEATURES` trong `api/core/config.py`
- Train lại model với features mới

### 6.3 Thêm endpoint mới
- Tạo router mới trong `api/routers/`
- Mount vào `api/main.py`

### 6.4 Scale (tương lai)
- Horizontal scaling: Chạy nhiều container phía sau load balancer
- Model versioning: Lưu nhiều phiên bản model, chuyển đổi qua API
- Caching: Cache prediction results cho các input giống nhau
- Database: Lưu lịch sử prediction để phân tích

---

## 7. Metrics model tạm (tham khảo)

| Metric | Giá trị | Ghi chú |
|--------|---------|---------|
| Accuracy | 0.7904 | Trên test set (26,032 mẫu) |
| F1 Score | 0.6108 | Balanced between Precision & Recall |
| ROC-AUC | 0.8572 | Khả năng phân biệt tốt |
| Recall (Diabetes) | 0.76 | 76% ca tiểu đường được phát hiện |
| Precision (Diabetes) | 0.51 | 51% dự đoán dương tính chính xác |

**Top 5 Features quan trọng nhất:**
1. `d1_glucose_max` (Glucose ngày 1 - max) → 12.56%
2. `d1_creatinine_min` (Creatinine ngày 1 - min) → 2.45%
3. `arf_apache` (Suy thận cấp - APACHE) → 2.44%
4. `bmi` (Chỉ số khối cơ thể) → 2.26%
5. `gcs_motor_apache` (Glasgow Coma Scale - Motor) → 1.95%

> **Lưu ý:** Đây là model tạm (XGBoost). Kết quả chính thức sẽ từ model của Kiên sau khi so sánh nhiều thuật toán.
