# 2. Kiến trúc Hệ thống

## 2.1 Tổng quan

Hệ thống theo kiến trúc **Client-Server** gồm 3 tầng:

```
┌──────────────────────────────────────────────────────────────┐
│                    FRONTEND (Phú)                             │
│              Web UI — HTML/CSS/JS                             │
│                                                              │
│   ┌────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│   │ Form nhập  │  │ Kết quả dự đoán  │  │ Risk Group     │  │
│   │ dữ liệu   │  │ + probability    │  │ visualization  │  │
│   └─────┬──────┘  └───────▲──────────┘  └───────▲────────┘  │
└─────────┼─────────────────┼─────────────────────┼────────────┘
          │ POST            │ JSON                │
          ▼                 │                     │
┌──────────────────────────────────────────────────────────────┐
│                   BACKEND API (Tiến)                          │
│                FastAPI Server :8000                           │
│                                                              │
│   ┌───────────┐  ┌───────────┐  ┌────────────────────────┐  │
│   │ /predict  │  │ /cluster  │  │ /health & /model       │  │
│   │ Router    │  │ Router    │  │ Router                 │  │
│   └─────┬─────┘  └─────┬─────┘  └────────────────────────┘  │
│         │              │                                      │
│   ┌─────▼─────┐  ┌─────▼─────┐                              │
│   │ Model     │  │ Cluster   │                              │
│   │ Service   │  │ Service   │                              │
│   └─────┬─────┘  └─────┬─────┘                              │
│         │              │                                      │
│   ┌─────▼──────────────▼─────┐                              │
│   │    models/ directory     │                              │
│   │  diabetes_model.joblib   │                              │
│   │  clustering_model.joblib │                              │
│   └──────────────────────────┘                              │
└──────────────────────────────────────────────────────────────┘
          ▲                ▲
          │ joblib.dump()  │ joblib.dump()
┌─────────┴──────┐ ┌──────┴──────────┐
│ Kiên: Train    │ │ Tú: Train       │
│ XGBoost Model  │ │ K-Means Model   │
└────────────────┘ └─────────────────┘
```

---

## 2.2 Data Flow (Luồng dữ liệu)

### Luồng dự đoán (Prediction Flow)

```
1. Người dùng nhập dữ liệu sức khỏe trên Frontend
        │
2. Frontend gửi 154 features (đã chuẩn hóa)
   → POST /api/v1/predict
        │
3. FastAPI nhận request → Pydantic validate (154 floats)
        │
4. ModelService.predict(features) → XGBClassifier.predict_proba()
   ├── prediction: 0 hoặc 1
   ├── probability: 0.0 – 1.0
   └── label: "Diabetes" / "No Diabetes"
        │
5. ClusterService.predict_risk_group(features) → KMeans.predict()
   ├── cluster_id: 0 hoặc 1
   └── risk_group: "Low" / "High"
        │
6. API trả JSON response → Frontend hiển thị kết quả
```

### Luồng cập nhật model (Model Update Flow)

```
1. Kiên/Tú train model mới → xuất .joblib file
2. Copy file vào models/
3. Gọi POST /api/v1/model/reload
4. API hot-reload model, không cần restart server
5. Verify bằng GET /api/v1/model/info
```

---

## 2.3 Công nghệ sử dụng

| Thành phần | Công nghệ | Version | Lý do chọn |
|-----------|-----------|---------|------------|
| Web Framework | **FastAPI** | 0.115.12 | Hiệu năng cao, auto-gen Swagger docs, async |
| ASGI Server | **Uvicorn** | 0.34.2 | Server tiêu chuẩn cho FastAPI, hot-reload |
| Validation | **Pydantic** | 2.11.2 | Type-safe, auto validate request/response |
| ML Prediction | **XGBoost** | 3.0.0 | Tốt nhất cho tabular data, xử lý imbalance |
| ML Clustering | **K-Means** (scikit-learn) | 1.6.1 | Đơn giản, hiệu quả cho phân cụm |
| ML Explanation | **SHAP** | 0.46.0 | Giải thích chi tiết từng prediction |
| Data Processing | **Pandas, NumPy** | 2.2.3, 2.2.5 | Tiêu chuẩn xử lý data Python |
| Visualization | **Matplotlib, Seaborn** | 3.10.1, 0.13.2 | Charts chuyên nghiệp |
| Serialization | **Joblib** | 1.4.2 | Tối ưu cho model ML lớn |
| Container | **Docker** | — | Đóng gói & triển khai thống nhất |
| Config | **python-dotenv** | 1.1.0 | Quản lý biến môi trường |

---

## 2.4 Design Patterns

### Singleton Pattern — Model Services
`ModelService` và `ClusterService` được khởi tạo 1 lần duy nhất (singleton) khi import module. Đảm bảo chỉ có 1 instance quản lý model trong toàn bộ ứng dụng.

```python
# api/services/model_service.py
model_service = ModelService()  # Singleton

# api/services/cluster_service.py
cluster_service = ClusterService()  # Singleton
```

### Lifespan Pattern — Startup/Shutdown
FastAPI sử dụng `asynccontextmanager` cho lifespan events: load model khi startup, cleanup khi shutdown.

### Router Pattern — Modular Endpoints
Endpoints được tổ chức theo router riêng biệt (`predict`, `cluster`, `health`), mount vào app chính.

### Fallback Pattern — Graceful Degradation
Nếu clustering model không có, hệ thống tự động dùng probability-based fallback để xác định risk group.
