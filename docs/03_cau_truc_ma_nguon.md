# 3. Cấu trúc Mã nguồn

## 3.1 Cây thư mục

```
Data_mining/
├── api/                            # FastAPI Application
│   ├── main.py                     # Entry point: app, middleware, routers
│   ├── core/config.py              # Cấu hình: paths, settings, constants
│   ├── routers/
│   │   ├── predict.py              # POST /predict, /predict/batch, GET /features
│   │   ├── cluster.py              # POST /cluster
│   │   └── health.py               # GET /health, /model/info, POST /model/reload
│   ├── schemas/
│   │   ├── request.py              # Pydantic request models
│   │   └── response.py             # Pydantic response models
│   ├── services/
│   │   ├── model_service.py        # Quản lý prediction model
│   │   └── cluster_service.py      # Quản lý clustering model
│   └── utils/feature_names.py      # 154 feature name constants
│
├── scripts/                        # Python Analysis Scripts
│   ├── eda_analysis.py             # EDA & Visualization (Tú)
│   ├── clustering_analysis.py      # K-Means Clustering (Tú)
│   ├── model_comparison.py         # So sánh 4 model ML (Kiên)
│   ├── shap_analysis.py            # SHAP & Feature Importance (Kiên)
│   ├── train_temp_model.py         # Script tạm train XGBoost (Tiến)
│   └── train_temp_cluster.py       # Script tạm train K-Means (Tiến)
│
├── models/                         # Trained Models (.joblib)
│   ├── diabetes_model.joblib       # XGBoost (~927KB)
│   ├── diabetes_model.metrics.joblib
│   ├── clustering_model.joblib     # K-Means (~424KB)
│   └── clustering_model.metadata.joblib
│
├── Data/                           # Dataset (CSV)
│   ├── X_train.csv                 # 104,125 rows × 154 cols (~319MB)
│   ├── X_test.csv                  # 26,032 rows × 154 cols (~80MB)
│   ├── y_train.csv                 # Labels train
│   └── y_test.csv                  # Labels test
│
├── reports/                        # Báo cáo & Figures
│   ├── architecture_report.md      # Kiến trúc (Tiến)
│   ├── eda_report.md               # EDA (Tú)
│   ├── clustering_report.md        # Clustering (Tú)
│   ├── model_report.md             # Model + SHAP (Kiên)
│   └── figures/{eda,clustering,models,shap}/
│
├── frontend/                       # Web Interface (Phú)
│   ├── index.html                  # Giao diện chính (Form nhập liệu & hiển thị)
│   ├── style.css                   # Định dạng giao diện (Glassmorphism, Animations)
│   └── app.js                      # Logic xử lý và kết nối API
│
├── docs/                           # Tài liệu dự án
├── Dockerfile, docker-compose.yml  # Docker config
├── requirements.txt                # Python dependencies
└── .env                            # Biến môi trường
```

---

## 3.2 Chi tiết API Layer

### `api/main.py` — Entry Point
- Load cả 2 model khi startup (lifespan pattern)
- Mount CORS middleware cho cross-origin
- Mount 3 routers: predict, cluster, health

### `api/core/config.py` — Config
- `N_FEATURES = 154` — Số features đầu vào
- `RISK_LABELS = {0: "Low", 1: "High"}` — Risk mapping
- Paths: `DATA_DIR`, `MODEL_DIR`, `PREDICTION_MODEL_PATH`, `CLUSTERING_MODEL_PATH`

### `api/services/model_service.py` — Prediction Model
Singleton `ModelService` quản lý vòng đời model:
- `load()` / `reload()` — Load/hot-reload model
- `predict(features)` → `{prediction, label, probability}`
- `predict_batch(samples)` → list of results
- `get_info()` → metadata (type, accuracy, f1, roc_auc)

### `api/services/cluster_service.py` — Clustering Model
Singleton `ClusterService`:
- `predict_risk_group(features)` → `{cluster_id, risk_group}`
- `predict_risk_group_from_probability(prob)` → Fallback khi không có model

### `api/schemas/` — Pydantic Schemas
- **Request**: `PredictionRequest` (154 floats), `BatchPredictionRequest` (max 1000 mẫu)
- **Response**: `PredictionResult`, `HealthResponse`, `ModelInfoResponse`, `ErrorResponse`

---

## 3.3 Scripts phân tích

| Script | Tác giả | Output | Chạy bằng |
|--------|---------|--------|-----------|
| `eda_analysis.py` | Tú | 7 charts + report | `python -m scripts.eda_analysis` |
| `clustering_analysis.py` | Tú | Model + 5 charts | `python -m scripts.clustering_analysis` |
| `model_comparison.py` | Kiên | Best model + 4 charts | `python -m scripts.model_comparison` |
| `shap_analysis.py` | Kiên | 5 SHAP charts | `python -m scripts.shap_analysis` |

> `train_temp_*.py` là scripts placeholder do Tiến tạo trước khi Kiên/Tú hoàn thành phần của mình.
