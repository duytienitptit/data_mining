# 9. Hướng dẫn Chạy Dự án

## 9.1 Yêu cầu hệ thống

- **Python**: 3.12+
- **RAM**: ≥ 4GB (dataset ~400MB)
- **Docker** (tùy chọn): Nếu muốn chạy bằng container

---

## 9.2 Cài đặt & Chạy (Development)

### Bước 1: Cài dependencies

```bash
cd Data_mining
pip install -r requirements.txt
```

### Bước 2: Chạy scripts phân tích (tùy chọn)

```bash
# EDA — tạo charts + report
python -m scripts.eda_analysis

# Clustering — train K-Means + tạo risk groups
python -m scripts.clustering_analysis

# Model Comparison — train 4 model, chọn best
python -m scripts.model_comparison

# SHAP — giải thích model (cần chạy model_comparison trước)
python -m scripts.shap_analysis
```

> **Lưu ý**: Thứ tự chạy: `eda_analysis` → `clustering_analysis` → `model_comparison` → `shap_analysis`

### Bước 3: Chạy API server

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Bước 4: Kiểm tra

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Model info
curl http://localhost:8000/api/v1/model/info

# Swagger UI
open http://localhost:8000/docs
```

### Bước 5: Test predict

```bash
python3 -c "
import pandas as pd, json, urllib.request
X = pd.read_csv('Data/X_test.csv')
features = X.iloc[0].tolist()
data = json.dumps({'features': features}).encode()
req = urllib.request.Request(
    'http://localhost:8000/api/v1/predict',
    data=data,
    headers={'Content-Type': 'application/json'}
)
resp = urllib.request.urlopen(req)
print(json.loads(resp.read()))
"
```

### Bước 6: Chạy Giao diện Web (Frontend)

Mở một terminal mới (trong khi API server vẫn đang chạy) và khởi động web server:

```bash
cd frontend
python3 -m http.server 3000
```

Sau đó truy cập trình duyệt tại: **http://localhost:3000**
*(Hoặc bạn có thể mở trực tiếp file `frontend/index.html` bằng trình duyệt)*

---

## 9.3 Chạy bằng Docker

```bash
# Build và chạy
docker-compose up --build

# Chạy nền
docker-compose up -d --build

# Xem logs
docker-compose logs -f`

# Dừng
docker-compose down
```

> Docker chỉ deploy API server. Scripts phân tích chạy trên máy local.

---

## 9.4 Cập nhật Model mới

```bash
# 1. Train model mới
python -m scripts.model_comparison

# 2. Hot-reload (không cần restart server)
curl -X POST http://localhost:8000/api/v1/model/reload

# 3. Verify
curl http://localhost:8000/api/v1/model/info
```

---

## 9.5 Biến môi trường (.env)

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `API_HOST` | `0.0.0.0` | Host server |
| `API_PORT` | `8000` | Port server |
| `CORS_ORIGINS` | `*` | Allowed origins |

---

## 9.6 Cấu trúc output sau khi chạy đầy đủ

```
reports/
├── architecture_report.md     ← Có sẵn
├── eda_report.md              ← Tạo bởi eda_analysis.py
├── clustering_report.md       ← Tạo bởi clustering_analysis.py
├── model_report.md            ← Tạo bởi model_comparison.py + shap_analysis.py
└── figures/
    ├── eda/         (7 charts)
    ├── clustering/  (5 charts)
    ├── models/      (4 charts)
    └── shap/        (5 charts)

models/
├── diabetes_model.joblib           ← Best model (XGBoost)
├── diabetes_model.metrics.joblib   ← Metrics
├── clustering_model.joblib         ← K-Means
└── clustering_model.metadata.joblib ← Metadata
```
