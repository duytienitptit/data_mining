# 8. API Reference

> **Base URL**: `http://localhost:8000` | **Docs**: `http://localhost:8000/docs`

## 8.1 Tổng quan Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `POST` | `/api/v1/predict` | Dự đoán 1 mẫu |
| `POST` | `/api/v1/predict/batch` | Dự đoán nhiều mẫu (max 1000) |
| `GET` | `/api/v1/features` | Lấy danh sách 154 feature names |
| `POST` | `/api/v1/cluster` | Phân nhóm nguy cơ |
| `GET` | `/api/v1/health` | Health check |
| `GET` | `/api/v1/model/info` | Thông tin model |
| `POST` | `/api/v1/model/reload` | Hot-reload model |

---

## 8.2 Chi tiết Endpoints

### POST `/api/v1/predict` — Dự đoán đơn lẻ

**Request:**
```json
{
  "patient_data": {
    "age": 60.5,
    "bmi": 28.5,
    "gender": "M",
    "ethnicity": "Asian",
    "d1_glucose_max": 210.0,
    "glucose_apache": 195.0
  }
}
```
- `patient_data`: Object chứa thông tin y tế thô của bệnh nhân (không cần đủ 154 features). Dữ liệu sẽ tự động được Impute và Scale trên Server.

**Response (200):**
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

| Field | Type | Mô tả |
|-------|------|-------|
| `prediction` | int | 0 = No Diabetes, 1 = Diabetes |
| `prediction_label` | string | Label dạng text |
| `probability` | float | Xác suất 0.0–1.0 |
| `risk_group` | string | "Low" hoặc "High" |
| `risk_score` | float | = probability |

**Error (400):** Features sai số lượng
**Error (503):** Model chưa load

---

### POST `/api/v1/predict/batch` — Dự đoán hàng loạt

**Request:**
```json
{
  "samples": [
    {
      "age": 60.5,
      "bmi": 28.5,
      "gender": "M",
      "d1_glucose_max": 210.0
    },
    {
      "age": 45.0,
      "bmi": 22.1,
      "gender": "F",
      "d1_glucose_max": 110.0
    }
  ]
}
```
- Tối đa **1000 mẫu** / request

**Response:**
```json
{
  "success": true,
  "predictions": [...],
  "total": 2
}
```

---

### POST `/api/v1/cluster` — Phân nhóm nguy cơ

**Request:** Giống `/predict`

**Response:**
```json
{
  "success": true,
  "data": {
    "cluster_id": 1,
    "risk_group": "High",
    "method": "clustering_model"
  }
}
```

> Nếu clustering model không load được, `method` = `"probability_fallback"`.

---

### GET `/api/v1/features` — Danh sách Features

**Response:**
```json
{
  "features": ["hospital_id", "age", "bmi", ...],
  "total": 154
}
```

---

### GET `/api/v1/health` — Health Check

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "cluster_model_loaded": true,
  "version": "1.0.0"
}
```

---

### GET `/api/v1/model/info` — Model Info

**Response:**
```json
{
  "model_type": "XGBClassifier",
  "n_features": 154,
  "training_accuracy": 0.7904,
  "training_f1": 0.6108,
  "training_roc_auc": 0.8572,
  "last_updated": "2026-05-03T..."
}
```

---

### POST `/api/v1/model/reload` — Hot-Reload

Reload cả prediction model và clustering model từ file `.joblib`.

**Response:**
```json
{
  "status": "reloaded",
  "model_type": "XGBClassifier",
  "message": "Prediction model reloaded. Clustering model reloaded"
}
```

---

## 8.3 Swagger UI

Truy cập `http://localhost:8000/docs` để xem và test API interactively.
Hoặc `http://localhost:8000/redoc` cho documentation dạng ReDoc.
