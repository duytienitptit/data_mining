"""
Application configuration settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "models"

# Model file paths
PREDICTION_MODEL_PATH = MODEL_DIR / "diabetes_model.joblib"
CLUSTERING_MODEL_PATH = MODEL_DIR / "clustering_model.joblib"

# Server settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_VERSION = "1.0.0"
API_TITLE = "Diabetes Prediction API"
API_DESCRIPTION = """
🏥 **Hệ thống dự đoán nguy cơ tiểu đường**

API phục vụ mô hình Machine Learning dự đoán nguy cơ mắc tiểu đường
dựa trên dữ liệu y tế ICU (154 features đã chuẩn hóa).

### Chức năng chính:
- **Predict**: Dự đoán nguy cơ tiểu đường (đơn lẻ hoặc hàng loạt)
- **Cluster**: Phân nhóm nguy cơ (Low / Medium / High)
- **Model Management**: Hot-reload model khi cập nhật

### Tác giả:
- **Tiến** — Kiến trúc hệ thống & API
- **Kiên** — Mô hình ML
- **Tú** — Clustering & EDA
- **Tường** — Tiền xử lý dữ liệu
- **Phú** — Giao diện web
"""

# CORS settings
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# Feature settings
N_FEATURES = 154

# Risk group labels (updated based on clustering analysis — k=2)
RISK_LABELS = {
    0: "Low",
    1: "High",
}
