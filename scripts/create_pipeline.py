"""
Script to create and save a synthetic scikit-learn preprocessing pipeline.
This pipeline guarantees the correct architecture and 154-feature output order
expected by the XGBoost model.

Tường should replace the synthetic `fit` data with the REAL raw `X_train` data
later to get mathematically accurate StandardScaler values.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from api.core.config import MODEL_DIR
from api.utils.feature_names import FEATURE_NAMES

def main():
    print("=" * 60)
    print("🔧 Creating Synthetic Preprocessing Pipeline")
    print("=" * 60)

    # 1. Define Categories explicitly to guarantee the output columns match exactly.
    # We extracted these from FEATURE_NAMES.
    categorical_features = {
        "ethnicity": ["Asian", "Caucasian", "Hispanic", "Native American", "Other/Unknown", "Unknown"],
        "gender": ["M", "Unknown"], # "F" was likely not encoded or was baseline
        "hospital_admit_source": [
            "Chest Pain Center", "Direct Admit", "Emergency Department", "Floor",
            "ICU", "ICU to SDU", "Observation", "Operating Room", "Other",
            "Other Hospital", "Other ICU", "PACU", "Recovery Room",
            "Step-Down Unit (SDU)", "Unknown"
        ],
        "icu_admit_source": [
            "Floor", "Operating Room / Recovery", "Other Hospital", "Other ICU", "Unknown"
        ],
        "icu_stay_type": ["readmit", "transfer"], # "admit" might be baseline
        "icu_type": [
            "CSICU", "CTICU", "Cardiac ICU", "MICU", "Med-Surg ICU", "Neuro ICU", "SICU"
        ]
    }

    cat_cols = list(categorical_features.keys())
    cat_categories = [categorical_features[col] for col in cat_cols]

    # 2. Extract Numerical Features
    # The first 117 features in FEATURE_NAMES are numerical/binary
    num_cols = FEATURE_NAMES[:117]

    print(f"   Numerical features: {len(num_cols)}")
    print(f"   Categorical features: {len(cat_cols)}")

    # 3. Create the Pipeline
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        # Using handle_unknown='ignore' so if frontend sends 'F' for gender, it becomes all 0s
        ('onehot', OneHotEncoder(categories=cat_categories, handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    # 4. Create synthetic training data to fit the pipeline
    # We just need 2 rows to fit StandardScaler without variance error
    print("\n📊 Generating synthetic fit data...")
    df_fit = pd.DataFrame(columns=num_cols + cat_cols)
    df_fit.loc[0] = [0.0] * len(num_cols) + [cat[0] for cat in cat_categories]
    df_fit.loc[1] = [1.0] * len(num_cols) + [cat[-1] for cat in cat_categories]

    # 5. Fit the pipeline
    print("⚙️ Fitting pipeline...")
    preprocessor.fit(df_fit)

    # 6. Verify output length
    output_features = preprocessor.get_feature_names_out()
    print(f"   Generated {len(output_features)} features.")
    
    if len(output_features) != 154:
        print(f"❌ Error: Expected 154 features, got {len(output_features)}")
    else:
        print("✅ Feature count matches expected (154).")

    # 7. Save the pipeline
    pipeline_path = MODEL_DIR / "preprocessing_pipeline.joblib"
    joblib.dump(preprocessor, pipeline_path)
    print(f"\n💾 Pipeline saved to: {pipeline_path}")
    print("\n⚠️  NOTE: This is a SYNTHETIC pipeline. Tường must retrain it on real data.")

if __name__ == "__main__":
    main()
