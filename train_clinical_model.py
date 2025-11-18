import json
import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "stroke_clinical_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "clinical_model_pipeline.joblib")
CALIBRATION_METRICS_PATH = os.path.join(BASE_DIR, "models", "clinical_calibration.json")

print("[OK] Loading dataset...")
df = pd.read_csv(DATA_PATH).dropna()
print(f"[INFO] Loaded {len(df)} rows")

X = df.drop(columns=["stroke", "id"], errors="ignore")
y = df["stroke"].astype(int)

categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

print("[INFO] Columns:", len(categorical), "categorical,", len(numeric), "numeric")
print("Class balance before SMOTE:", Counter(y))

# Split before preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"[Split] Train={len(X_train)}, Test={len(X_test)}")

# === Step 1: Preprocess ===
preprocessor = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ]
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

# === Step 2: SMOTE to rebalance training data ===
smote = SMOTE(sampling_strategy=0.7, random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train_encoded, y_train)
print("[After SMOTE]", Counter(y_train_res))

# === Step 3: Hyperparameter search on balanced data ===
param_grid = {
    "n_estimators": [200],
    "learning_rate": [0.05],
    "max_depth": [4, 6],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}

base_xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
)

grid = GridSearchCV(
    base_xgb, param_grid, cv=3, scoring="roc_auc", verbose=1, n_jobs=-1
)
grid.fit(X_train_res, y_train_res)

print("[Best Params]", grid.best_params_)

# === Step 4: Probability calibration ===
best_params = grid.best_params_
calib_base = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    **best_params,
)
calibrated_clf = CalibratedClassifierCV(estimator=calib_base, method="sigmoid", cv=5)
calibrated_clf.fit(X_train_res, y_train_res)

y_pred = calibrated_clf.predict(X_test_encoded)
y_proba = calibrated_clf.predict_proba(X_test_encoded)[:, 1]

print("\n=== Evaluation (Calibrated) ===")
print(classification_report(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("ROC AUC:", round(roc_auc_score(y_test, y_proba), 3))
print("Brier score:", round(brier_score_loss(y_test, y_proba), 4))
print("Log loss:", round(log_loss(y_test, y_proba), 4))

# === Step 5: Persist pipeline and calibration metrics ===
pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("classifier", calibrated_clf),
    ]
)

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print(f"\n[Saved] Clinical model pipeline -> {MODEL_PATH}")

calibration_summary = {
    "brier_score": float(brier_score_loss(y_test, y_proba)),
    "log_loss": float(log_loss(y_test, y_proba)),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "accuracy": float(accuracy_score(y_test, y_pred)),
}
with open(CALIBRATION_METRICS_PATH, "w", encoding="utf-8") as fp:
    json.dump(calibration_summary, fp, indent=2)
print(f"[Saved] Calibration metrics -> {CALIBRATION_METRICS_PATH}")
