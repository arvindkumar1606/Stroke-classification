import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing import image
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from app.utils.preprocess import preprocess_clinical  # noqa: E402

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
CLINICAL_CSV = DATA_DIR / "stroke_clinical_data.csv"
CLINICAL_PIPELINE_PATH = MODELS_DIR / "clinical_model_pipeline.joblib"
CNN_MODEL_PATH = MODELS_DIR / "cnn_stroke_model.h5"
FUSION_MODEL_OUT = MODELS_DIR / "fusion_model.joblib"
FUSION_SCALER_OUT = MODELS_DIR / "fusion_scaler.joblib"
IMAGE_FOLDER = DATA_DIR / "images"

if not CLINICAL_CSV.exists():
    raise SystemExit(f"clinical csv not found: {CLINICAL_CSV}")

clinical_df = pd.read_csv(CLINICAL_CSV)
if "stroke" not in clinical_df.columns:
    raise SystemExit("clinical csv must contain target column 'stroke'")

y = clinical_df["stroke"].astype(int).values
X_clinical_raw = clinical_df.drop(columns=["stroke"], errors="ignore")

if MODELS_DIR.exists() is False:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

clinical_pipeline = None
if CLINICAL_PIPELINE_PATH.exists():
    clinical_pipeline = joblib.load(CLINICAL_PIPELINE_PATH)

cnn_model = None
embed_model = None
embedding_size = 128
if CNN_MODEL_PATH.exists():
    try:
        cnn_model = load_model(str(CNN_MODEL_PATH), compile=False)
        last_dense = None
        for layer in reversed(cnn_model.layers):
            if len(getattr(layer, "output_shape", ())) == 2:
                last_dense = layer.name
                break
        if last_dense is None:
            embed_model = Model(
                inputs=cnn_model.inputs, outputs=cnn_model.layers[-2].output
            )
        else:
            embed_model = Model(
                inputs=cnn_model.inputs, outputs=cnn_model.get_layer(last_dense).output
            )
        sample_input = np.zeros(
            (
                1,
                cnn_model.input_shape[1],
                cnn_model.input_shape[2],
                cnn_model.input_shape[3],
            ),
            dtype=np.float32,
        )
        try:
            emb = embed_model.predict(sample_input)
            embedding_size = emb.shape[-1]
        except Exception:
            embedding_size = 128
    except Exception:
        cnn_model = None
        embed_model = None


def clinical_probability_matrix(pipeline, df):
    if pipeline is None:
        probs = np.zeros((df.shape[0], 2))
        return probs[:, 1]
    try:
        X_norm = preprocess_clinical(df, pipeline=pipeline)
        probs = pipeline.predict_proba(X_norm)
        return probs[:, 1]
    except Exception:
        preds = pipeline.predict(df)
        return np.array(preds, dtype=float)


def extract_image_embedding(path, embed_model, target_size=(128, 128)):
    try:
        img = image.load_img(path, target_size=target_size)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0) / 255.0
        emb = embed_model.predict(x)
        return emb.reshape(-1)
    except Exception:
        return np.zeros(embedding_size, dtype=float)


clinical_probs = clinical_probability_matrix(clinical_pipeline, X_clinical_raw)

embeddings = np.zeros((clinical_df.shape[0], embedding_size), dtype=float)
if embed_model is not None and IMAGE_FOLDER.exists():
    for i, row in clinical_df.reset_index().iterrows():
        found = False
        candidates = []
        if "id" in clinical_df.columns:
            candidates.append(str(row.get("id")))
        if "patient_id" in clinical_df.columns:
            candidates.append(str(row.get("patient_id")))
        for candidate in candidates + [None]:
            if candidate:
                for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
                    p = IMAGE_FOLDER / f"{candidate}{ext}"
                    if p.exists():
                        embeddings[i] = extract_image_embedding(
                            str(p),
                            embed_model,
                            target_size=(
                                cnn_model.input_shape[1],
                                cnn_model.input_shape[2],
                            ),
                        )
                        found = True
                        break
                if found:
                    break
        if not found:
            embeddings[i] = np.zeros(embedding_size, dtype=float)
else:
    embeddings = np.zeros((clinical_df.shape[0], embedding_size), dtype=float)

X_fusion = np.hstack([clinical_probs.reshape(-1, 1), embeddings])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_fusion)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200, max_depth=None, n_jobs=-1, random_state=42
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

report = classification_report(y_test, y_pred, digits=4)
auc = roc_auc_score(y_test, y_proba)

print("=== Fusion Model Evaluation ===")
print(report)
print("ROC AUC:", auc)

joblib.dump(clf, FUSION_MODEL_OUT)
joblib.dump(scaler, FUSION_SCALER_OUT)
print("Saved fusion model and scaler to:", FUSION_MODEL_OUT, FUSION_SCALER_OUT)
