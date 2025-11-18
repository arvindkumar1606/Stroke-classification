import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

# === 1️⃣ Load or create dummy training data ===
# Replace this with your real stroke dataset CSV if available.
# Columns: age, hypertension, heart_disease, avg_glucose_level, bmi, gender, ever_married, smoking_status, stroke
data = pd.read_csv("data/stroke_data.csv")  # Or any dataset you have

X = data.drop("stroke", axis=1)
y = data["stroke"]

# === 2️⃣ Split and scale ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# === 3️⃣ Train RF model ===
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# === 4️⃣ Save models ===
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

joblib.dump(rf, models_dir / "rf_model_7features.joblib")
joblib.dump(scaler, models_dir / "rf_scaler_7features.joblib")

print("✅ Random Forest model and scaler saved in 'models/' folder")
