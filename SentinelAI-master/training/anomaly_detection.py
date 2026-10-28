import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# =========================
# LOAD DATA
# =========================

DATA_PATH = "../data/processed/final_dataset.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop("Label", axis=1)

# =========================
# MODEL
# =========================

print("[INFO] Training Isolation Forest...")

model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

model.fit(X)

# =========================
# PREDICTION
# =========================

anomalies = model.predict(X)

df["Anomaly"] = anomalies

# -1 = anomaly
# 1 = normal

print("[INFO] Anomalies detected:", (anomalies == -1).sum())

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "../models/isolation_forest.pkl")

print("[SUCCESS] Anomaly model saved.")