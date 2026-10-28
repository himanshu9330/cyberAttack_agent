import pandas as pd
import joblib
from pathlib import Path

# Import nga i njëjti folder
from threat_engine import ThreatEngine

# =========================
# PATH SETUP
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent   # Shkon në root (SentinelAI)

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
DATA_PATH  = BASE_DIR / "data" / "processed" / "final_dataset.csv"

# Load model dhe data
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

print(f"✅ Model loaded successfully from: {MODEL_PATH.name}")
print(f"✅ Data loaded: {df.shape[0]:,} rows\n")

# Përgatit sample
X = df.drop("Label", axis=1).select_dtypes(include=['number'])
sample = X.sample(1)

# Prediction
prediction = model.predict(sample)[0]

# =========================
# THREAT ENGINE
# =========================
engine = ThreatEngine()

anomaly_flag = -1  # fake anomaly për testim
score = engine.calculate_risk_score(prediction, anomaly_flag)
severity = engine.get_severity(score)

# =========================
# OUTPUT
# =========================
print("\n=== SENTINELAI SECURITY REPORT ===\n")
print("Prediction:", prediction)
print("Risk Score:", score)
print("Severity:", severity)

print("\nExplanation:")
print(engine.explain(prediction, score, severity))

print("\nRecommended Action:")
print(engine.recommend_action(severity))