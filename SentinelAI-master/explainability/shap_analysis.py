import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# =========================
# LOAD MODEL + DATA
# =========================

MODEL_PATH = "../models/xgboost_model.pkl"
DATA_PATH = "../data/processed/final_dataset.csv"

print("[INFO] Loading model and dataset...")

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

X = df.drop("Label", axis=1)

# Keep only numeric features (safety)
X = X.select_dtypes(include=['number'])

# =========================
# SAMPLE DATA (IMPORTANT for speed)
# =========================

X_sample = X.sample(n=5000, random_state=42)

print("[INFO] Creating SHAP explainer...")

# =========================
# SHAP EXPLAINER
# =========================

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# =========================
# GLOBAL FEATURE IMPORTANCE
# =========================

print("[INFO] Generating summary plot...")

shap.summary_plot(shap_values, X_sample)

# Save plot
plt.savefig("../reports/shap_summary.png")

print("[SUCCESS] SHAP analysis completed.")