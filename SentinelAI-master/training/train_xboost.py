import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =========================
# LOAD DATASET
# =========================

DATA_PATH = "../data/processed/final_dataset.csv"

print("[INFO] Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop("Label", axis=1)
y = df["Label"]

# =========================
# SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("[INFO] Training XGBoost model...")

# =========================
# MODEL
# =========================

model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="mlogloss"
)

model.fit(X_train, y_train)

# =========================
# PREDICTION
# =========================

y_pred = model.predict(X_test)

# =========================
# EVALUATION
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\n[RESULTS]")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "../models/xgboost_model.pkl")

print("\n[SUCCESS] Model saved to models/xgboost_model.pkl")