import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# =========================
# LOAD CLEAN DATASET
# =========================

DATA_PATH = "../data/processed/cleaned_dataset.csv"

print("[INFO] Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print(f"[INFO] Dataset Shape: {df.shape}")

# =========================
# SEPARATE FEATURES / LABELS
# =========================

X = df.drop("Label", axis=1)
y = df["Label"]

# =========================
# KEEP ONLY NUMERIC FEATURES
# =========================

X = X.select_dtypes(include=['number'])

print(f"[INFO] Numeric Features: {X.shape[1]}")

# =========================
# NORMALIZATION
# =========================

print("[INFO] Applying Standard Scaling...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================
# FEATURE SELECTION
# =========================

print("[INFO] Selecting Top Features...")

selector = SelectKBest(score_func=mutual_info_classif, k=20)

X_selected = selector.fit_transform(X_scaled, y)

selected_columns = X.columns[selector.get_support()]

print("\n[INFO] Top Selected Features:")

for feature in selected_columns:
    print(feature)

# =========================
# CREATE FINAL DATAFRAME
# =========================

final_df = pd.DataFrame(X_selected, columns=selected_columns)

final_df["Label"] = y.values

# =========================
# SAVE ENGINEERED DATASET
# =========================

OUTPUT_PATH = "../data/processed/final_dataset.csv"

final_df.to_csv(OUTPUT_PATH, index=False)

print(f"\n[SUCCESS] Final engineered dataset saved to:")
print(OUTPUT_PATH)