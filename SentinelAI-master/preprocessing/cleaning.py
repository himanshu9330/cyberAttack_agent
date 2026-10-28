import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# =========================
# LOAD DATASET
# =========================

DATA_PATH = "../data/raw/combinenew.csv"

print("[INFO] Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"[INFO] Original Shape: {df.shape}")

# =========================
# CLEAN COLUMN NAMES
# =========================

df.columns = df.columns.str.strip()

# =========================
# REMOVE DUPLICATES
# =========================

duplicates = df.duplicated().sum()

print(f"[INFO] Duplicate Rows: {duplicates}")

df.drop_duplicates(inplace=True)

# =========================
# HANDLE INFINITE VALUES
# =========================

df.replace([np.inf, -np.inf], np.nan, inplace=True)

# =========================
# REMOVE NaN VALUES
# =========================

nan_count = df.isna().sum().sum()

print(f"[INFO] Total NaN Values: {nan_count}")

df.dropna(inplace=True)

print(f"[INFO] Shape After Cleaning: {df.shape}")

# =========================
# ENCODE LABELS
# =========================

if 'Label' not in df.columns:
    raise Exception("Label column not found!")

encoder = LabelEncoder()

df['Label'] = encoder.fit_transform(df['Label'])

# Print attack mappings
print("\n[INFO] Attack Label Mapping:")

for cls, value in zip(encoder.classes_, encoder.transform(encoder.classes_)):
    print(f"{cls} --> {value}")

# =========================
# SAVE CLEAN DATASET
# =========================

OUTPUT_PATH = "../data/processed/cleaned_dataset.csv"

df.to_csv(OUTPUT_PATH, index=False)

print(f"\n[SUCCESS] Cleaned dataset saved to:")
print(OUTPUT_PATH)  