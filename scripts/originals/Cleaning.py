import pandas as pd

# -----------------------
# 1. Load merged dataset
# -----------------------
df = pd.read_csv("merged_inspection_iot_data_full.csv", low_memory=False)
print(f"Loaded dataset with shape: {df.shape}")

# -----------------------
# 2. Drop duplicates
# -----------------------
df.drop_duplicates(inplace=True)

# -----------------------
# 3. Handle missing values
# -----------------------
# Replace missing SCORE with -1
if "SCORE" in df.columns:
    df["SCORE"].fillna(-1, inplace=True)

# Replace missing GRADE with "Unknown"
if "GRADE" in df.columns:
    df["GRADE"].fillna("Unknown", inplace=True)

# Fill categorical fields with "Missing"
categorical_cols = ["CUISINE DESCRIPTION", "ACTION", "VIOLATION DESCRIPTION", "BORO"]
for col in categorical_cols:
    if col in df.columns:
        df[col].fillna("Missing", inplace=True)

# -----------------------
# 4. Convert dates
# -----------------------
date_cols = ["INSPECTION DATE", "GRADE DATE", "RECORD DATE", "Timestamp"]
for col in date_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# -----------------------
# 5. Feature engineering
# -----------------------
if "Timestamp" in df.columns:
    df["IoT_Year"] = df["Timestamp"].dt.year
    df["IoT_Month"] = df["Timestamp"].dt.month
    df["IoT_Day"] = df["Timestamp"].dt.day
    df["IoT_Hour"] = df["Timestamp"].dt.hour

if "INSPECTION DATE" in df.columns:
    df["Inspection_Year"] = df["INSPECTION DATE"].dt.year
    df["Inspection_Month"] = df["INSPECTION DATE"].dt.month

# -----------------------
# 6. Standardize text fields
# -----------------------
text_cols = ["BORO", "GRADE", "CUISINE DESCRIPTION"]
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.upper()

# -----------------------
# 7. Remove invalid records
# -----------------------
if "CAMIS" in df.columns:
    df = df[df["CAMIS"].notna()]

# -----------------------
# 8. Save cleaned dataset
# -----------------------
df.to_csv("merged_inspection_iot_data_cleaned.csv", index=False)
print(f"Cleaned dataset saved with shape: {df.shape}")
