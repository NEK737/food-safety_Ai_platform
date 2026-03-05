"""
pipeline.py
------------
Data pipeline for cleaning, merging inspection and IoT datasets,
handling missing values, and exporting ready-to-use processed files.

Usage:
    python pipeline.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Shared config
import config


# =========================
# STEP 1: Load Raw Data
# =========================
print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading raw datasets...")

df_inspections = pd.read_csv(config.RAW_INSPECTIONS, low_memory=False)
df_iot = pd.read_csv(config.RAW_IOT, low_memory=False)

# ========================
# Normalize column names to UPPERCASE
# ========================
df_inspections.columns = df_inspections.columns.str.strip().str.upper()
df_iot.columns = df_iot.columns.str.strip().str.upper()

# ========================
# Normalize Keys
# ========================
# CAMIS to string
df_inspections["CAMIS"] = df_inspections["CAMIS"].astype(str)
df_iot["CAMIS"] = df_iot["CAMIS"].astype(str)

# Convert inspection dates
df_inspections["DATE"] = pd.to_datetime(df_inspections["INSPECTION DATE"], errors="coerce").dt.date

# Convert IoT timestamps to date only
df_iot["DATE"] = pd.to_datetime(df_iot["TIMESTAMP"], errors="coerce").dt.date

# ========================
# Aggregate IoT daily (if multiple readings per day)
# ========================
df_iot_daily = df_iot.groupby(["CAMIS", "DATE"]).agg({
    "TEMPERATURE_F": "mean",
    "HUMIDITY_PERCENT": "mean",
    "AIR_QUALITY_INDEX": "mean",
    "SURFACE_SCORE": "mean",
    "RISK_FLAG": "first"   # keep first or mode, since it’s categorical
}).reset_index()


print("DEBUG: Normalized inspections columns:", df_inspections.columns.tolist())
print("DEBUG: Normalized IoT columns:", df_iot.columns.tolist())


# =========================
# STEP 2: Clean Inspections
# =========================
print("[INFO] Cleaning inspections dataset...")

df_inspections = df_inspections.rename(columns=str.upper)
df_inspections["INSPECTION DATE"] = pd.to_datetime(
    df_inspections["INSPECTION DATE"], errors="coerce"
)
print("DEBUG: Columns in inspections dataset:")
print(df_inspections.columns.tolist())

df_inspections.columns = (
    df_inspections.columns
    .str.strip()                        # remove leading/trailing spaces
    .str.replace("\xa0", " ", regex=True)  # replace weird/nbsp spaces
    .str.upper()                        # standardize all to UPPERCASE
)


print("DEBUG: Normalized columns:", df_inspections.columns.tolist())

df_inspections = df_inspections[config.INSPECTION_COLS]

# Check if TIMESTAMP column exists
if "TIMESTAMP" in df_iot.columns:
    df_iot["TIMESTAMP"] = pd.to_datetime(df_iot["TIMESTAMP"], errors="coerce")
else:
    print("[WARN] TIMESTAMP column missing — simulating daily timestamps...")
    df_iot["TIMESTAMP"] = pd.date_range(
        start="2015-01-01", 
        periods=len(df_iot), 
          freq="min"   # 'D' = daily, 'H' = hourly, 'min' = minutes
    )

df_inspections = df_inspections[df_inspections["INSPECTION DATE"] >= "2015-01-01"]





# =========================
# STEP 3: Clean IoT Data
# =========================
print("[INFO] Cleaning IoT dataset...")



df_iot["TIMESTAMP"] = pd.to_datetime(df_iot["TIMESTAMP"], errors="coerce")
df_iot = df_iot.dropna(subset=["CAMIS"])

df_iot["DATE"] = df_iot["TIMESTAMP"].dt.date
df_iot_daily = df_iot.groupby(["CAMIS","DATE"]).agg({
    "TEMPERATURE_F": "mean",
    "HUMIDITY_PERCENT": "mean",
    "AIR_QUALITY_INDEX": "mean",
    "SURFACE_SCORE": "mean",
    "RISK_FLAG": "first"
}).reset_index()

# =========================
# STEP 4: Merge
# =========================
print("[INFO] Merging inspections with IoT...")

df_inspections["DATE"] = df_inspections["INSPECTION DATE"].dt.date
df_merged = pd.merge(
    df_inspections,
    df_iot_daily,
    on=["CAMIS","DATE"],
    how="left"
)

# =========================
# STEP 5: Handle Missing Values
# =========================
print("[INFO] Imputing missing values...")

# Numeric columns → fill with median
numeric_cols = df_merged.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    median_val = df_merged[col].median()
    df_merged[col] = df_merged[col].fillna(median_val)

# Categorical columns → fill with mode
categorical_cols = df_merged.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    mode_val = df_merged[col].mode().iat[0] if not df_merged[col].mode().empty else "UNKNOWN"
    df_merged[col] = df_merged[col].fillna(mode_val).astype(str).str.strip().str.upper()

# Risk_Flag cleanup
df_merged["RISK_FLAG"] = df_merged["RISK_FLAG"].str.lower()

# =========================
# STEP 6: Save Outputs
# =========================
config.PROCESSED_DIR.mkdir(exist_ok=True, parents=True)

df_merged.to_csv(config.MERGED_IOT_CLEANED, index=False)
print(f"[OK] Pipeline complete → {config.MERGED_IOT_CLEANED}")
