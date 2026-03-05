"""
config.py
Central configuration for CIS610 Food Safety Project.

This file stores:
1. Project paths (data, models, artifacts, etc.)
2. Dataset settings (columns, sampling, thresholds)
3. Machine Learning parameters (seeds, model hyperparameters)
4. Plot settings
So that all scripts (pipeline, EDA, ML analysis, app) can import from here
instead of hardcoding values.
"""

from pathlib import Path

# =========================
# PROJECT PATHS
# =========================

#from pathlib import Path

# Point two levels up (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

# Dataset files
RAW_INSPECTIONS = RAW_DIR / "DOHMH_New_York_City_Restaurant_Inspection_Results.csv"
RAW_IOT = RAW_DIR / "iot_mock_data.csv"
MERGED_PIPELINE = PROCESSED_DIR / "merged_pipeline_data.csv"
MERGED_IOT_CLEANED = PROCESSED_DIR / "merged_inspection_iot_data_cleaned.csv"

# Default file
DATA_FILE = MERGED_IOT_CLEANED


# =========================
# DATA SETTINGS
# =========================



# Columns expected in the raw inspections dataset
INSPECTION_COLS = [
    "CAMIS","DBA","BORO","CUISINE DESCRIPTION","INSPECTION DATE",
    "VIOLATION CODE","SCORE","GRADE",
    "LATITUDE","LONGITUDE","LOCATION POINT1"
]

# Columns expected in the merged (inspection + IoT) dataset
MERGED_COLS = [
    "CAMIS","DBA","BORO","CUISINE DESCRIPTION","INSPECTION DATE",
    "VIOLATION CODE","SCORE","GRADE",
    "LATITUDE","LONGITUDE","LOCATION POINT1",
    "DATE","TEMPERATURE_F","HUMIDITY_PERCENT",
    "AIR_QUALITY_INDEX","SURFACE_SCORE","RISK_FLAG"
]


USECOLS = [
    "CAMIS","DBA","BORO","CUISINE DESCRIPTION","INSPECTION DATE",
    "VIOLATION CODE","SCORE","GRADE","LATITUDE","LONGITUDE","LOCATION POINT1","date",
    "Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","Risk_Flag"
]

# Sampling for faster dev (set to None to use full dataset)
SAMPLE_N = 150_000

# =========================
# MACHINE LEARNING CONFIG
# =========================

SEED = 42            # Random seed for reproducibility
TRAIN_SIZE = 0.9     # 90% training data
TEST_SIZE = 0.1      # 10% test data
CV_FOLDS = 10        # Cross-validation folds

# Binary classification: inspection considered "bad" if score >= threshold
BAD_SCORE_THRESHOLD = 28

# =========================
# MODEL HYPERPARAMETERS
# =========================

# Random Forest (baseline model)
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 4,
    "n_jobs": -1,
    "class_weight": "balanced",
    "random_state": SEED,
}

# Support Vector Machine
SVM_PARAMS = {
    "kernel": "rbf",
    "probability": True,
    "class_weight": "balanced",
    "random_state": SEED,
}

# Multi-Layer Perceptron (Neural Network)
MLP_PARAMS = {
    "hidden_layer_sizes": (128, 64),  # Two hidden layers
    "activation": "relu",
    "max_iter": 50,                   # Increase for production training
    "random_state": SEED,
}

# =========================
# PLOTTING SETTINGS
# =========================

PLOT_STYLE = "whitegrid"   # Seaborn style
PLOT_SIZE = (8, 6)         # Default figure size

# Plotting / Visualization defaults
PLOT_STYLE = "whitegrid"   # options: "whitegrid", "darkgrid", "white", "dark", "ticks"
PLOT_PALETTE = "Set2"      # optional: default seaborn palette
