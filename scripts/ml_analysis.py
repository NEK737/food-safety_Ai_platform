"""
ml_analysis.py
----------------
Improved Machine Learning analysis for predictive food safety monitoring.
Includes RF, SVM, MLP, and XGBoost, with ROC/AUC, confusion matrices,
and feature importance visualizations.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ML / preprocessing imports
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.impute import SimpleImputer
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_validate
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

# ------------------------
# Import project config
# ------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))  # Add CIS610 root
import config

sns.set_style(config.PLOT_STYLE)

# ------------------------
# FAST MODE CONFIG
# ------------------------
FAST_MODE = True   # 👉 set False for full training

# ------------------------
# LOAD DATA
# ------------------------
print(f"Loading dataset from {config.DATA_FILE}...")
df = pd.read_csv(config.DATA_FILE, low_memory=False)

missing_cols = [c for c in config.MERGED_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"These columns are missing from dataset: {missing_cols}")

df = df[config.MERGED_COLS]
print(f"[OK] Loaded dataset with {df.shape[0]:,} rows and {df.shape[1]} columns")

# Basic cleaning
df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
df = df[df["INSPECTION DATE"] >= "2015-01-01"].copy()

# Binary target: bad score if >=28
df["Score_Bad"] = (df["SCORE"] >= 28).astype(int)

# =========================
# FEATURES + TARGET
# =========================
num_cols = ["SCORE", "TEMPERATURE_F", "HUMIDITY_PERCENT", "AIR_QUALITY_INDEX", "SURFACE_SCORE"]
cat_cols = ["BORO", "CUISINE DESCRIPTION", "GRADE", "RISK_FLAG"]

X = df[num_cols + cat_cols]
y = df["Score_Bad"]

if FAST_MODE:
    print("[FAST MODE] Using 5,000 rows sample for speed")
    X, y = X.sample(5000, random_state=42), y.sample(5000, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.10, random_state=config.SEED, stratify=y
)

# =========================
# PREPROCESSING
# =========================
ohe_args = {"handle_unknown": "ignore", "min_frequency": 50}
if sklearn.__version__ >= "1.2":
    ohe_args["sparse_output"] = False
else:
    ohe_args["sparse"] = False

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(**ohe_args))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols),
    ]
)

# =========================
# MODELS
# =========================
results = []
plots_dir = Path("plots/ml")
plots_dir.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_and_save(model, name, X_train, y_train, X_test, y_test):
    """Fit model, evaluate, save metrics, confusion matrix, ROC curve, and pickle."""
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba) if proba is not None else np.nan

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "AUC": auc
    })

    # Confusion Matrix
    disp = ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"Confusion Matrix - {name}")
    plt.savefig(plots_dir / f"cm_{name.replace(' ','_')}.png")
    plt.close()

    # ROC Curve
    if proba is not None:
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.title(f"ROC Curve - {name}")
        plt.savefig(plots_dir / f"roc_{name.replace(' ','_')}.png")
        plt.close()

    # Save model
    joblib.dump(model, MODELS_DIR / f"{name.replace(' ','_').lower()}.pkl")

# Random Forest
rf = Pipeline([("prep", preprocessor), ("rf", RandomForestClassifier(n_estimators=200, random_state=config.SEED))])
evaluate_and_save(rf, "Random Forest", X_train, y_train, X_test, y_test)

# SVM
svm = Pipeline([("prep", preprocessor), ("svm", SVC(kernel="rbf", probability=True, random_state=config.SEED))])
evaluate_and_save(svm, "SVM RBF", X_train, y_train, X_test, y_test)

# MLP
mlp = Pipeline([("prep", preprocessor), ("mlp", MLPClassifier(hidden_layer_sizes=(128,64), max_iter=200, random_state=config.SEED))])
evaluate_and_save(mlp, "MLP", X_train, y_train, X_test, y_test)

# XGBoost
xgb_clf = Pipeline([("prep", preprocessor), ("xgb", xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=config.SEED))])
evaluate_and_save(xgb_clf, "XGBoost", X_train, y_train, X_test, y_test)


# =========================
# RESULTS
# =========================
results_df = pd.DataFrame(results)
print("\n=== MODEL RESULTS ===")
print(results_df)

out_path = Path("logs/ml_results.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(out_path, index=False)
print(f"[OK] Results saved -> {out_path}")




# =====================================
# Cross-Validation Setup
# =====================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

# Models to evaluate
models = {
    "Random Forest": RandomForestClassifier(random_state=config.SEED, n_estimators=200),
    "SVM RBF": SVC(kernel="rbf", probability=True, random_state=config.SEED),
    "MLP": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=200, random_state=config.SEED)
}

# Metrics we want
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "auc": "roc_auc"
}

# Collect results
summary_rows = []
for name, model in models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, return_train_score=False)
    
    # Build summary row for each metric
    for metric in scoring.keys():
        values = scores[f"test_{metric}"]
        summary_rows.append({
            "Model": name,
            "Metric": metric.upper(),
            "Min": round(values.min(), 3),
            "Mean": round(values.mean(), 3),
            "Max": round(values.max(), 3)
        })

# Convert to DataFrame
summary_df = pd.DataFrame(summary_rows)

# Save to CSV
out_path = Path("logs") / "cv_summary.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
summary_df.to_csv(out_path, index=False)

print("=== Cross-Validation Summary ===")
print(summary_df)
print(f"[OK] CV results saved → {out_path}")

print(f"[OK] Confusion matrix saved -> {plots_dir / 'cm_rf.png'}")
print("[OK] Random Forest model saved -> models/random_forest.pkl")
