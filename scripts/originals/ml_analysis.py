import os, gc, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.metrics import roc_curve, auc, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# =========================
# CONFIG
# =========================
#DATA_FILE = "../data/merged_inspection_iot_data_cleaned.csv"   # or your "map_dataset.csv" for quick tests



OUTDIR = Path("artifacts")
OUTDIR.mkdir(exist_ok=True)

# Reduce memory: read only columns we need
USECOLS = [
    "SCORE","GRADE","BORO","CAMIS","INSPECTION DATE","VIOLATION CODE","CUISINE DESCRIPTION",
    "Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","Risk_Flag",
    "Latitude","Longitude","DBA"from pathlib import Path

# Get the absolute path to the directory where this script is located
SCRIPT_DIR = Path(__file__).resolve().parent

# Navigate up to the main project directory (CIS610), then down into 'data'
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "merged_inspection_iot_data_cleaned.csv"

# Optional: Print the path to verify it's correct
print(f"Looking for data file at: {DATA_FILE}")
]

# Optional: sample for faster iteration. Set to None to use all rows.
SAMPLE_N = 150_000

# Random seed
SEED = 42
np.random.seed(SEED)

warnings.filterwarnings("ignore")

# =========================
# LOAD DATA
# =========================
print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data from {DATA_FILE}...")
if not Path(DATA_FILE).exists():
    raise FileNotFoundError(f"{DATA_FILE} not found in {Path.cwd()}")

df = pd.read_csv(
    DATA_FILE,
    usecols=[c for c in USECOLS if c],  # guard
    low_memory=False
)

# Keep only rows with basic essentials
df = df.dropna(subset=["SCORE", "INSPECTION DATE"])

# Date parse & filter to 2015+
df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
df = df.dropna(subset=["INSPECTION DATE"])
df = df[df["INSPECTION DATE"] >= "2015-01-01"].copy()

# Add IoT defaults if missing
for col in ["Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","Risk_Flag"]:
    if col not in df.columns:
        df[col] = np.nan
df["Risk_Flag"] = df["Risk_Flag"].fillna("normal").str.lower()

# Optional sampling for speed
if SAMPLE_N is not None and len(df) > SAMPLE_N:
    df = df.sample(SAMPLE_N, random_state=SEED)
print(f"[OK] Working rows: {len(df):,}")

# =========================
# FEATURE ENGINEERING
# =========================
df["Inspection_Year"] = df["INSPECTION DATE"].dt.year
df["Inspection_Month"] = df["INSPECTION DATE"].dt.month
df["Score_Bad"] = (df["SCORE"] >= 28).astype(int)  # Example binary target: bad if score >= 28 (tweak as needed)

# Target: Use IoT risk label OR the Score_Bad
# 1) Using IoT flag as target (multi-class)
y_multi = df["Risk_Flag"].map({"normal":0, "warning":1, "high":2}).fillna(0).astype(int)

# 2) Using inspection score threshold as binary target
y_binary = df["Score_Bad"].astype(int)

# Candidate features
num_cols = ["Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","SCORE",
            "Inspection_Year","Inspection_Month","Latitude","Longitude"]
cat_cols = ["GRADE","BORO","CUISINE DESCRIPTION","VIOLATION CODE"]

# Clean categories
for c in cat_cols:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.upper()
# Downcast numeric
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# =========================
# QUICK EDA SNAPSHOTS
# =========================
print(f"[{datetime.now().strftime('%H:%M:%S')}] Creating EDA snapshots...")
sns.set(style="whitegrid")

# Score distribution
plt.figure(figsize=(8,5))
sns.histplot(df["SCORE"].dropna(), bins=40)
plt.title("Inspection Score Distribution")
plt.xlabel("Score"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(OUTDIR/"eda_score_dist.png"); plt.close()

# Top violations
if "VIOLATION CODE" in df.columns:
    top_viol = df["VIOLATION CODE"].value_counts().head(15).sort_values()
    plt.figure(figsize=(8,6))
    sns.barplot(x=top_viol.values, y=top_viol.index)
    plt.title("Top 15 Violation Codes")
    plt.xlabel("Count"); plt.ylabel("Violation Code")
    plt.tight_layout(); plt.savefig(OUTDIR/"eda_top_violations.png"); plt.close()

# Correlation (numeric)
corr = df[num_cols].corr(numeric_only=True)
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout(); plt.savefig(OUTDIR/"eda_corr_heatmap.png"); plt.close()

# Hypothesis test: IoT high-risk vs others on SCORE
grp_high = df.loc[df["Risk_Flag"]=="high","SCORE"].dropna()
grp_other = df.loc[df["Risk_Flag"]!="high","SCORE"].dropna()
tstat, pval = stats.ttest_ind(grp_high, grp_other, equal_var=False)
with open(OUTDIR/"stats_hypothesis_test.txt","w") as f:
    f.write("T-test: SCORE (high risk vs others)\n")
    f.write(f"n_high={len(grp_high)}, n_other={len(grp_other)}\n")
    f.write(f"t={tstat:.3f}, p={pval:.6f}\n")
print(f"[OK] Hypothesis test saved: p={pval:.3g}")

# =========================
# MODELING HELPERS
# =========================
def evaluate_model(name, y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    res = {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    if y_proba is not None and len(np.unique(y_true)) == 2:
        auc_val = roc_auc_score(y_true, y_proba[:,1])
        res["auc"] = auc_val
    return res

def save_report_table(results, fname):
    rep = pd.DataFrame(results).sort_values("f1", ascending=False)
    rep.to_csv(OUTDIR/fname, index=False)
    print(rep)
    return rep

# =========================
# BINARY CLASSIFICATION: Predict bad inspection score
# =========================
print(f"[{datetime.now().strftime('%H:%M:%S')}] Binary classification (bad score)...")
X_bin = df[num_cols + cat_cols].copy()

# Simple preprocessing: one-hot encode cats, scale numerics for SVM/MLP
from sklearn.preprocessing import OneHotEncoder
preprocess = ColumnTransformer(
    transformers=[
        ("num","passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False, min_frequency=50), cat_cols),
    ],
    remainder="drop"
)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_bin, y_binary, test_size=0.10, random_state=SEED, stratify=y_binary)

# ---- Random Forest
rf_clf = Pipeline(steps=[
    ("prep", preprocess),
    ("rf", RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_split=4, n_jobs=-1, class_weight="balanced", random_state=SEED
    ))
])
rf_clf.fit(X_train, y_train)
rf_pred = rf_clf.predict(X_test)
rf_proba = None
try:
    rf_proba = rf_clf.predict_proba(X_test)
except Exception:
    pass
rf_res = evaluate_model("RandomForest (binary)", y_test, rf_pred, rf_proba)

# ---- SVM (RBF)
svm_clf = Pipeline(steps=[
    ("prep", preprocess),
    ("scale", StandardScaler(with_mean=False)),  # with_mean=False for sparse compatibility
    ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))
])
svm_clf.fit(X_train, y_train)
svm_pred = svm_clf.predict(X_test)
svm_proba = svm_clf.predict_proba(X_test)
svm_res = evaluate_model("SVM RBF (binary)", y_test, svm_pred, svm_proba)

# ---- MLP
mlp_clf = Pipeline(steps=[
    ("prep", preprocess),
    ("scale", StandardScaler(with_mean=False)),
    ("mlp", MLPClassifier(hidden_layer_sizes=(128,64), activation="relu", max_iter=50, random_state=SEED))
])
mlp_clf.fit(X_train, y_train)
mlp_pred = mlp_clf.predict(X_test)
try:
    mlp_proba = mlp_clf.predict_proba(X_test)
except Exception:
    mlp_proba = None
mlp_res = evaluate_model("MLP (binary)", y_test, mlp_pred, mlp_proba)

# Save metrics
bin_report = save_report_table([rf_res, svm_res, mlp_res], "binary_results.csv")

# Confusion matrix for best model
best_name = bin_report.iloc[0]["model"]
best_pipe = {"RandomForest (binary)": rf_clf, "SVM RBF (binary)": svm_clf, "MLP (binary)": mlp_clf}[best_name]
disp = ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test)
plt.title(f"Confusion Matrix — {best_name}")
plt.tight_layout(); plt.savefig(OUTDIR/"cm_binary.png"); plt.close()

# Feature importance (Random Forest only)
try:
    # Get ohe categories to map feature names (approximate)
    ohe = rf_clf.named_steps["prep"].named_transformers_["cat"]
    num_names = num_cols
    cat_names = list(ohe.get_feature_names_out(cat_cols))
    feature_names = num_names + cat_names
    importances = rf_clf.named_steps["rf"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False).head(30)
    plt.figure(figsize=(8,8))
    sns.barplot(data=fi, x="importance", y="feature")
    plt.title("Top Feature Importances (RF, binary)"); plt.tight_layout()
    plt.savefig(OUTDIR/"rf_feature_importance_binary.png"); plt.close()
    fi.to_csv(OUTDIR/"rf_feature_importance_binary.csv", index=False)
except Exception as e:
    print("[warn] Could not compute RF feature importances:", e)

# =========================
# MULTI-CLASS: Predict IoT risk category (normal/warning/high)
# =========================
print(f"[{datetime.now().strftime('%H:%M:%S')}] Multi-class classification (IoT risk)...")
X_multi = df[num_cols + cat_cols].copy()
y_multi = y_multi  # from earlier

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y_multi, test_size=0.10, random_state=SEED, stratify=y_multi)

rf_multi = Pipeline(steps=[
    ("prep", preprocess),
    ("rf", RandomForestClassifier(
        n_estimators=350, max_depth=None, min_samples_split=4, n_jobs=-1, class_weight="balanced_subsample", random_state=SEED
    ))
])
rf_multi.fit(X_train_m, y_train_m)
pred_m = rf_multi.predict(X_test_m)

# Metrics (macro-avg for multi-class)
acc_m = accuracy_score(y_test_m, pred_m)
prec_m = precision_score(y_test_m, pred_m, average="macro", zero_division=0)
rec_m = recall_score(y_test_m, pred_m, average="macro", zero_division=0)
f1_m = f1_score(y_test_m, pred_m, average="macro", zero_division=0)

multi_report = pd.DataFrame([{
    "model": "RandomForest (multi)",
    "accuracy": acc_m, "precision": prec_m, "recall": rec_m, "f1": f1_m
}])
multi_report.to_csv(OUTDIR/"multiclass_results.csv", index=False)
print(multi_report)

# =========================
# SAVE SUMMARY
# =========================
with open(OUTDIR/"run_summary.txt","w") as f:
    f.write("Analysis summary\n")
    f.write(f"Rows used: {len(df):,}\n")
    f.write(f"Binary best model: {best_name}\n")
    f.write(f"Binary metrics:\n{bin_report.to_string(index=False)}\n")
    f.write("\nMulti-class (RF) metrics:\n")
    f.write(multi_report.to_string(index=False))

print(f"[DONE] Reports & plots saved to: {OUTDIR.resolve()}")
