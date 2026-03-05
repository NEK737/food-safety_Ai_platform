import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


# -----------------------
# Helpers
# -----------------------
def evaluate_model(name, y_true, y_pred, y_proba=None):
    """Return accuracy, precision, recall, f1 (+ AUC for binary)."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    res = {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

    if y_proba is not None and len(np.unique(y_true)) == 2:
        res["auc"] = roc_auc_score(y_true, y_proba[:, 1])

    return res


def save_report_table(results, fname, outdir):
    """Save model results to CSV."""
    rep = pd.DataFrame(results).sort_values("f1", ascending=False)
    rep.to_csv(Path(outdir) / fname, index=False)
    return rep


# -----------------------
# Main Pipeline
# -----------------------
def run_models(cleaned_file, out_dir="artifacts", model_dir="models"):
    """
    Train ML models (RF, SVM, MLP) on cleaned dataset.
    Saves reports, plots, and the best model for serving.
    """

    Path(out_dir).mkdir(exist_ok=True)
    Path(model_dir).mkdir(exist_ok=True)

    df = pd.read_csv(cleaned_file, low_memory=False)

    # --- Preprocessing ---
    df = df.dropna(subset=["SCORE", "INSPECTION DATE"])
    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df = df[df["INSPECTION DATE"] >= "2015-01-01"]

    for col in ["Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","Risk_Flag"]:
        if col not in df.columns:
            df[col] = np.nan
    df["Risk_Flag"] = df["Risk_Flag"].fillna("normal").str.lower()

    df["Inspection_Year"] = df["INSPECTION DATE"].dt.year
    df["Inspection_Month"] = df["INSPECTION DATE"].dt.month
    # ============================================================
    # OPTION A (NO-LEAKAGE): Rule-based label, but DO NOT use
    # SCORE/GRADE/VIOLATION fields as model inputs.
    # ============================================================

    threshold = 28  # keep your original threshold (adjust if needed)

    # Rule-based risk label (1 = High Risk, 0 = Low Risk)
    # - "approximately" and "departmental data" framing is for letters, not code;
    #   in code we implement the rule deterministically.
    df["Risk_Label"] = (
        (df["SCORE"] >= threshold) |
        (df["GRADE"].astype(str).str.upper().isin(["C", "D"]))
    ).astype(int)

    # Binary target
    y_binary = df["Risk_Label"]cat_cols = ["GRADE","BORO","CUISINE DESCRIPTION","VIOLATION CODE"]
    
    # Features (NO leakage): IoT + time + location only
    num_cols = [
        "Temperature_F",
        "Humidity_percent",
        "Air_Quality_Index",
        "Surface_Score",
        "Inspection_Year",
        "Inspection_Month",
        "Latitude",
        "Longitude",
    ]

    # Keep BORO only if you want a light geographic category (optional)
    cat_cols = ["BORO"]
            df[c] = df[c].astype(str).str.strip().str.upper()
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # -----------------------
    # EDA snapshots
    # -----------------------
    sns.set(style="whitegrid")

    # Score distribution
    plt.figure(figsize=(8,5))
    sns.histplot(df["SCORE"].dropna(), bins=40, hue=None, color="steelblue")
    plt.title("Inspection Score Distribution")
    plt.savefig(Path(out_dir)/"eda_score_dist.png"); plt.close()

    # Correlation heatmap
    corr = df[num_cols].corr(numeric_only=True)
    plt.figure(figsize=(8,6))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.savefig(Path(out_dir)/"eda_corr_heatmap.png"); plt.close()

    # T-test: high risk vs others
    grp_high = df.loc[df["Risk_Flag"]=="high","SCORE"].dropna()
    grp_other = df.loc[df["Risk_Flag"]!="high","SCORE"].dropna()
    if not grp_high.empty and not grp_other.empty:
        tstat, pval = stats.ttest_ind(grp_high, grp_other, equal_var=False)
        with open(Path(out_dir)/"stats_hypothesis_test.txt","w") as f:
            f.write(f"T-test high vs others: t={tstat:.3f}, p={pval:.6f}\n")

    # -----------------------
    # Modeling
    # -----------------------
    preprocess = ColumnTransformer(
        transformers=[
            ("num","passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False, min_frequency=50), cat_cols)
        ],
        remainder="drop"
    )

    # ---- Binary classification
    X_bin = df[num_cols+cat_cols].copy()
    X_train, X_test, y_train, y_test = train_test_split(X_bin, y_binary,
                                                        test_size=0.1, stratify=y_binary,
                                                        random_state=42)

    results = []

    # Random Forest
    rf_clf = Pipeline([
        ("prep", preprocess),
        ("rf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    rf_clf.fit(X_train, y_train)
    rf_pred = rf_clf.predict(X_test)
    rf_proba = rf_clf.predict_proba(X_test)
    results.append(evaluate_model("RandomForest (binary)", y_test, rf_pred, rf_proba))

    # SVM
    svm_clf = Pipeline([
        ("prep", preprocess),
        ("scale", StandardScaler(with_mean=False)),
        ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))
    ])
    svm_clf.fit(X_train, y_train)
    svm_pred = svm_clf.predict(X_test)
    svm_proba = svm_clf.predict_proba(X_test)
    results.append(evaluate_model("SVM RBF (binary)", y_test, svm_pred, svm_proba))

    # MLP
    mlp_clf = Pipeline([
        ("prep", preprocess),
        ("scale", StandardScaler(with_mean=False)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(128,64), max_iter=50, random_state=42))
    ])
    mlp_clf.fit(X_train, y_train)
    mlp_pred = mlp_clf.predict(X_test)
    try:
        mlp_proba = mlp_clf.predict_proba(X_test)
    except Exception:
        mlp_proba = None
    results.append(evaluate_model("MLP (binary)", y_test, mlp_pred, mlp_proba))

    bin_report = save_report_table(results, "binary_results.csv", out_dir)

    # -----------------------
    # Save Best Binary Model
    # -----------------------
    best_name = bin_report.iloc[0]["model"]
    best_pipe = {"RandomForest (binary)": rf_clf,
                 "SVM RBF (binary)": svm_clf,
                 "MLP (binary)": mlp_clf}[best_name]

    joblib.dump(best_pipe, Path(model_dir) / "best_model.pkl")
    print(f"✅ Saved best binary model ({best_name}) to {model_dir}/best_model.pkl")

    # Confusion Matrix
    disp = ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.savefig(Path(out_dir)/"cm_binary.png"); plt.close()

    # -----------------------
    # Multi-class classification (RF only)
    # -----------------------
    X_multi = df[num_cols+cat_cols].copy()
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
        X_multi, y_multi, test_size=0.1, stratify=y_multi, random_state=42
    )

    rf_multi = Pipeline([
        ("prep", preprocess),
        ("rf", RandomForestClassifier(
            n_estimators=350, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ))
    ])
    rf_multi.fit(X_train_m, y_train_m)
    pred_m = rf_multi.predict(X_test_m)

    acc_m = accuracy_score(y_test_m, pred_m)
    prec_m = precision_score(y_test_m, pred_m, average="macro", zero_division=0)
    rec_m = recall_score(y_test_m, pred_m, average="macro", zero_division=0)
    f1_m = f1_score(y_test_m, pred_m, average="macro", zero_division=0)

    multi_report = pd.DataFrame([{
        "model": "RandomForest (multi)",
        "accuracy": acc_m, "precision": prec_m, "recall": rec_m, "f1": f1_m
    }])
    multi_report.to_csv(Path(out_dir)/"multiclass_results.csv", index=False)

    # Summary file
    with open(Path(out_dir)/"run_summary.txt","w") as f:
        f.write("Binary classification results:\n")
        f.write(bin_report.to_string(index=False))
        f.write("\n\nMulti-class results:\n")
        f.write(multi_report.to_string(index=False))

    return {"binary": bin_report.to_dict(orient="records"),
            "multi": multi_report.to_dict(orient="records")}
