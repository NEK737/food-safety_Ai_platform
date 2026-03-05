import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# Load processed dataset
df = pd.read_csv("C:/Projects/CIS610/data/processed/merged_inspection_iot_data_cleaned.csv")

# Define numeric + categorical features
num_cols = ["SCORE", "TEMPERATURE_F", "HUMIDITY_PERCENT", "AIR_QUALITY_INDEX", "SURFACE_SCORE"]
cat_cols = ["BORO", "CUISINE DESCRIPTION", "GRADE", "RISK_FLAG"]

# Target variable
target = "SCORE"
X = df[num_cols + cat_cols]
y = df[target]

# Preprocessing
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", ))
])
preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols)
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# Models
models = {
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM RBF": SVR(kernel="rbf"),
    "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
}

# Collect RMSE stats
results = []
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train,
                             cv=3, scoring="neg_root_mean_squared_error")
    rmse_scores = -scores
    results.append({
        "Model": name,
        "Min": np.min(rmse_scores),
        "Mean": np.mean(rmse_scores),
        "Max": np.max(rmse_scores)
    })

# Save or print results
results_df = pd.DataFrame(results)
print("\n=== RMSE Results ===")
print(results_df.to_string(index=False))
