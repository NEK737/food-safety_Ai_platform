import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# 1. Load cleaned dataset
# -----------------------
df = pd.read_csv("merged_inspection_iot_data_cleaned.csv", low_memory=False)
print(f"Dataset shape: {df.shape}")
print("\nColumns:", df.columns.tolist())

# -----------------------
# 2. Missing values check
# -----------------------
print("\nMissing values per column:")
print(df.isnull().sum())

# -----------------------
# 3. Summary statistics
# -----------------------
print("\nBasic statistics (numeric only):")
print(df.describe())

# -----------------------
# 4. Distribution of IoT Risk Flags
# -----------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Risk_Flag", data=df, palette="Set2")
plt.title("Distribution of IoT Risk Flags")
plt.savefig("plots/risk_flag_distribution.png")
plt.show()

# -----------------------
# 5. Average inspection score by IoT Risk Flag
# -----------------------
plt.figure(figsize=(6,4))
sns.boxplot(x="Risk_Flag", y="SCORE", data=df, palette="Set3")
plt.title("Inspection Scores by IoT Risk Category")
plt.savefig("plots/scores_by_risk.png")
plt.show()

# -----------------------
# 6. Most common violations
# -----------------------
top_violations = df["VIOLATION DESCRIPTION"].value_counts().head(10)
plt.figure(figsize=(8,5))
sns.barplot(x=top_violations.values, y=top_violations.index, palette="viridis")
plt.title("Top 10 Most Common Violations")
plt.savefig("plots/top_violations.png")
plt.show()

# -----------------------
# 7. Trends over time (post-2015)
# -----------------------
if "INSPECTION DATE" in df.columns:
    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df_filtered = df[df["INSPECTION DATE"].dt.year >= 2015]
    monthly_scores = df_filtered.groupby(df_filtered["INSPECTION DATE"].dt.to_period("M"))["SCORE"].mean()

    plt.figure(figsize=(12,5))
    monthly_scores.plot(kind="line", marker="o", color="darkred")
    plt.title("Average Inspection Score by Month (2015+)")
    plt.xlabel("Month")
    plt.ylabel("Average Score")
    plt.savefig("plots/avg_score_by_month.png")
    plt.show()

# -----------------------
# 8. Correlation heatmap
# -----------------------
plt.figure(figsize=(8,6))
sns.heatmap(df[["Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score","SCORE"]].corr(),
            annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap (IoT vs Inspection Scores)")
plt.savefig("plots/correlation_heatmap.png")
plt.show()

print("\nEDA complete. Charts saved in 'plots/' folder.")
