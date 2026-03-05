import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_full_eda(cleaned_file, out_dir="plots/eda"):
    """Run EDA and save plots."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(cleaned_file, low_memory=False)

    # Risk Flag Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x="Risk_Flag", data=df, hue=None, palette="Set2", legend=False)
    plt.title("Risk Flag Distribution")
    plt.savefig(f"{out_dir}/risk_flag_distribution.png")
    plt.close()

    # Scores by IoT Risk
    plt.figure(figsize=(6,4))
    sns.boxplot(x="Risk_Flag", y="SCORE", data=df, hue=None, palette="Set3")
    plt.title("Scores by IoT Risk")
    plt.savefig(f"{out_dir}/scores_by_risk.png")
    plt.close()

    # Correlation Heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(df[["Temperature_F","Humidity_percent",
                    "Air_Quality_Index","Surface_Score","SCORE"]].corr(),
                annot=True, cmap="coolwarm", vmin=-1, vmax=1, center=0)
    plt.title("Correlation Heatmap")
    plt.savefig(f"{out_dir}/correlation_heatmap.png")
    plt.close()

    return True
