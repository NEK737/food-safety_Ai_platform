import pandas as pd

def clean_dataset(in_file, out_file):
    """Clean merged IoT + inspection dataset."""
    df = pd.read_csv(in_file, low_memory=False)
    df.drop_duplicates(inplace=True)

    # Fill missing score/grade values
    if "SCORE" in df.columns:
        df["SCORE"] = df["SCORE"].fillna(-1)
    if "GRADE" in df.columns:
        df["GRADE"] = df["GRADE"].fillna("Unknown")

    # Fill missing categorical values
    for col in ["CUISINE DESCRIPTION", "ACTION", "VIOLATION DESCRIPTION", "BORO"]:
        if col in df.columns:
            df[col] = df[col].fillna("Missing")

    # Parse date columns safely
    for col in ["INSPECTION DATE", "GRADE DATE", "RECORD DATE", "Timestamp"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Drop rows without valid restaurant ID
    if "CAMIS" in df.columns:
        df = df[df["CAMIS"].notna()]

    df.to_csv(out_file, index=False)
    return df
