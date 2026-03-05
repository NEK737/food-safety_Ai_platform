import pandas as pd

def build_map_dataset(cleaned_file, out_file="data/map_dataset.csv",
                      sample_per_chunk=50000, chunksize=250000):
    """Slim dataset for Flask map visualization."""
    USECOLS = [
        "Latitude","Longitude","BORO","GRADE","Risk_Flag","SCORE",
        "DBA","CUISINE DESCRIPTION","INSPECTION DATE",
        "Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score"
    ]

    first = True
    rows_kept = 0
    for chunk in pd.read_csv(cleaned_file, usecols=USECOLS,
                             chunksize=chunksize, low_memory=False):
        chunk = chunk.dropna(subset=["Latitude","Longitude"])
        if sample_per_chunk and len(chunk) > sample_per_chunk:
            chunk = chunk.sample(sample_per_chunk, random_state=42)
        chunk.to_csv(out_file, mode="a", index=False, header=first)
        first = False; rows_kept += len(chunk)
    return out_file
