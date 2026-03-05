# Run once to create a slim CSV for the Flask app
import pandas as pd

SRC = "merged_inspection_iot_data_cleaned.csv"       # big file
DST = "map_dataset.csv"                               # small file for Flask

USECOLS = [
    "Latitude","Longitude","BORO","GRADE","Risk_Flag","SCORE",
    "DBA","CUISINE DESCRIPTION","INSPECTION DATE",
    "Temperature_F","Humidity_percent","Air_Quality_Index","Surface_Score"
]

CHUNKSIZE = 250_000
SAMPLE_PER_CHUNK = 50_000      # reduce if still heavy; set None to take all

first = True
rows_kept = 0
for chunk in pd.read_csv(SRC, usecols=USECOLS, chunksize=CHUNKSIZE, low_memory=False):
    # keep only rows with coordinates
    chunk = chunk.dropna(subset=["Latitude","Longitude"])
    # optional: filter to recent period if your file spans many years
    # chunk = chunk[chunk["INSPECTION DATE"] >= "2018-01-01"]

    if SAMPLE_PER_CHUNK:
        if len(chunk) > SAMPLE_PER_CHUNK:
            chunk = chunk.sample(SAMPLE_PER_CHUNK, random_state=42)

    chunk.to_csv(DST, mode="a", index=False, header=first)
    first = False
    rows_kept += len(chunk)
    print(f"Appended {len(chunk):,} rows (total {rows_kept:,})")

print(f"✅ Done. Wrote slim map file → {DST}")
