###Convert Your Dataset to SQLite "this one-time script to load the CSV into a SQLite database"

import pandas as pd
import sqlite3

csv_file = "C:/Projects/CIS610/data/processed/merged_inspection_iot_data_cleaned.csv"

#csv_file = "merged_inspection_iot_data_cleaned.csv"
db_file = "nyc_food_safety.db"

chunksize = 100000  # handles large files
conn = sqlite3.connect(db_file)

for chunk in pd.read_csv(csv_file, chunksize=chunksize, low_memory=False):
    chunk.to_sql("inspections", conn, if_exists="append", index=False)

conn.close()
print("✅ Data loaded into SQLite successfully!")
