import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# -----------------------
# Load NYC Inspection Dataset
# -----------------------
# Download from: https://catalog.data.gov/dataset/dohmh-new-york-city-restaurant-inspection-results
nyc_df = pd.read_csv("DOHMH_New_York_City_Restaurant_Inspection_Results.csv")

# Keep ALL unique CAMIS IDs
unique_camis = nyc_df['CAMIS'].drop_duplicates().tolist()

# -----------------------
# Simulation Parameters
# -----------------------
readings_per_restaurant = 10
start_date = datetime(2025, 8, 1)
end_date = datetime(2025, 8, 14)

# -----------------------
# Helper: Random datetime generator
# -----------------------
def random_datetime(start, end):
    return start + timedelta(
        seconds=random.randint(0, int((end - start).total_seconds()))
    )

# -----------------------
# Simulate IoT Readings
# -----------------------
iot_data = []
for camis in unique_camis:
    for _ in range(readings_per_restaurant):
        timestamp = random_datetime(start_date, end_date)
        temperature = round(np.random.normal(loc=72, scale=5), 1)   # °F
        humidity = round(np.random.normal(loc=45, scale=10), 1)     # %
        air_quality = round(np.random.normal(loc=50, scale=15), 1)  # AQI
        surface_score = round(np.random.uniform(60, 100), 1)        # cleanliness index

        # Risk classification
        if surface_score < 70 or temperature > 85:
            risk_flag = "high"
        elif surface_score < 80 or temperature > 80:
            risk_flag = "warning"
        else:
            risk_flag = "normal"

        iot_data.append([
            camis,
            timestamp,
            temperature,
            humidity,
            air_quality,
            surface_score,
            risk_flag
        ])

iot_columns = [
    "CAMIS",
    "Timestamp",
    "Temperature_F",
    "Humidity_percent",
    "Air_Quality_Index",
    "Surface_Score",
    "Risk_Flag"
]
iot_df = pd.DataFrame(iot_data, columns=iot_columns)

# -----------------------
# Merge with NYC Data
# -----------------------
merged_df = pd.merge(iot_df, nyc_df, on="CAMIS", how="left")

# -----------------------
# Save Final Dataset
# -----------------------
iot_df.to_csv("iot_mock_data_full.csv", index=False)
merged_df.to_csv("merged_inspection_iot_data_full.csv", index=False)

print(f"Simulation complete for {len(unique_camis)} restaurants.")
print("IoT-only data saved as iot_mock_data_full.csv")
print("Merged dataset saved as merged_inspection_iot_data_full.csv")
print(merged_df.head())
