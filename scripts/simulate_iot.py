import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def simulate_iot_and_merge(nyc_file, out_iot, out_merged,
                           readings_per_restaurant=10,
                           start_date=datetime(2025, 8, 1),
                           end_date=datetime(2025, 8, 14)):
    """Simulate IoT data and merge with NYC inspections."""
    nyc_df = pd.read_csv(nyc_file)
    unique_camis = nyc_df['CAMIS'].drop_duplicates().tolist()

    def random_datetime(start, end):
        return start + timedelta(
            seconds=random.randint(0, int((end - start).total_seconds()))
        )

    iot_data = []
    for camis in unique_camis:
        for _ in range(readings_per_restaurant):
            timestamp = random_datetime(start_date, end_date)
            temperature = round(np.random.normal(72, 5), 1)
            humidity = round(np.random.normal(45, 10), 1)
            air_quality = round(np.random.normal(50, 15), 1)
            surface_score = round(np.random.uniform(60, 100), 1)

            if surface_score < 70 or temperature > 85:
                risk_flag = "high"
            elif surface_score < 80 or temperature > 80:
                risk_flag = "warning"
            else:
                risk_flag = "normal"

            iot_data.append([camis, timestamp, temperature, humidity,
                             air_quality, surface_score, risk_flag])

    iot_df = pd.DataFrame(iot_data, columns=[
        "CAMIS","Timestamp","Temperature_F","Humidity_percent",
        "Air_Quality_Index","Surface_Score","Risk_Flag"
    ])
    merged_df = pd.merge(iot_df, nyc_df, on="CAMIS", how="left")
    iot_df.to_csv(out_iot, index=False)
    merged_df.to_csv(out_merged, index=False)
    return merged_df
