# Predictive Food Safety Monitoring System

This project integrates **NYC DOHMH Restaurant Inspection Results** with simulated **IoT sensor data** to build a predictive monitoring system.  
It combines **data science, machine learning, and visualization tools** to classify restaurants into food safety risk categories, display insights on maps, and provide regulators, vendors, and consumers with actionable information.

---

## 📂 Project Structure

CIS610/
│── data/ # Raw & processed datasets
│ ├── nyc_inspections.csv
│ ├── iot_mock_data_full.csv
│ └── merged_inspection_iot_data_full.csv
│
│── scripts/ # Python analysis & modeling
│ ├── iot_simulation.py
│ ├── EDA_FoodSafety_Project.py
│ └── ml_model_dev.py
│
│── app/ # Flask app for visualization
│ └── app.py
│
│── artifacts/ # Saved plots, models, outputs
│ ├── plots/
│ ├── models/
│ └── reports/
│
│── requirements.txt # Dependencies
│── README.md # Project documentation