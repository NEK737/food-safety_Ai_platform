from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os

# Paths to pipeline outputs
MODEL_PATH = "models/random_forest.pkl"
MAP_DATASET = "data/map_dataset.csv"

app = Flask(__name__)

# -----------------------
# Home
# -----------------------
@app.route("/")
def index():
    return render_template("index.html")

# -----------------------
# Prediction Endpoint
# -----------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Example prediction endpoint.
    Expects JSON with features: temperature, humidity, air_quality, surface_score
    """
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return jsonify({"error": "Model not trained yet. Run main.py first."}), 500

    data = request.get_json(force=True)
    features = [[
        data.get("temperature", 72),
        data.get("humidity", 45),
        data.get("air_quality", 50),
        data.get("surface_score", 90)
    ]]

    prediction = model.predict(features)[0]
    return jsonify({"prediction": str(prediction)})

# -----------------------
# Map Data Endpoint
# -----------------------
@app.route("/mapdata", methods=["GET"])
def mapdata():
    """
    Serve slimmed dataset for visualization.
    """
    if not os.path.exists(MAP_DATASET):
        return jsonify({"error": "Map dataset not found. Run main.py first."}), 500

    df = pd.read_csv(MAP_DATASET)
    sample = df.head(500).to_dict(orient="records")  # limit to avoid huge payload
    return jsonify(sample)

# -----------------------
# Run app
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)
