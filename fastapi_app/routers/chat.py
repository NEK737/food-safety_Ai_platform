from fastapi import APIRouter, Request
import random
import pandas as pd
import joblib
import os

router = APIRouter()

# ✅ Load data and model (same as before)
DATA_PATH = r"C:\Projects\CIS610\data\processed\merged_inspection_iot_data_cleaned.csv"
MODEL_PATH = r"C:\Projects\CIS610\models\random_forest.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Chat model loaded successfully")
except Exception as e:
    print(f"❌ Error loading chat model: {e}")
    model = None

try:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"✅ Dataset loaded successfully: {len(df)} rows")
except Exception as e:
    print(f"❌ Error loading chat dataset: {e}")
    df = pd.DataFrame()

@router.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    role = data.get("role", "consumer")
    message = data.get("message", "").lower()
    facility_id = data.get("facility_id", None)

    print(f"💬 {role} asked: {message}")

    # Default message
    reply = "I’m not sure, could you clarify your question?"

    # Case 1: General safety query
    if "safe" in message:
        if facility_id:
            facility = df[df["CAMIS"] == facility_id]
            if not facility.empty:
                name = facility["DBA"].values[0]
                score = facility["SCORE"].values[0]
                grade = facility["GRADE"].values[0]
                boro = facility["BORO"].values[0]
                risk = facility["RISK_FLAG"].values[0]

                reply = (
                    f"{name} in {boro} has a {grade} grade "
                    f"and a recent inspection score of {score}. "
                    f"The AI model classifies its risk as **{risk}**."
                )
            else:
                reply = "I couldn’t find inspection details for that facility."
        else:
            reply = "Please click on a restaurant marker and ask again."

    # Case 2: General help
    elif "hello" in message or "hi" in message:
        reply = "Hello! You can ask about any restaurant’s safety rating."

    # Case 3: Default fallback
    else:
        reply = "You can ask me about restaurant safety, grades, or AI risk levels."

    return {"reply": reply}
