import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(title="Calorie Burnt Predictor")

# Load model once at startup
MODEL_PATH = "model/model.joblib"
if os.path.exists(MODEL_PATH):
    pipeline_bundle = joblib.load(MODEL_PATH)
    scaler = pipeline_bundle["scaler"]  #Unpacking
    model = pipeline_bundle["model"]#Model Got Ready
else:
    scaler, model = None, None

class CalorieRequest(BaseModel):  #For Validation Of Input Data
    Gender: int = Field(..., ge=0, le=1)
    Height: float = Field(..., ge=120.0, le=220.0)
    Weight: float = Field(..., ge=30.0, le=200.0)
    Duration: float = Field(..., ge=1.0, le=150.0)
    Heart_Rate: float = Field(..., ge=40.0, le=220.0)
    Age_Group: int = Field(..., ge=1, le=4)

@app.get("/health") #To check : Server is up or not
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
async def predict(payload: CalorieRequest):
    if not model:
        raise HTTPException(status_code=500, detail="Model artifact missing.")
    
    input_df = pd.DataFrame([{
        "Gender": payload.Gender, "Height": payload.Height, "Weight": payload.Weight,
        "Duration": payload.Duration, "Heart_Rate": payload.Heart_Rate, "Age_Group": payload.Age_Group
    }])
    
    # Log inputs for Stage 8 Audit Logs
    os.makedirs("logs", exist_ok=True)
    with open("logs/predictions.log", "a") as f:
        f.write(input_df.to_json(orient='records') + "\n")

    features_scaled = scaler.transform(input_df)
    prediction = model.predict(features_scaled)[0]
    
    tips = ["Drink 500ml of water to rehydrate."]
    if payload.Heart_Rate > 140:
        tips.append("High-intensity zone detected. Great cardio effort!")
    else:
        tips.append("Sustainable aerobic fat-burning zone maintained.")

    return {"predicted_calories": round(float(prediction), 2), "feedback_tips": tips}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
