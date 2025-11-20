# main.py

import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Constants
MODEL_DIR = "models"

# Load models
xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgb_classifier_model.pkl"))
iso_model = joblib.load(os.path.join(MODEL_DIR, "isolation_forest_model.pkl"))

# FastAPI instance
app = FastAPI(title="Context Safety Model API")

# Input schema
class ContextPayload(BaseModel):
    user_id: str
    lat: float
    lon: float
    dwell_minutes: float
    speed_kmh: float

    nearby_hospitals: int
    nearby_police: int
    nearby_petrol: int
    nearby_public: int

    route_risk: float
    phone_inactive_minutes: float
    acceleration_variance: float
    gyroscope_variance: float

    hour_of_day: int
    is_night: int
    day_of_week: int

    is_isolated_area: int
    distance_to_nearest_hospital_km: float

    age: int
    gender: str = "M"
    has_conditions: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_context")
def predict_context(payload: ContextPayload):
    try:
        feature_list = [
            payload.lat,
            payload.lon,
            payload.dwell_minutes,
            payload.speed_kmh,
            payload.nearby_hospitals,
            payload.nearby_police,
            payload.nearby_petrol,
            payload.nearby_public,
            payload.route_risk,
            payload.phone_inactive_minutes,
            payload.acceleration_variance,
            payload.gyroscope_variance,
            payload.hour_of_day,
            payload.is_night,
            payload.day_of_week,
            payload.is_isolated_area,
            payload.distance_to_nearest_hospital_km,
            payload.age,
            payload.has_conditions
        ]

        X = np.array(feature_list).reshape(1, -1)

        # XGBoost probability
        xgb_prob = float(xgb_model.predict_proba(X)[0][1])
        xgb_pred = int(xgb_prob >= 0.5)

        # Isolation forest anomaly score (normalized)
        iso_score = float(-iso_model.score_samples(X)[0])  # higher = more anomaly
        iso_pred = int(iso_model.predict(X)[0] == -1)

        # Combine (80% XGB + 20% anomaly)
        combined_risk = 0.8 * xgb_prob + 0.2 * iso_score
        final_pred = 1 if combined_risk > 0.5 else 0

        reason_list = []
        if xgb_pred == 1:
            reason_list.append("xgboost_high_risk")
        if iso_pred == 1:
            reason_list.append("isolation_forest_anomaly")

        return {
            "xgb_probability": xgb_prob,
            "xgb_prediction": xgb_pred,

            "iso_anomaly_score": iso_score,
            "iso_prediction": iso_pred,

            "combined_risk_score": combined_risk,
            "final_prediction": final_pred,
            "reasons": reason_list,
            "recommended_action": "notify_guardian" if final_pred == 1 else "safe"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
