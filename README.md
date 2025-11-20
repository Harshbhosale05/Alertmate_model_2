# Alertmate Context Safety Model API

FastAPI-based inference service for context-aware safety predictions using XGBoost and Isolation Forest models.

## Features

- **XGBoost Classifier**: Predicts risk probability based on context features
- **Isolation Forest**: Detects anomalous behavior patterns
- **Combined Risk Score**: 80% XGBoost + 20% Anomaly detection
- **RESTful API**: Easy integration with mobile/web applications

## Project Structure

```
Alertmate_model_2/
│
├─ models/
│   ├─ xgb_classifier_model.pkl
│   ├─ isolation_forest_model.pkl
│
├─ main.py
├─ requirements.txt
├─ Dockerfile
├─ .gitignore
└─ README.md
```

## Local Setup

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/Alertmate_model_2.git
cd Alertmate_model_2
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the server**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

4. **Test the API**
- Health check: `http://localhost:8000/health`
- API docs: `http://localhost:8000/docs`

## API Endpoints

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "ok"
}
```

### POST `/predict_context`
Predict safety risk based on context features.

**Request Body:**
```json
{
  "user_id": "user123",
  "lat": 28.6139,
  "lon": 77.2090,
  "dwell_minutes": 15.5,
  "speed_kmh": 5.2,
  "nearby_hospitals": 2,
  "nearby_police": 1,
  "nearby_petrol": 3,
  "nearby_public": 5,
  "route_risk": 0.45,
  "phone_inactive_minutes": 120.0,
  "acceleration_variance": 0.8,
  "gyroscope_variance": 0.6,
  "hour_of_day": 22,
  "is_night": 1,
  "day_of_week": 5,
  "is_isolated_area": 0,
  "distance_to_nearest_hospital_km": 2.5,
  "age": 25,
  "gender": "F",
  "has_conditions": 0
}
```

**Response:**
```json
{
  "xgb_probability": 0.75,
  "xgb_prediction": 1,
  "iso_anomaly_score": 0.62,
  "iso_prediction": 1,
  "combined_risk_score": 0.724,
  "final_prediction": 1,
  "reasons": ["xgboost_high_risk", "isolation_forest_anomaly"],
  "recommended_action": "notify_guardian"
}
```

## Deployment to Render

### Step 1: Push to GitHub

```bash
git init
git add .
git commit -m "Initial context model API"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Alertmate_model_2.git
git push -u origin main
```

### Step 2: Deploy on Render

1. Go to [Render Dashboard](https://dashboard.render.com/)
2. Click **New** → **Web Service**
3. Connect your GitHub repository
4. Configure:
   - **Environment**: Docker
   - **Region**: Choose nearest
   - **Build Command**: _(Leave empty)_
   - **Start Command**: _(Leave empty - Dockerfile handles it)_
   - **Instance Type**: Starter (or Free)

5. Click **Create Web Service**

Render will automatically:
- Build the Docker image
- Install dependencies
- Start the FastAPI server on the assigned port

### Step 3: Test Your Deployment

Once deployed, your API will be available at:
```
https://your-app-name.onrender.com
```

Test endpoints:
- `https://your-app-name.onrender.com/health`
- `https://your-app-name.onrender.com/docs` (Interactive API documentation)

## Feature List (19 features)

The model expects features in this exact order:

1. `lat` - Latitude
2. `lon` - Longitude
3. `dwell_minutes` - Time spent at location
4. `speed_kmh` - Movement speed
5. `nearby_hospitals` - Count of nearby hospitals
6. `nearby_police` - Count of nearby police stations
7. `nearby_petrol` - Count of nearby petrol stations
8. `nearby_public` - Count of nearby public places
9. `route_risk` - Pre-calculated route risk score
10. `phone_inactive_minutes` - Phone inactivity duration
11. `acceleration_variance` - Movement pattern variance
12. `gyroscope_variance` - Device orientation variance
13. `hour_of_day` - Hour (0-23)
14. `is_night` - Night time flag (0/1)
15. `day_of_week` - Day (0-6)
16. `is_isolated_area` - Isolated area flag (0/1)
17. `distance_to_nearest_hospital_km` - Distance to hospital
18. `age` - User age
19. `has_conditions` - Medical conditions flag (0/1)

## Technology Stack

- **FastAPI**: Modern web framework
- **XGBoost**: Gradient boosting classifier
- **Scikit-learn**: Isolation Forest for anomaly detection
- **Joblib**: Model serialization
- **Docker**: Containerization
- **Render**: Cloud deployment platform

## License

MIT License
