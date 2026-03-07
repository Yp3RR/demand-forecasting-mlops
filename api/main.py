from fastapi import FastAPI
import joblib

app = FastAPI(title="Demand Forecasting API")

model = joblib.load('models/random_forest_model.pkl')

@app.get("/")
def home():
    return {
        "message": "Demand Forecasting API",
        "status": "Model loaded successfully",
        "note": "Full prediction endpoint requires feature engineering - see notebooks"
    }

@app.get("/model-info")
def model_info():
    return {
        "model_type": "Random Forest",
        "features_required": model.n_features_in_,
        "note": "This is a simplified API for demonstration"
    }