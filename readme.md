# Retail Demand Forecasting with MLOps

End-to-end machine learning system for predicting weekly retail sales.

## Problem Statement

Retail inventory management suffers from inaccurate demand forecasting, leading to overstocking and stockouts. This system predicts weekly sales at store-department level.

## Business Impact

- Prediction Accuracy: MAE of $32
- Enables optimal inventory allocation
- Handles 45 stores, 80+ departments

## Tech Stack

**ML**: Python, Pandas, Scikit-learn, XGBoost  
**Deployment**: FastAPI, Streamlit

## Model Performance

| Model | MAE | RMSE |
|-------|-----|------|
| Linear Regression | $1,400 | $2,800 |
| XGBoost | $277 | $718 |
| Random Forest | **$32** | **$181** |

## Quick Start
```bash
git clone https://github.com/Yp3RR/demand-forecasting-mlops.git
cd demand-forecasting-mlops
pip install -r requirements.txt
uvicorn api.main:app --reload
```

## Key Features

- Lag features (1, 2, 7, 14 weeks)
- Rolling averages (7, 14, 28 days)
- Time features (month, week, day)
- External factors (temperature, CPI, unemployment)

## Author

Yash Patil - BITS Pilani
