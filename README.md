# demand-forecasting-mlops

End-to-end retail demand forecasting system with XGBoost, FastAPI and Streamlit



\# 🛒 Retail Demand Forecasting with MLOps



End-to-end machine learning system for predicting weekly retail sales using historical data, engineered features, and production-ready deployment.



\## 📊 Problem Statement



Retail inventory management suffers from inaccurate demand forecasting, leading to:

\- Overstocking (increased costs)

\- Stockouts (lost revenue)

\- Poor resource allocation



This system predicts weekly sales at store-department level to optimize inventory and reduce costs.



\## 🎯 Business Impact



\- \*\*Prediction Accuracy\*\*: MAE of $32 (±0.3% error on average sales)

\- \*\*Cost Reduction\*\*: Enables optimal inventory allocation

\- \*\*Scalability\*\*: Handles 45 stores, 80+ departments



\## 🏗️ Architecture

```

Data (Walmart Sales) 

&nbsp;   → Feature Engineering (Lag, Rolling, Time features)

&nbsp;   → Model Training (Linear Reg, Random Forest, XGBoost)

&nbsp;   → Best Model: Random Forest (MAE: $32)

&nbsp;   → FastAPI Deployment

&nbsp;   → Streamlit Dashboard

```



\## 🛠️ Tech Stack



\*\*ML/Data\*\*: Python, Pandas, NumPy, Scikit-learn, XGBoost  

\*\*Deployment\*\*: FastAPI, Streamlit  

\*\*Version Control\*\*: Git, GitHub



\## 📁 Project Structure

```

demand-forecasting-mlops/

├── data/

│   ├── raw/              # Original Walmart dataset

│   ├── processed/        # Cleaned \& engineered features

├── notebooks/

│   ├── 01\_eda.ipynb

│   ├── 02\_feature\_engineering.ipynb

│   ├── 03\_modeling\_prep.ipynb

│   ├── 04\_modeling.ipynb

│   └── 05\_evaluation.ipynb

├── api/

│   └── main.py           # FastAPI endpoint

├── dashboard/

│   └── app.py            # Streamlit dashboard

├── models/               # Trained models (not in repo - 3GB+)

└── README.md

```



\## 🚀 Quick Start



\### 1. Clone \& Setup

```bash

git clone https://github.com/Yp3RR/demand-forecasting-mlops.git

cd demand-forecasting-mlops

pip install -r requirements.txt

```



\### 2. Run API

```bash

uvicorn api.main:app --reload

\# Visit: http://127.0.0.1:8000

```



\### 3. Run Dashboard

```bash

cd dashboard

streamlit run app.py

```



\## 📈 Model Performance



| Model | MAE | RMSE |

|-------|-----|------|

| Linear Regression | $1,400 | $2,800 |

| XGBoost | $277 | $718 |

| \*\*Random Forest\*\* | \*\*$32\*\* | \*\*$181\*\* |



\## 🔬 Key Features Engineered



\- \*\*Lag Features\*\*: Sales from 1, 2, 7, 14 weeks ago

\- \*\*Rolling Averages\*\*: 7-day, 14-day, 28-day windows

\- \*\*Time Features\*\*: Month, week, day of week, weekend flag

\- \*\*Statistical Features\*\*: Store/dept averages, sales velocity

\- \*\*External Factors\*\*: Temperature, fuel price, CPI, unemployment, holidays



\## 📊 Sample Insights



\- Holiday weeks show 15-20% sales increase

\- Strong monthly seasonality (Nov-Dec peaks)

\- Top 10 stores drive 45% of total revenue



\## 🔮 Future Improvements



\- Real-time data pipeline with Apache Kafka

\- Docker containerization

\- CI/CD with GitHub Actions

\- A/B testing framework

\- Model monitoring \& retraining automation



\## 👤 Author



\*\*Yash Patil\*\*  

B.E. EEE + M.Sc. Mathematics | BITS Pilani



\[GitHub](https://github.com/Yp3RR) | \[LinkedIn](your-linkedin)



\## 📝 License



This project is for educational/portfolio purposes.



---



\*\*Note\*\*: Trained models (3GB+) not included in repository due to GitHub size limits. Available upon request.

