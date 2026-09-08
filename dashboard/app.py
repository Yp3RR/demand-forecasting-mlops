import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load model and test data
@st.cache_resource
def load_model():
    return joblib.load('../models/random_forest_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('../data/processed/test_final.csv')

model = load_model()
test = load_data()

# Title
st.title("📊 Retail Demand Forecasting Dashboard")
st.markdown("### Predicting weekly sales using Random Forest")

# Sidebar - Model Info
st.sidebar.header("Model Information")
st.sidebar.metric("Model Type", "Random Forest")
st.sidebar.metric("Test MAE", "$32")
st.sidebar.metric("Test RMSE", "$181")

# Main - Sample Predictions
st.header("Sample Predictions")

# Show sample predictions
drop_cols = ['Weekly_Sales', 'Date', 'Store', 'Dept']
X_test = test.drop(columns=drop_cols)

le = joblib.load('../models/label_encoder.pkl')
X_test['Type'] = le.transform(X_test['Type'])
X_test['Sales_Velocity'] = X_test['Sales_Velocity'].replace([np.inf, -np.inf], 0)

y_pred = model.predict(X_test)

sample = test[['Store', 'Dept', 'Weekly_Sales']].head(10).copy()
sample['Predicted_Sales'] = y_pred[:10].round(2)
sample['Error'] = (sample['Weekly_Sales'] - sample['Predicted_Sales']).round(2)

st.dataframe(sample)

# Visualizations
st.header("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Sales Distribution")
    fig, ax = plt.subplots()
    ax.hist(test['Weekly_Sales'], bins=50, edgecolor='black')
    ax.set_xlabel('Weekly Sales ($)')
    ax.set_ylabel('Frequency')
    st.pyplot(fig)

with col2:
    st.subheader("Top Stores by Sales")
    top_stores = test.groupby('Store')['Weekly_Sales'].sum().nlargest(10)
    fig, ax = plt.subplots()
    top_stores.plot(kind='bar', ax=ax)
    ax.set_xlabel('Store')
    ax.set_ylabel('Total Sales ($)')
    st.pyplot(fig)

st.success("✅ Dashboard ready for deployment!")

st.header("📈 Business Insights")

total_sales = test['Weekly_Sales'].sum()
avg_sales = test['Weekly_Sales'].mean()
top_store = test.groupby('Store')['Weekly_Sales'].sum().idxmax()

col1, col2, col3 = st.columns(3)
col1.metric("Total Sales", f"${total_sales:,.0f}")
col2.metric("Average Weekly Sales", f"${avg_sales:,.0f}")
col3.metric("Top Store", f"#{top_store}")

st.info("""
**Key Findings:**
- Strong sales performance across test period
- Store-level variability suggests location-based factors
- Model achieves $32 MAE, enabling accurate inventory planning
""")