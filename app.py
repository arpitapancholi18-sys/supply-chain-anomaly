import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest

# --- PAGE CONFIG ---
st.set_page_config(page_title="Supply Chain Analytics Pro", layout="wide")

# --- CUSTOM THEME & BACKGROUND ---
st.markdown("""
<style>
    .stApp {
        background-color: #f0f2f6; /* Soft professional grey-blue background */
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        color: #1f77b4;
    }
    .graph-card {
        background-color: #ffffff;
        padding: 10px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- DATA LOADING & PROCESSING ---
@st.cache_data
def load_data():
    df = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    
    # Model features
    ml_features = ['Days for shipping (real)', 'Order Item Total', 'Sales per customer']
    X = df[ml_features].fillna(0)
    
    # Isolation Forest Model
    model = IsolationForest(contamination=0.04, random_state=42)
    df['anomaly_code'] = model.fit_predict(X)
    df['Status'] = df['anomaly_code'].map({1: 'Normal Operation', -1: 'Anomaly'})
    return df

df = load_data()

# --- HEADER METRICS ---
st.title("🛡️ Supply Chain Risk & Anomaly Dashboard")
st.markdown("Comprehensive 6-point visual analysis of operational data.")

m1, m2, m3, m4 = st.columns(4)
total = len(df)
anomalies = len(df[df['anomaly_code'] == -1])
safe = total - anomalies

m1.metric("Total Records", f"{total:,}")
m2.metric("Safe Transactions", f"{safe:,}")
m3.metric("Anomalies Identified", f"{anomalies:,}")
m4.metric("Anomaly Rate", f"{(anomalies/total)*100:.2f}%")

st.markdown("---")

# --- GRAPH GRID: ROW 1 ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. System Integrity")
    fig1 = px.pie(df, names='Status', hole=0.5,
                 color='Status', color_discrete_map={'Normal Operation': '#2ecc71', 'Anomaly': '#e74c3c'})
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("2. Profitability Outliers")
    fig2 = px.box(df, x="Status", y="Order Item Total", 
                 color="Status", color_discrete_map={'Normal Operation': '#2ecc71', 'Anomaly': '#e74c3c'})
    st.plotly_chart(fig2, use_container_width=True)

with col3:
    st.subheader("3. Delivery Risk (Days)")
    # Violin plot shows density of delays
    fig3 = px.violin(df, y="Days for shipping (real)", x="Status", color="Status", box=True,
                    color_discrete_map={'Normal Operation': '#2ecc71', 'Anomaly': '#e74c3c'})
    st.plotly_chart(fig3, use_container_width=True)

# --- GRAPH GRID: ROW 2 ---
col4, col5, col6 = st.columns(3)

with col4:
    st.subheader("4. Market-wise Anomaly Count")
    market_data = df[df['Status'] == 'Anomaly'].groupby('Market').size().reset_index(name='Count')
    fig4 = px.bar(market_data, x='Market', y='Count', color_discrete_sequence=['#3498db'])
    st.plotly_chart(fig4, use_container_width=True)

with col5:
    st.subheader("5. Category Distribution")
    # Show top 10 categories for anomalies
    cat_data = df[df['Status'] == 'Anomaly']['Category Name'].value_counts().head(10).reset_index()
    fig5 = px.bar(cat_data, x='count', y='Category Name', orientation='h', color_discrete_sequence=['#9b59b6'])
    st.plotly_chart(fig5, use_container_width=True)

with col6:
    st.subheader("6. Sales vs Discount Risk")
    # Density heatmap to show where anomalies cluster
    fig6 = px.density_heatmap(df[df['Status'] == 'Anomaly'], 
                             x="Sales per customer", y="Order Item Total",
                             nbinsx=20, nbinsy=20, color_continuous_scale='Reds')
    st.plotly_chart(fig6, use_container_width=True)