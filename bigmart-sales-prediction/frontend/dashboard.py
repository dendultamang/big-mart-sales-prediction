"""Streamlit Dashboard for Big Mart Sales Prediction System"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Big Mart Sales Prediction", page_icon="🛒", layout="wide")
st.markdown("""<style>
.main-header {font-size:2.5rem;font-weight:bold;color:#1E88E5;text-align:center;margin-bottom:2rem}
</style>""", unsafe_allow_html=True)

import os

_default_api = os.environ.get("API_URL", "http://localhost:8000")
API_URL = st.sidebar.text_input("API URL", value=_default_api)
if 'predictions' not in st.session_state:
    st.session_state.predictions = []


def make_prediction(params):
    try:
        r = requests.post(f"{API_URL}/predict", json=params, timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def get_category_color(level):
    return {"LOW": "#FF9800", "MODERATE": "#4CAF50", "HIGH": "#1E88E5", "PREMIUM": "#9C27B0"}.get(level, "#1E88E5")


def main():
    st.markdown('<h1 class="main-header">🛒 Big Mart Sales Prediction System</h1>', unsafe_allow_html=True)
    st.sidebar.header("📊 System Status")
    try:
        h = requests.get(f"{API_URL}/health", timeout=5).json()
        st.sidebar.success(f"✅ API: {h['status']}")
        model_loaded = h.get('model_loaded', False)
        model_name = h.get('model_name', 'N/A')
        if model_loaded:
            st.sidebar.info(f"🤖 Model: **{model_name}**")
        else:
            st.sidebar.warning("⚠️ No model loaded")
        try:
            mi = requests.get(f"{API_URL}/model/info", timeout=5).json()
            st.sidebar.caption(f"Type: {mi.get('model_type','?')} | Features: {mi.get('n_features','?')}")
        except:
            pass
    except:
        st.sidebar.error("❌ API Unavailable")

    tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📈 History", "ℹ️ About"])
    with tab1:
        st.header("Enter Product & Outlet Details")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🏷️ Product Details")
            item_weight = st.number_input("Item Weight (kg)", min_value=0.0, max_value=50.0, value=12.0, step=0.1)
            item_fat = st.selectbox("Item Fat Content", ["Low Fat", "Regular"])
            item_visibility = st.slider("Item Visibility", 0.0, 0.35, 0.05, step=0.001)
            item_type = st.selectbox("Item Type", [
                "Dairy", "Soft Drinks", "Meat", "Fruits and Vegetables",
                "Household", "Baking Goods", "Snack Foods", "Frozen Foods",
                "Breakfast", "Health and Hygiene", "Hard Drinks", "Canned",
                "Breads", "Starchy Foods", "Others", "Seafood"
            ])
            item_mrp = st.number_input("Item MRP (₹)", min_value=0.0, max_value=300.0, value=150.0, step=1.0)
        with c2:
            st.subheader("🏪 Outlet Details")
            outlet_id = st.selectbox("Outlet Identifier", [
                "OUT049", "OUT018", "OUT010", "OUT013", "OUT027",
                "OUT045", "OUT017", "OUT046", "OUT035", "OUT019"
            ])
            outlet_year = st.number_input("Outlet Establishment Year", min_value=1985, max_value=2026, value=1999)
            outlet_size = st.selectbox("Outlet Size", ["Small", "Medium", "High"])
            outlet_location = st.selectbox("Outlet Location Type", ["Tier 1", "Tier 2", "Tier 3"])
            outlet_type = st.selectbox("Outlet Type", [
                "Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"
            ])

        if st.button("🔮 Predict Sales", type="primary", use_container_width=True):
            params = {
                "Item_Weight": float(item_weight),
                "Item_Fat_Content": item_fat,
                "Item_Visibility": float(item_visibility),
                "Item_Type": item_type,
                "Item_MRP": float(item_mrp),
                "Outlet_Identifier": outlet_id,
                "Outlet_Establishment_Year": int(outlet_year),
                "Outlet_Size": outlet_size,
                "Outlet_Location_Type": outlet_location,
                "Outlet_Type": outlet_type
            }
            with st.spinner("Predicting..."):
                result = make_prediction(params)
            if result:
                st.session_state.predictions.append({"timestamp": result['timestamp'],
                    "predicted_sales": result['predicted_sales'], "sales_category": result['sales_category']})
                st.markdown("---")
                st.header("🎯 Result")
                c1, c2 = st.columns(2)
                with c1:
                    fig = go.Figure(go.Indicator(mode="gauge+number", value=result['predicted_sales'],
                        domain={'x':[0,1],'y':[0,1]}, title={'text':"Predicted Sales (₹)"},
                        number={'prefix': '₹'},
                        gauge={'axis':{'range':[0,15000]}, 'bar':{'color':get_category_color(result['sales_category'])},
                               'steps':[{'range':[0,1000],'color':"#FFF3E0"},{'range':[1000,3000],'color':"#E8F5E9"},
                                        {'range':[3000,6000],'color':"#E3F2FD"},{'range':[6000,15000],'color':"#F3E5F5"}]}))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.metric("Predicted Sales", f"₹{result['predicted_sales']:,.2f}")
                    st.metric("Sales Category", result['sales_category'])
                    levels = {"LOW": ("warning","📉 Low sales predicted."), "MODERATE": ("success","📊 Moderate sales predicted."),
                              "HIGH": ("info","📈 High sales predicted!"), "PREMIUM": ("success","🌟 Premium sales expected!")}
                    t, m = levels.get(result['sales_category'], ("info",""))
                    getattr(st, t)(m)

    with tab2:
        st.header("📈 History")
        if st.session_state.predictions:
            df = pd.DataFrame(st.session_state.predictions)
            st.plotly_chart(px.line(df, x='timestamp', y='predicted_sales', title='Predictions Over Time', markers=True), use_container_width=True)
            st.dataframe(df, use_container_width=True)
            if st.button("Clear History"):
                st.session_state.predictions = []
                st.rerun()
        else:
            st.info("No predictions yet.")

    with tab3:
        st.header("ℹ️ About")
        st.markdown("""### Big Mart Sales Prediction MLOps System
        **Models**: Random Forest, XGBoost, MLP | **Metrics**: R², RMSE, MAE
        **Stack**: Airflow, MLflow, FastAPI, Streamlit, Prometheus, Grafana, Docker
        **Sales Categories**: 📉 LOW (<₹1000) | 📊 MODERATE (₹1000-₹3000) | 📈 HIGH (₹3000-₹6000) | 🌟 PREMIUM (>₹6000)""")


if __name__ == "__main__":
    main()
