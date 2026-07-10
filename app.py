import streamlit as st
import pickle
import pandas as pd

# Load the trained model (a full sklearn Pipeline: preprocessor + regressor)
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Textile Price Prediction", page_icon="🧵")

st.title("🧵 Textile Price Prediction")
st.write("Enter the textile details below to predict the price.")

st.sidebar.header("Input Features")

# These must match model.feature_names_in_ exactly (name, order, dtype)
fabric_type = st.selectbox("Fabric Type", ["Cotton"])
gsm = st.number_input("GSM (Fabric Weight)", value=180.0)
width_cm = st.number_input("Width (cm)", value=120.0)
thickness_mm = st.number_input("Thickness (mm)", value=0.3)
thread_count = st.number_input("Thread Count", value=200.0)
yarn_count = st.number_input("Yarn Count", value=30.0)
color = st.selectbox("Color", ["Blue"])
weave_type = st.selectbox("Weave Type", ["Plain"])
production_cost = st.number_input("Production Cost", value=150.0)
demand_index = st.number_input("Demand Index", value=5.0)
supplier_rating = st.number_input("Supplier Rating", value=4.5)

# Build a single-row DataFrame with the SAME column names the model was trained on.
# The pipeline's ColumnTransformer selects columns by name, so a plain numpy array
# (as the old code used) will not work here.
input_df = pd.DataFrame([{
    "Fabric_Type": fabric_type,
    "GSM": gsm,
    "Width_cm": width_cm,
    "Thickness_mm": thickness_mm,
    "Thread_Count": thread_count,
    "Yarn_Count": yarn_count,
    "Color": color,
    "Weave_Type": weave_type,
    "Production_Cost": production_cost,
    "Demand_Index": demand_index,
    "Supplier_Rating": supplier_rating,
}])

if st.button("Predict Price"):
    prediction = model.predict(input_df)
    st.success(f"Predicted Textile Price: ₹ {prediction[0]:,.2f}")
