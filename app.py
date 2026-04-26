import streamlit as st
import pickle
import numpy as np

# 1. Load the model and the scaler
# Make sure these filenames match exactly what you uploaded to GitHub
model = pickle.load(open("laptop_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page Config
st.set_page_config(page_title="Laptop Price Predictor", layout="centered")

st.title("💻 Laptop Price Predictor")
st.write("Enter the laptop specifications to estimate the price.")

# 2. User Input Fields
ram = st.selectbox("RAM (in GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input("Weight of the Laptop (kg)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
inches = st.number_input("Screen Size (Inches)", min_value=10.0, max_value=20.0, value=15.6, step=0.1)

# 3. Prediction Logic
if st.button("Predict Price"):
    try:
        # Create the feature array (Order: Ram, Weight, Inches)
        # We wrap it in [[]] to make it a 2D array for the scaler
        features = np.array([[ram, weight, inches]])
        
        # Scale the features using the loaded scaler.pkl
        scaled_features = scaler.transform(features)
        
        # Make the prediction
        prediction = model.predict(scaled_features)
        
        # Display the result
        st.success(f"### Estimated Price: ₹{prediction[0]:,.2f}")
        
    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Check if your scaler and model were trained with these 3 features.")
