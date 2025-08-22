import streamlit as st
import pickle
import numpy as np

# === Load the model, scaler, and separate encoders ===
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
airline_encoder = pickle.load(open("Airlines_encoder.pkl", "rb"))
origin_encoder = pickle.load(open("OriginCityName_encoder.pkl", "rb"))
dest_encoder = pickle.load(open("DestCityName_encoder.pkl", "rb"))

# === Streamlit App ===
st.title("✈️ Flight Delay Prediction")
st.write("Fill in the flight details to predict whether the flight will be delayed or not.")

# Input form
with st.form(key="flight_form"):
    quarter = st.selectbox("Quarter", [1, 2, 3, 4])
    month = st.slider("Month", 1, 12, 1)
    day_of_month = st.slider("Day of Month", 1, 31, 1)
    day_of_week = st.slider("Day of Week (1 = Mon ... 7 = Sun)", 1, 7, 1)

    airline = st.text_input("Airline (enter the code/name as in your data)")
    origin = st.text_input("Origin City Name")
    dest = st.text_input("Destination City Name")

    dep_delay = st.number_input("Departure Delay (minutes)", value=0.0)
    arr_delay = st.number_input("Arrival Delay (minutes)", value=0.0)
    air_time = st.number_input("Air Time (minutes)", value=0.0)
    distance = st.number_input("Distance (miles)", value=0.0)

    submit_button = st.form_submit_button(label="Predict")

if submit_button:
    try:
        # Encode categorical features with their separate encoders
        airline_enc = airline_encoder.transform([airline])[0]
        origin_enc = origin_encoder.transform([origin])[0]
        dest_enc = dest_encoder.transform([dest])[0]

        # Create feature array
        features = np.array([[quarter, month, day_of_month, day_of_week,
                              airline_enc, origin_enc, dest_enc,
                              dep_delay, arr_delay, air_time, distance]])

        # Apply scaling
        features_scaled = scaler.transform(features)

        # Prediction
        prediction = model.predict(features_scaled)[0]
        result = "Yes (Delayed)" if prediction == 1 else "No (On Time)"
        st.success(f"🔮 Prediction: {result}")

    except Exception as e:
        st.error(f"❌ Error: {e}")
