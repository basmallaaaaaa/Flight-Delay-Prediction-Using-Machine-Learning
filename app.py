import streamlit as st
import pickle
import numpy as np

# === Load the model, scaler, and separate encoders ===
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
airline_encoder = pickle.load(open("Airlines_encoder.pkl", "rb"))
origin_encoder = pickle.load(open("OriginCityName_encoder.pkl", "rb"))
dest_encoder = pickle.load(open("DestCityName_encoder.pkl", "rb"))

# === Airline options ===
airline_options = [
    "American Airlines", "Southwest Airlines", "Delta Airlines",
    "United Airlines", "Alaska Airlines", "JetBlue Airways",
    "Spirit Airlines", "Frontier Airlines", "Allegiant Air", "Hawaiian Airlines"
]

# === City options (use for both origin & destination) ===
city_options = [
    "Des Moines, IA", "Salt Lake City, UT", "San Jose, CA", "Orlando, FL", "Miami, FL",
    "New York, NY", "Fort Lauderdale, FL", "Washington, DC", "Tampa, FL", "Boston, MA",
    "Las Vegas, NV", "Panama City, FL", "Charleston, SC", "Austin, TX", "Newark, NJ",
    "Atlanta, GA", "Portland, ME", "Fayetteville, AR", "Dallas, TX", "Charlotte, NC",
    "Seattle, WA", "Philadelphia, PA", "Dallas/Fort Worth, TX", "Chicago, IL",
    "Nashville, TN", "Houston, TX", "San Francisco, CA", "Columbus, OH",
    "Los Angeles, CA", "Denver, CO", "San Antonio, TX", "Ontario, CA",
    # ✨ كمل باقي المدن اللي عندك هنا
]

# === Streamlit App ===
st.title("✈️ Flight Delay Prediction")
st.write("Fill in the flight details to predict whether the flight will be delayed or not.")

# Input form
with st.form(key="flight_form"):
    quarter = st.selectbox("Quarter", [1, 2, 3, 4])
    month = st.slider("Month", 1, 12, 1)
    day_of_month = st.slider("Day of Month", 1, 31, 1)
    day_of_week = st.slider("Day of Week (1 = Mon ... 7 = Sun)", 1, 7, 1)

    airline = st.selectbox("Airline", airline_options)
    origin = st.selectbox("Origin City Name", city_options)
    dest = st.selectbox("Destination City Name", city_options)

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
