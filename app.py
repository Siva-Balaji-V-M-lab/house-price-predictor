import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

# Page config
st.set_page_config(page_title="🏠 House Price Predictor", page_icon="🏡", layout="centered")

# Title
st.title("🏡 House Price Prediction App")
st.markdown("""
Predict the **house price** based on features like number of rooms, area, and location.
""")

# Sidebar for inputs
st.sidebar.header("Enter House Details")

rooms = st.sidebar.number_input("Number of Rooms", min_value=1, max_value=10, value=3)
area = st.sidebar.number_input("Area (sq ft)", min_value=300, max_value=5000, value=1000, step=50)
location = st.sidebar.selectbox("Location", ["City", "Town", "Village"])

# Optional: Fancy slider
# st.sidebar.slider("Number of Rooms", 1, 10, 3)

# One-hot encoding (matches training)
loc_town = 1 if location == "Town" else 0
loc_village = 1 if location == "Village" else 0

# Prepare input DataFrame
input_data = pd.DataFrame({
    "Rooms": [rooms],
    "Area": [area],
    "Location_Town": [loc_town],
    "Location_Village": [loc_village]
})

# Prediction button
if st.button("Predict Price 🏷️"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted House Price: **₹{prediction:,.0f}**")

# Extra: Show input summary
st.subheader("🏠 Input Summary")
st.write(f"- Rooms: {rooms}")
st.write(f"- Area: {area} sq ft")
st.write(f"- Location: {location}")

# Footer / info
st.markdown("---")
st.markdown("Created with ❤️ using Python, Streamlit & scikit-learn")
