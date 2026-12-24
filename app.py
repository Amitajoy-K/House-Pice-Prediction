
import streamlit as st
import pandas as pd
import joblib

# Load Trained Model
data = joblib.load("house_price_model.pkl")

model = data["model"]
features = data["features"]

# Page Settings
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Prediction System")

st.write(
    "Enter your property details to estimate the house price."
)

# User Inputs
area = st.number_input(
    "Area (Square Feet)",
    min_value=300,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

location = st.selectbox(
    "Select Location",
    ["Chennai", "Coimbatore", "Madurai"]
)

# Prediction Button
if st.button("Predict House Price"):

    input_data = pd.DataFrame(
        [[area, bedrooms, bathrooms]],
        columns=["Area", "Bedrooms", "Bathrooms"]
    )

    # Add Location Features
    for feature in features:
        if feature.startswith("Location_"):
            input_data[feature] = int(
                feature == "Location_" + location
            )

    # Arrange Columns
    input_data = input_data[features]

    # Predict Price
    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated House Price: ₹{prediction:,.0f}"
    )

    st.info(
        "This is a model-based estimate, not an actual market valuation."
    )
