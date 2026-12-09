
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    '..',
    'models',
    'bike_sharing_model.pkl'
)

saved_model = joblib.load(MODEL_PATH)

model = saved_model['model']
imputer = saved_model['imputer']
feature_columns = saved_model['feature_columns']


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 Bike Sharing Demand Prediction")

st.markdown(
    "Predict hourly bike rental demand using weather, "
    "seasonal and time-related information."
)

st.divider()


# -----------------------------
# USER INPUTS
# -----------------------------

st.subheader("Enter Prediction Details")

col1, col2, col3 = st.columns(3)

with col1:
    hour = st.slider("Hour of the day", 0, 23, 9)
    temperature = st.number_input(
        "Temperature (°C)", value=15.0
    )
    humidity = st.slider("Humidity (%)", 0, 100, 50)
    wind_speed = st.number_input(
        "Wind speed (m/s)", min_value=0.0, value=1.0
    )
    visibility = st.number_input(
        "Visibility (10m)", min_value=0, value=1000
    )
    dew_point = st.number_input(
        "Dew point temperature (°C)", value=5.0
    )

with col2:
    solar_radiation = st.number_input(
        "Solar Radiation (MJ/m2)", min_value=0.0, value=0.5
    )
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, value=0.0
    )
    snowfall = st.number_input(
        "Snowfall (cm)", min_value=0.0, value=0.0
    )
    season = st.selectbox(
        "Season", ["Spring", "Summer", "Autumn", "Winter"]
    )
    holiday = st.selectbox(
        "Holiday", ["No Holiday", "Holiday"]
    )
    functioning_day = st.selectbox(
        "Functioning Day", ["Yes", "No"]
    )

with col3:
    year = st.number_input(
        "Year", min_value=2017, max_value=2035, value=2018
    )
    month = st.selectbox(
        "Month", list(range(1, 13))
    )
    day = st.slider("Day", 1, 31, 15)

    day_of_week = st.selectbox(
        "Day of week",
        [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]
    )


# -----------------------------
# PREDICTION
# -----------------------------

st.divider()

if st.button("Predict Bike Rentals", type="primary"):

    if 5 <= hour < 12:
        time_period = "Morning"
    elif 12 <= hour < 17:
        time_period = "Afternoon"
    elif 17 <= hour < 21:
        time_period = "Evening"
    else:
        time_period = "Night"

    input_data = {
        'Hour': hour,
        'Temperature(°C)': temperature,
        'Humidity(%)': humidity,
        'Wind speed (m/s)': wind_speed,
        'Visibility (10m)': visibility,
        'Dew point temperature(°C)': dew_point,
        'Solar Radiation (MJ/m2)': solar_radiation,
        'Rainfall(mm)': rainfall,
        'Snowfall (cm)': snowfall,
        'Seasons': season,
        'Holiday': holiday,
        'Functioning Day': functioning_day,
        'Year': year,
        'Month': month,
        'Day': day,
        'DayOfWeek': [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ].index(day_of_week),
        'Time Period': time_period
    }

    input_df = pd.DataFrame([input_data])

    categorical_columns = [
        'Seasons',
        'Holiday',
        'Functioning Day',
        'Time Period'
    ]

    input_df = pd.get_dummies(
        input_df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_array = imputer.transform(input_df)

    prediction = model.predict(input_array)[0]
    prediction = max(0, round(prediction))

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Bike Rentals",
        value=f"{prediction:,} bikes"
    )

    st.success(
        f"Estimated bike rentals: {prediction:,}"
    )

st.divider()

st.caption(
    "Bike Sharing Demand Prediction | Machine Learning Project"
)
