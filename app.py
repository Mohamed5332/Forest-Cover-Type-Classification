import streamlit as st
import numpy as np
import pandas as pd
import joblib


model = joblib.load("rf_model.joblib")
scaler = joblib.load("scaler.joblib")

st.title("Forest Cover Type Prediction (Manual Input)")
st.markdown("Enter the data : ")

elevation = st.number_input("Elevation", min_value=0, max_value=5000, value=2500)
aspect = st.number_input("Aspect", min_value=0, max_value=360, value=180)
slope = st.number_input("Slope", min_value=0, max_value=100, value=15)

hd_hydro = st.number_input("Horizontal Distance to Hydrology", value=100)
vd_hydro = st.number_input("Vertical Distance to Hydrology", value=30)
hd_road = st.number_input("Horizontal Distance to Roadways", value=500)
hd_fire = st.number_input("Horizontal Distance to Fire Points", value=300)

hillshade_9am = st.slider("Hillshade at 9am", 0, 255, 200)
hillshade_noon = st.slider("Hillshade at Noon", 0, 255, 220)
hillshade_3pm = st.slider("Hillshade at 3pm", 0, 255, 180)

wilderness_options = [f"Wilderness_Area{i}" for i in range(1, 5)]
selected_wilderness = st.selectbox("Wilderness Area", wilderness_options)

soil_options = [f"Soil_Type{i}" for i in range(1, 41)]
selected_soil = st.selectbox("Soil Type", soil_options)

input_data = {
    'Elevation': elevation,
    'Aspect': aspect,
    'Slope': slope,
    'Horizontal_Distance_To_Hydrology': hd_hydro,
    'Vertical_Distance_To_Hydrology': vd_hydro,
    'Horizontal_Distance_To_Roadways': hd_road,
    'Hillshade_9am': hillshade_9am,
    'Hillshade_Noon': hillshade_noon,
    'Hillshade_3pm': hillshade_3pm,
    'Horizontal_Distance_To_Fire_Points': hd_fire
}

for w in wilderness_options:
    input_data[w] = 1 if w == selected_wilderness else 0

for s in soil_options:
    input_data[s] = 1 if s == selected_soil else 0

df = pd.DataFrame([input_data])

def add_features(df):
    df["net_hyd_distance"] = np.sqrt(df["Vertical_Distance_To_Hydrology"]**2 + df["Horizontal_Distance_To_Hydrology"]**2)
    df["mean_distance_aminity"] = (df["Horizontal_Distance_To_Hydrology"] + df["Horizontal_Distance_To_Roadways"] + df["Horizontal_Distance_To_Fire_Points"]) / 3
    df["closeness1"] = df["Horizontal_Distance_To_Hydrology"] - df["Horizontal_Distance_To_Roadways"]
    df["closeness2"] = df["Horizontal_Distance_To_Hydrology"] - df["Horizontal_Distance_To_Fire_Points"]
    df["closeness3"] = df["Horizontal_Distance_To_Roadways"] - df["Horizontal_Distance_To_Fire_Points"]
    df["Elevation_roadways"] = df["Elevation"] - 0.02 * df["Horizontal_Distance_To_Roadways"]
    df["Elevation_vd"] = df["Elevation"] - df["Vertical_Distance_To_Hydrology"]
    df["Elevation_hd"] = df["Elevation"] - 0.2 * df["Horizontal_Distance_To_Hydrology"]
    df["Aspect_sin"] = np.sin(np.deg2rad(df["Aspect"]))
    df["Aspect_cos"] = np.cos(np.deg2rad(df["Aspect"]))
    return df

df = add_features(df)

numeric_cols = [
    'Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology',
    'Vertical_Distance_To_Hydrology', 'Horizontal_Distance_To_Roadways',
    'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm',
    'Horizontal_Distance_To_Fire_Points', 'net_hyd_distance', 'mean_distance_aminity',
    'closeness1', 'closeness2', 'closeness3', 'Elevation_roadways', 'Elevation_vd',
    'Elevation_hd', 'Aspect_sin', 'Aspect_cos'
]

all_features = numeric_cols + wilderness_options + soil_options



df[numeric_cols] = scaler.transform(df[numeric_cols])
all_features = joblib.load("features.joblib")

for col in all_features:
    if col not in df.columns:
        df[col] = 0

df = df[all_features]

if st.button("Predict Cover Type"):
    pred = model.predict(df[all_features])[0]
    st.success(f"Predicted Cover Type: **{pred}**")