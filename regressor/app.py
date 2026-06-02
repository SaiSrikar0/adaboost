import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "adaboost_regressor.pkl")

processed_candidates = [
    os.path.join(BASE_DIR, "data", "processed", "cleaned_housing.csv"),
]
raw_candidates = [
    os.path.join(BASE_DIR, "data", "raw", "housing.csv"),
]


def load_dataset():
    for path in processed_candidates:
        if os.path.exists(path):
            return pd.read_csv(path)

    for path in raw_candidates:
        if os.path.exists(path):
            return pd.read_csv(path)

    raise FileNotFoundError(
        "Could not find dataset. Checked: "
        + ", ".join(processed_candidates + raw_candidates)
    )


def run_eda():
    df = load_dataset().copy()
    df = df.drop_duplicates()

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.write("Missing values")
    st.write(df.isnull().sum())

    heatmap_fig, heatmap_ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=heatmap_ax)
    heatmap_ax.set_title("Correlation Heatmap")
    heatmap_fig.tight_layout()
    heatmap_path = os.path.join(IMAGES_DIR, "heatmap.png")
    heatmap_fig.savefig(heatmap_path)
    st.pyplot(heatmap_fig)
    plt.close(heatmap_fig)

    processed_path = processed_candidates[0]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    st.success(f"Processed dataset saved to {processed_path}")


def train_model():
    df = load_dataset().copy()
    X = df.drop("MedInc", axis=1)
    y = df["MedInc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = AdaBoostRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    st.write("MAE:", mean_absolute_error(y_test, predictions))
    st.write("R2 Score:", r2_score(y_test, predictions))

    joblib.dump(model, MODEL_PATH)
    st.success("Model saved successfully!")


def load_or_train_model():
    model = None
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
        except Exception:
            model = None

    if model is None:
        df = load_dataset().copy()
        X = df.drop("MedInc", axis=1)
        y = df["MedInc"]

        model = AdaBoostRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)

        try:
            joblib.dump(model, MODEL_PATH)
        except Exception as exc:
            st.warning(f"Could not save model file: {exc}")

    return model


st.title("AdaBoost Regressor - Housing Prediction")

section = st.sidebar.radio("Choose an action", ["Predict", "Train Model", "EDA"])

if section == "EDA":
    st.write("Explore the housing dataset and generate EDA output.")
    run_eda()
elif section == "Train Model":
    st.write("Train the AdaBoost regressor and persist the model file.")
    if st.button("Run Training"):
        train_model()
else:
    st.write("Predict median income using AdaBoost regression.")
    model = load_or_train_model()

    house_age = st.number_input("House Age")
    ave_rooms = st.number_input("Average Rooms")
    ave_bedrooms = st.number_input("Average Bedrooms")
    population = st.number_input("Population")
    ave_occup = st.number_input("Average Occupancy")
    latitude = st.number_input("Latitude")
    longitude = st.number_input("Longitude")

    if st.button("Predict"):
        input_data = np.array(
            [[
                house_age,
                ave_rooms,
                ave_bedrooms,
                population,
                ave_occup,
                latitude,
                longitude,
            ]]
        )

        prediction = model.predict(input_data)
        st.success(f"Predicted Median Income: {prediction[0]:.2f}")