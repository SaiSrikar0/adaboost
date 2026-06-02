import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "adaboost_classifier.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

processed_candidates = [
    os.path.join(BASE_DIR, "data", "processed", "cleaned_iris.csv"),
    os.path.join(BASE_DIR, "data", "processed", "cleaned_Iris.csv"),
]
raw_candidates = [
    os.path.join(BASE_DIR, "data", "raw", "Iris.csv"),
    os.path.join(BASE_DIR, "data", "raw", "iris.csv"),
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

    heatmap_fig, heatmap_ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=heatmap_ax)
    heatmap_ax.set_title("Correlation Heatmap")
    heatmap_fig.tight_layout()
    heatmap_path = os.path.join(IMAGES_DIR, "heatmap.png")
    heatmap_fig.savefig(heatmap_path)
    st.pyplot(heatmap_fig)
    plt.close(heatmap_fig)

    pairplot = sns.pairplot(df, hue="Species")
    pairplot_path = os.path.join(IMAGES_DIR, "pairplot.png")
    pairplot.savefig(pairplot_path)
    st.pyplot(pairplot.fig)
    plt.close("all")

    processed_path = processed_candidates[0]
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    st.success(f"Processed dataset saved to {processed_path}")


def train_model():
    df = load_dataset().copy()
    encoder = LabelEncoder()
    df["Species"] = encoder.fit_transform(df["Species"])

    X = df.drop("Species", axis=1)
    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = AdaBoostClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test, predictions))
    st.text(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    st.success("Model saved successfully!")


def load_or_train_model():
    model = None
    encoder = None

    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            encoder = joblib.load(ENCODER_PATH)
        except Exception:
            model = None
            encoder = None

    if model is None or encoder is None:
        df = load_dataset().copy()
        encoder = LabelEncoder()
        df["Species"] = encoder.fit_transform(df["Species"])
        X = df.drop("Species", axis=1)
        y = df["Species"]

        model = AdaBoostClassifier(n_estimators=50, random_state=42)
        model.fit(X, y)

        try:
            joblib.dump(model, MODEL_PATH)
            joblib.dump(encoder, ENCODER_PATH)
        except Exception as exc:
            st.warning(f"Could not save model files: {exc}")

    return model, encoder


st.title("AdaBoost Classifier - Iris Flower Prediction")

section = st.sidebar.radio("Choose an action", ["Predict", "Train Model", "EDA"])

if section == "EDA":
    st.write("Explore the dataset and generate the saved EDA artifacts.")
    run_eda()
elif section == "Train Model":
    st.write("Train the AdaBoost classifier and persist the model files.")
    if st.button("Run Training"):
        train_model()
else:
    st.write("Predict Iris species using AdaBoost ensemble learning.")
    model, encoder = load_or_train_model()

    id_value = st.number_input("Id", min_value=1, step=1)
    sepal_length = st.number_input("Sepal Length")
    sepal_width = st.number_input("Sepal Width")
    petal_length = st.number_input("Petal Length")
    petal_width = st.number_input("Petal Width")

    if st.button("Predict Species"):
        input_data = np.array(
            [[
                id_value,
                sepal_length,
                sepal_width,
                petal_length,
                petal_width,
            ]]
        )

        prediction = model.predict(input_data)
        species = encoder.inverse_transform(prediction)

        st.success(f"Predicted Species: {species[0]}")