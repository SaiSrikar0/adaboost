# AdaBoost Classifier - Iris Flower Prediction

## Overview

This project implements an AdaBoost Classifier to predict Iris flower species using ensemble learning. The application is built with Streamlit and supports interactive predictions from flower measurements.

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Workflow

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Model Building
5. Ensemble Learning using AdaBoost Classifier
6. Model Evaluation
7. Streamlit Deployment

## Model Architecture

- Base Learner: AdaBoost Classifier

## Evaluation Metrics

- Accuracy Score
- Precision
- Recall
- F1 Score
- Classification Report

## Dataset

Dataset Used: Iris Flower Dataset

Target:

- Species

## Project Structure

```text
classifier/
│
├── app.py
├── eda.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
└── images/
```

## Run EDA

```bash
python eda.py
```

## Train Model

```bash
python train_model.py
```

## Run Streamlit Application

```bash
streamlit run app.py
```