# AdaBoost Regressor - Housing Prediction

## Overview

This project implements an AdaBoost Regressor to predict median income using housing data. The application is built with Streamlit and supports interactive predictions from housing-related features.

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
5. Ensemble Learning using AdaBoost Regressor
6. Model Evaluation
7. Streamlit Deployment

## Model Architecture

- Base Learner: AdaBoost Regressor

## Evaluation Metrics

- Mean Absolute Error (MAE)
- R² Score

## Project Structure

```text
regressor/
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