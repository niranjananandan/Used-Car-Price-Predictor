# Used Car Price Prediction

A machine learning project that predicts the estimated resale price of a used car based on vehicle specifications, usage history, ownership details, location, and car model.

## Project Overview

This project covers the complete machine learning workflow:

- Data cleaning
- Exploratory Data Analysis
- Feature engineering
- Data preprocessing
- Model training
- Model comparison
- Hyperparameter tuning
- Flask web application

## Features

The prediction system uses the following vehicle information:

- Car Name
- Location
- Kilometers Driven
- Fuel Type
- Transmission
- Owner Type
- Mileage
- Engine
- Power
- Seats
- Car Age
- Brand

## Machine Learning Models

The following regression models were evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

Gradient Boosting was selected for hyperparameter tuning based on the model comparison results.

## Model Performance

The tuned Gradient Boosting model achieved approximately:

- MAE: 1.6971 Lakhs
- RMSE: 3.4774 Lakhs
- R²: 0.8964

These values are based on the current train-test split used in the project.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS
- Jupyter Notebook

## Project Structure

```text
Used-Car-Price-Prediction/
│
├── data/
│
├── models/
│   ├── preprocessor.pkl
│   ├── best_model.pkl
│   └── final_model.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_hyperparameter_tuning.ipynb
│
├── src/
│   └── app.py
│
├── templates/
│   └── index.html
│
├── static/
│
├── requirements.txt
├── .gitignore
└── README.md