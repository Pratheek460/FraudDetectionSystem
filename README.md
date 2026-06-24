# Fraud Detection System

A machine learning-powered Fraud Detection System built using Python, Scikit-learn, FastAPI, and a web-based frontend. The project is designed to identify potentially fraudulent financial transactions in real time by analyzing transaction patterns and generating fraud probability scores.

## Overview

Financial institutions process millions of transactions every day, making it difficult to manually identify suspicious activities. Fraudulent transactions often represent only a tiny fraction of total transactions, creating a highly imbalanced dataset that poses unique challenges for machine learning models.

This project demonstrates how machine learning can be used to automatically detect fraudulent transactions by learning patterns from historical transaction data. The system includes a complete end-to-end pipeline covering data preprocessing, feature engineering, model training, evaluation, deployment, and real-time prediction through a REST API.

The model is trained on the Credit Card Fraud Detection dataset from Kaggle, which contains anonymized transaction features along with transaction amounts and fraud labels.

## Features

### Fraud Prediction

* Predicts whether a transaction is legitimate or fraudulent
* Generates fraud probability scores
* Supports real-time transaction analysis

### Data Preprocessing

* Handles data cleaning and duplicate removal
* Performs feature scaling
* Splits data into training and testing datasets

### Imbalanced Dataset Handling

* Uses SMOTE (Synthetic Minority Oversampling Technique)
* Balances fraud and legitimate transaction samples
* Improves model performance on minority classes

### Machine Learning Pipeline

* Logistic Regression baseline model
* Random Forest classification model
* Model comparison and evaluation
* Automatic best-model selection

### Model Evaluation

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix

### FastAPI Backend

* REST API for fraud predictions
* Pydantic request validation
* Interactive Swagger documentation
* Real-time model inference

### Web Frontend

* User-friendly interface
* Transaction input form
* Live prediction results
* Fraud probability display

## Architecture

```text
User
  |
  v
+-----------------------+
|     Web Frontend      |
|  HTML / CSS / JS      |
+-----------+-----------+
            |
            | HTTP Request
            v
+-----------------------+
|      FastAPI API      |
|-----------------------|
| Input Validation      |
| Prediction Service    |
| Model Inference       |
+-----------+-----------+
            |
            v
+-----------------------+
| Machine Learning Model|
| Random Forest / XGBoost|
+-----------+-----------+
            |
            v
 Fraud / Legitimate Result
```

## Tech Stack

### Machine Learning

* Python
* Scikit-learn
* Pandas
* NumPy
* Imbalanced-Learn (SMOTE)

### Backend

* FastAPI
* Uvicorn
* Pydantic
* Joblib

### Frontend

* HTML
* CSS
* JavaScript

### Visualization

* Matplotlib
* Seaborn

## Learning Outcomes

This project helped develop practical experience in:

* Classification Problems
* Feature Engineering
* Imbalanced Dataset Handling
* Machine Learning Model Evaluation
* Data Preprocessing Pipelines
* Model Serialization
* REST API Development
* FastAPI Framework
* Frontend and Backend Integration
* End-to-End Machine Learning Deployment

## Future Improvements

* Batch CSV Transaction Analysis
* Prediction History Tracking
* User Authentication
* Database Integration (SQLite/PostgreSQL)
* Docker Containerization
* Cloud Deployment
* Real-Time Monitoring Dashboard
* Advanced Ensemble Models
* Explainable AI (SHAP/LIME)
* Fraud Analytics Dashboard

## Author

Pratheek Pai

Computer Science (AI & ML)

Machine Learning • Backend Development • AI Engineering
