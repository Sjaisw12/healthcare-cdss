Clinical Decision Support System (CDSS)

Explainable Heart Disease Risk Prediction using Machine Learning

Overview

This project implements a Clinical Decision Support System (CDSS) for predicting heart disease risk based on patient clinical data.
It combines a machine learning model with an explainable inference layer and a simple React-based frontend for real-time interaction.

<img width="600" height="545" alt="image" src="https://github.com/user-attachments/assets/8633fe0e-ef48-492d-a62d-da968c26a0c2" />


The system is designed to demonstrate:

End-to-end ML deployment

Model interpretability for healthcare use cases

Clean API–frontend integration

Key Features

Predicts heart disease risk probability

Categorizes risk into LOW / MODERATE / HIGH

Provides top contributing clinical features with directionality

Fully functional FastAPI backend

Lightweight React frontend dashboard

CORS-safe browser communication

Tech Stack
Backend

FastAPI

Python

scikit-learn

NumPy / pandas

SHAP-style feature attribution (custom implementation)

Uvicorn

Frontend

React

Axios

Plain CSS (dark UI)

Model Inputs

The system uses standard clinical features from the UCI Heart Disease dataset:

Feature	Description
age	Patient age
sex	Sex (0 = female, 1 = male)
cp	Chest pain type
trestbps	Resting blood pressure
chol	Serum cholesterol
fbs	Fasting blood sugar
restecg	Resting ECG result
thalach	Maximum heart rate
exang	Exercise-induced angina
oldpeak	ST depression
slope	ST slope
ca	Number of major vessels
thal	Thalassemia type
API Endpoints
Health Check
GET /

Raw Clinical Prediction
POST /predict/raw


Request Body (JSON):

{
  "age": 28,
  "sex": 0,
  "cp": 3,
  "trestbps": 105,
  "chol": 165,
  "fbs": 0,
  "restecg": 0,
  "thalach": 195,
  "exang": 0,
  "oldpeak": 0.0,
  "slope": 1,
  "ca": 0,
  "thal": 1
}


Response:

{
  "risk_probability": 0.004,
  "risk_level": "LOW",
  "top_risk_factors": [
    {
      "feature": "thal",
      "impact": -1.3,
      "direction": "decreases_risk"
    }
  ]
}

Frontend UI

The React interface allows:

Manual input of patient clinical data

One-click risk prediction

Visual display of:

Risk probability

Risk level

Top contributing features

Runs locally at:

http://localhost:3000

Running the Project
Backend
uvicorn src.api.main:app --reload


Runs at:

http://127.0.0.1:8000

Frontend
npm install
npm start

Project Structure
healthcare-cdss/
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   ├── models/
│   │   ├── predict.py
│   │   └── trained_model.pkl
│   └── explainability/
│       └── realtime_explain.py
├── frontend/
│   └── src/App.js
├── models/
├── README.md
└── requirements.txt

Disclaimer

This system is for educational and academic purposes only.
It is not intended for real clinical use and should not be used for medical decision-making.

Author

Sanyam Jaiswal
Computer Science
Arizona State University
