```
# MLOps Lab 04 - FastAPI: Serving an ML Model as a REST API

## Overview

This lab demonstrates how to expose a trained Machine Learning model as a REST API using FastAPI and Uvicorn. A Random Forest Classifier is trained on the UCI Wine dataset (from scikit-learn) and served through API endpoints for real-time predictions.

## Project Structure

MLOps_Lab_04/
├── model/
│   └── wine_model.pkl
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt

## Setup Instructions

1. Create and activate a virtual environment:
   python -m venv fastapi_lab_env
   source fastapi_lab_env/bin/activate

2. Install dependencies:
   pip install -r requirements.txt

## Running the Lab

1. Train the model:
   cd src
   python train.py

2. Start the API server:
   uvicorn main:app --reload

3. Open http://127.0.0.1:8000/docs to test the endpoints.

## API Endpoints

- GET / — Welcome message
- GET /health — Health check
- POST /predict — Send wine features as JSON, receive predicted class

## Tools Used

- FastAPI, Uvicorn, scikit-learn, joblib, Pydantic
```

Press **Cmd+S** to save.

---

**Step 11: Verify your structure**

Your VS Code sidebar should now look like this:
```
lab_04/
├── model/                  (empty folder)
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt