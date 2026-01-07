from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "ML Model API is running"}

@app.post("/predict")
def predict(age: int, income: int, credit_score: int):
    features = np.array([[age, income, credit_score]])
    prediction = model.predict(features)
    return {"approved": int(prediction[0])}
