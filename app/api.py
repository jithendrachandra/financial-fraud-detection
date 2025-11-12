from fastapi import FastAPI, Request
import pandas as pd
from app.fraud_model import FraudModel
from app.data_processor import clean_data, preprocess_data

app = FastAPI()
fraud_model = FraudModel()

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    txn_df = pd.DataFrame([data])
    txn_df = clean_data(txn_df)
    txn_df = preprocess_data(txn_df)
    label, score = fraud_model.predict(txn_df)
    exp = fraud_model.explain(txn_df)
    return {
        "fraud_probability": float(score[0]),
        "is_fraud": bool(label[0]),
        "feature_importance": exp
    }

@app.get("/status")
def status():
    return {"status": "Fraud Detection API Running"}
