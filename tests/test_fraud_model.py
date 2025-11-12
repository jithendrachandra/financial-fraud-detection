import pandas as pd
from app.fraud_model import FraudModel

def test_model_predict():
    fm = FraudModel()
    sample = pd.DataFrame([{
        "amount_log": 4.6,
        "hour": 13
    }])
    label, proba = fm.predict(sample)
    assert label[0] in [0, 1]
    assert 0.0 <= proba[0] <= 1.0
