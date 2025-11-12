import pickle
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from app.config import MODEL_PATH

class FraudModel:
    def __init__(self):
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        self.model = bundle['model']
        self.scaler = bundle['scaler']
        self.features = bundle['features']

    def predict(self, df_txn):
        X = df_txn[self.features]
        X_scaled = self.scaler.transform(X)
        prob = self.model.predict_proba(X_scaled)[:, 1]
        return (prob > 0.5).astype(int), prob

    def explain(self, df_txn):
        feat_imp = getattr(self.model, "feature_importances_", None)
        return dict(zip(self.features, feat_imp)) if feat_imp is not None else {}
