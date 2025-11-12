import os

DATA_PATH = os.getenv("DATA_PATH", "data/processed/transactions.csv")
MODEL_PATH = os.getenv("MODEL_PATH", "models/trained_model.pkl")
THRESHOLD = float(os.getenv("THRESHOLD", 0.5))
