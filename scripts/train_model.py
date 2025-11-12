import pandas as pd
import pickle
from app.data_processor import clean_data, preprocess_data
from app.config import DATA_PATH, MODEL_PATH
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(DATA_PATH)
df = clean_data(df)
df, scaler = preprocess_data(df, fit=True)

features = ['amount_log', 'hour']
X = df[features]
y = df['is_fraud']

model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X, y)

with open(MODEL_PATH, "wb") as f:
    pickle.dump({"model": model, "scaler": scaler, "features": features}, f)
