import pandas as pd
from sklearn.metrics import mean_squared_error
from app.config import DATA_PATH

def monitor_drift(new_data_path):
    old = pd.read_csv(DATA_PATH)
    new = pd.read_csv(new_data_path)
    # Simple drift metric example: mean change in 'amount'
    drift = abs(old['amount'].mean() - new['amount'].mean())
    print(f"Drift Metric (amount): {drift:.2f}")
    # Add more metrics as needed

if __name__ == "__main__":
    monitor_drift("data/processed/transactions_new.csv")
