import pandas as pd
import os

def load_sample_data(output_path):
    # For real world, use open datasets e.g., Kaggle creditcard or synthesize data
    df = pd.DataFrame({
        "transaction_id": range(1000),
        "amount": np.random.exponential(100, 1000),
        "timestamp": pd.date_range(start="2022-01-01", periods=1000, freq='H'),
        "is_fraud": np.random.binomial(1, 0.05, 1000)
    })
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    load_sample_data("data/processed/transactions.csv")
