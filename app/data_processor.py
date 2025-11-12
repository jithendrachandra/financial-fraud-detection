import pandas as pd
from sklearn.preprocessing import StandardScaler

def clean_data(df):
    df = df.dropna()
    # domain feature engineering example:
    df['hour'] = df['timestamp'].apply(lambda x: pd.to_datetime(x).hour)
    df['amount_log'] = df['amount'].apply(lambda x: np.log1p(x))
    # You can add more advanced features: country, ip entropy etc.
    return df

def preprocess_data(df, fit=False):
    scaler = StandardScaler()
    features = ['amount_log', 'hour']
    if fit:
        df[features] = scaler.fit_transform(df[features])
        return df, scaler
    df[features] = scaler.transform(df[features])
    return df
