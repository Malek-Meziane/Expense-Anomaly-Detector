import pandas as pd
import numpy as np

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()  # never modify the original

    # 1. Compress the Amount scale
    df["log_amount"] = np.log1p(df["Amount"])

    # 2. How unusual is this amount compared to the average?
    mean = df["Amount"].mean()
    std = df["Amount"].std()
    df["amount_zscore"] = (df["Amount"] - mean) / std

    # 3. Is this transaction happening at night?
    df["is_night"] = df["hour"].between(0, 6).astype(int)

    # 4. Is this amount much larger than recent transactions?
    df = df.sort_values("Time").reset_index(drop=True)
    df["rolling_mean_50"] = df["Amount"].rolling(50, min_periods=1).mean()
    df["amount_vs_rolling"] = df["Amount"] / (df["rolling_mean_50"] + 1)

    return df