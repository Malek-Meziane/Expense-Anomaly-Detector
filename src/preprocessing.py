import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Every feature column the model will use
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + [
    "log_amount",
    "amount_zscore",
    "is_night",
    "amount_vs_rolling"
]

def preprocess(df: pd.DataFrame):
    X = df[FEATURE_COLS]  # input features
    y = df["Class"]       # target: 0=normal, 1=fraud

    # Scale every feature to mean=0, std=1
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train (80%) and test (20%)
    # stratify=y ensures both splits keep the same fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print(f"Training set: {X_train.shape[0]:,} rows")
    print(f"Test set:     {X_test.shape[0]:,} rows")
    print(f"Fraud in train: {y_train.sum():,}")
    print(f"Fraud in test:  {y_test.sum():,}")

    return X_train, X_test, y_train, y_test, scaler