import pandas as pd

def load_transactions(path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Drop duplicates and rows with missing values
    df = df.drop_duplicates().dropna()

    # Convert Time (seconds elapsed) into hour of day
    df["hour"] = (df["Time"] // 3600 % 24).astype(int)

    print(f"Shape: {df.shape}")
    print(f"Fraud cases: {df['Class'].sum():,}")
    print(f"Normal cases: {(df['Class'] == 0).sum():,}")
    print(f"Fraud rate: {df['Class'].mean():.3%}")

    return df
