import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
RAW_DATA_PATH = Path("data/raw/heart.csv")
PROCESSED_DATA_PATH = Path("data/processed/heart_clean.csv")

# -----------------------------
# Load Data
# -----------------------------
def load_data():
    print("Loading raw dataset...")
    df = pd.read_csv(RAW_DATA_PATH)
    return df

# -----------------------------
# Clean Data
# -----------------------------
def clean_data(df):
    print("Cleaning dataset...")

    # Replace '?' with NaN
    df = df.replace("?", np.nan)

    # Convert all columns to numeric
    df = df.apply(pd.to_numeric)

    # Drop rows with missing values
    df = df.dropna().reset_index(drop=True)

    # Convert target to binary
    # 0 = no disease, 1 = disease
    df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

    return df

# -----------------------------
# Save Processed Data
# -----------------------------
def save_data(df):
    print("Saving processed dataset...")

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)

# -----------------------------
# Main Pipeline
# -----------------------------
def main():
    df = load_data()
    df = clean_data(df)
    save_data(df)

    print("Preprocessing complete.")
    print(f"Saved to {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    main()
