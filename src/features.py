
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def load_data(file_path: Path) -> pd.DataFrame:

    df = pd.read_csv(file_path)

    df = df.rename(columns={
        "observation_date": "date",
        "SP500": "price"
    })

    df["date"] = pd.to_datetime(df["date"])

    df["price"] = pd.to_numeric(
        df["price"],
        errors="coerce"
    )

    df = df.dropna(subset=["date", "price"])
    df = df.sort_values("date")
    df = df.reset_index(drop=True)

    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates found")

    if (df["price"] <= 0).any():
        raise ValueError("Invalid price found")

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # Log Return
    df["log_return"] = np.log(
        df["price"] / df["price"].shift(1)
    )

    # Squared Return
    df["squared_return"] = df["log_return"] ** 2

    # Absolute Return
    df["abs_return"] = df["log_return"].abs()

    # Rolling RMS Volatility
    for window in [5, 22, 60]:

        df[f"vol_{window}"] = np.sqrt(
            df["squared_return"]
            .rolling(window)
            .mean()
        )

    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["target"] = df["vol_5"].shift(-5)

    return df


def main():

    df = load_data(RAW_DIR / "SP500.csv")

    df = create_features(df)

    df = create_target(df)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = PROCESSED_DIR / "sp500_features.csv"

    df.to_csv(output_path, index=False)

    print(df.head())
    print(df.tail())

    print("\nMissing values:")
    print(df.isna().sum())

    print(f"\nTotal rows: {len(df)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
