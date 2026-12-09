from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "processed" / "sp500_features.csv"


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    error = predicted - actual

    mae = error.abs().mean()
    mse = (error ** 2).mean()
    rmse = np.sqrt(mse)

    return {
        "MAE (pp)": mae * 100,
        "MSE": mse,
        "RMSE (pp)": rmse * 100,
    }


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df.loc[:"2022-12-31"].copy()
    validation = df.loc["2023-01-01":"2023-12-31"].copy()

    # Recalculate targets within each period.
    train["target"] = train["vol_5"].shift(-5)
    validation["target"] = validation["vol_5"].shift(-5)

    historical_mean = train["target"].mean()

    # Compare every model on the same dates.
    validation = validation.dropna(subset=["target", "vol_5", "vol_22"])
    validation["historical_mean"] = historical_mean

    models = {
        "Historical Mean": "historical_mean",
        "5-day Persistence": "vol_5",
        "22-day Persistence": "vol_22",
    }

    results = {
        model_name: calculate_metrics(
            validation["target"],
            validation[prediction_column],
        )
        for model_name, prediction_column in models.items()
    }

    scores = pd.DataFrame.from_dict(results, orient="index")

    print(f"Training targets: {train['target'].count()}")
    print(f"Validation predictions: {len(validation)}")
    print(f"Historical mean prediction: {historical_mean:.4%}")
    print()
    print(scores.to_string(float_format=lambda value: f"{value:.8f}"))


if __name__ == "__main__":
    main()