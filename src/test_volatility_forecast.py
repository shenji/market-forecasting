import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH, calculate_metrics
from linear_regression import FEATURES


def compare_models(rows: pd.DataFrame) -> pd.DataFrame:
    actual = rows["target"]
    scores = pd.DataFrame.from_dict(
        {
            "22-day Persistence": calculate_metrics(actual, rows["vol_22"]),
            "Linear Regression (22d)": calculate_metrics(
                actual, rows["linear_prediction"]
            ),
        },
        orient="index",
    )

    formatted = scores.to_string(float_format=lambda value: f"{value:.8f}")
    print(formatted)

    baseline_mae = scores.loc["22-day Persistence", "MAE (pp)"]
    linear_mae = scores.loc["Linear Regression (22d)", "MAE (pp)"]
    improvement = 1 - linear_mae / baseline_mae
    print(f"MAE improvement vs Persistence: {improvement:.2%}")

    return scores


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df.loc[:"2022-12-31"].copy()
    test = df.loc["2024-01-01":"2025-12-31"].copy()

    train["target"] = train["vol_5"].shift(-5)
    test["target"] = test["vol_5"].shift(-5)

    # Use the same training rows as the Phase 5 comparison.
    train = train.dropna(subset=FEATURES + ["target"])

    # Both models are scored on the same forecast dates.
    test = test.dropna(subset=["target", "vol_22"]).copy()

    model = LinearRegression()
    model.fit(train[["vol_22"]], train["target"])
    test["linear_prediction"] = model.predict(test[["vol_22"]])

    print(f"Training rows: {len(train)}")
    print(f"Intercept: {model.intercept_:.4%}")
    print(f"vol_22 coefficient: {model.coef_[0]:.5f}")

    print(f"\n===== Test: 2024–2025 ({len(test)} predictions) =====")
    compare_models(test)

    for year, rows in test.groupby(test.index.year):
        print(f"\n===== Test: {year} ({len(rows)} predictions) =====")
        compare_models(rows)


if __name__ == "__main__":
    main()