import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH, calculate_metrics
from linear_regression import FEATURES
from portfolio_backtest import TARGET_DAILY_VOL, simulate, summarize


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    prediction_parts = []
    forecast_scores = []

    # Generate 2020 signals for the fixed allocation and early 2021 trades.
    for year in range(2020, 2027):
        train = df.loc[:f"{year - 1}-12-31"].copy()
        evaluation = df.loc[str(year)].copy()

        # Recreate targets inside each period to avoid crossing year boundaries.
        train["target"] = train["vol_5"].shift(-5)
        evaluation["target"] = evaluation["vol_5"].shift(-5)
        train = train.dropna(subset=FEATURES + ["target"])

        model = LinearRegression()
        model.fit(train[["vol_22"]], train["target"])

        evaluation["regression_prediction"] = model.predict(
            evaluation[["vol_22"]]
        )
        prediction_parts.append(evaluation[["regression_prediction"]])

        if year >= 2021:
            scored = evaluation.dropna(subset=["target"])
            actual = scored["target"]

            persistence_mae = calculate_metrics(
                actual, scored["vol_22"]
            )["MAE (pp)"]
            regression_mae = calculate_metrics(
                actual, scored["regression_prediction"]
            )["MAE (pp)"]

            forecast_scores.append({
                "Year": year,
                "Days": len(scored),
                "22d MAE (pp)": persistence_mae,
                "Regression MAE (pp)": regression_mae,
                "MAE improvement (%)": 100 * (
                    1 - regression_mae / persistence_mae
                ),
            })

    predictions = pd.concat(prediction_parts)["regression_prediction"]

    regression_decisions = TARGET_DAILY_VOL / predictions.clip(
        lower=TARGET_DAILY_VOL
    )
    persistence_decisions = TARGET_DAILY_VOL / df["vol_22"].clip(
        lower=TARGET_DAILY_VOL
    )

    # Set the fixed weight before the signals used for the first 2021 trades.
    fixed_weight = regression_decisions.loc["2020"].iloc[:-2].mean()

    portfolio = pd.DataFrame({
        "stock_return": np.expm1(df["log_return"]),
        "Fixed allocation": fixed_weight,
        "22d targeting": persistence_decisions.shift(2),
        "Regression targeting": regression_decisions.reindex(df.index).shift(2),
    })
    portfolio = portfolio.loc["2021":"2026"].dropna()
    print(f"Last backtest date: {portfolio.index[-1]:%Y-%m-%d}")

    strategy_names = [
        "Fixed allocation",
        "22d targeting",
        "Regression targeting",
    ]
    portfolio_returns = {
        name: simulate(portfolio["stock_return"], portfolio[name])
        for name in strategy_names
    }

    # Simulate continuously, then split the realized returns for reporting.
    annual_scores = []
    for year, rows in portfolio.groupby(portfolio.index.year):
        for name in strategy_names:
            metrics = summarize(portfolio_returns[name].loc[rows.index], rows[name])
            annual_scores.append({"Year": year, "Strategy": name, **metrics})

    print(f"Fixed stock weight based on 2020: {fixed_weight:.2%}")

    print("\n===== Walk-Forward Forecasts =====")
    print(pd.DataFrame(forecast_scores).set_index("Year").to_string(
        float_format=lambda value: f"{value:.4f}"
    ))

    print("\n===== Walk-Forward Portfolio Results =====")
    print(pd.DataFrame(annual_scores).set_index(["Year", "Strategy"]).to_string(
        float_format=lambda value: f"{value:.2%}"
    ))


if __name__ == "__main__":
    main()