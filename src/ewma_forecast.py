import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH, calculate_metrics
from linear_regression import FEATURES

import matplotlib.pyplot as plt

from evaluation import DATA_PATH, ROOT_DIR, calculate_metrics

DECAY = 0.94

def plot_forecast_diagnostics(rows: pd.DataFrame) -> None:
    actual = rows["target"] * 100
    pred_22d = rows["Linear Regression (22d)"] * 100
    pred_ewma = rows["Linear Regression (EWMA)"] * 100

    error_22d = pred_22d - actual
    error_ewma = pred_ewma - actual
    error_gap = error_ewma.abs() - error_22d.abs()

    fig, (ax_forecasts, ax_errors) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True
    )

    ax_forecasts.plot(actual, label="Realized 5-day RMS", color="black")
    ax_forecasts.plot(pred_22d, label="22-day regression", color="tab:blue")
    ax_forecasts.plot(pred_ewma, label="EWMA regression", color="tab:orange")
    ax_forecasts.set_title("2025 S&P 500 Volatility Forecasts")
    ax_forecasts.set_ylabel("Volatility (%)")
    ax_forecasts.legend()
    ax_forecasts.grid(alpha=0.25)

    ax_errors.plot(error_gap, color="tab:orange", linewidth=1)
    ax_errors.axhline(0, color="black", linewidth=0.8)
    ax_errors.set_ylabel("EWMA − 22d absolute error (pp)")
    ax_errors.set_xlabel("Forecast date")
    ax_errors.grid(alpha=0.25)

    output_path = ROOT_DIR / "results" / "figures" / "ewma_diagnostics_2025.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    daily_results = pd.DataFrame({
        "Actual (%)": actual,
        "22d forecast (%)": pred_22d,
        "EWMA forecast (%)": pred_ewma,
        "EWMA signed error (pp)": error_ewma,
        "EWMA extra abs error (pp)": error_gap,
    })

    print("\n===== 5 Dates Where EWMA Lost the Most =====")
    print(
        daily_results.nlargest(5, "EWMA extra abs error (pp)")
        .to_string(float_format=lambda value: f"{value:.3f}")
    )
    print(f"\nSaved figure to: {output_path}")


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    # Calculate EWMA in date order so it carries past information into 2023.
    ewma_variance = df["squared_return"].ewm(
        alpha=1 - DECAY,
        adjust=False,
    ).mean()
    df["ewma_vol"] = np.sqrt(ewma_variance)

    train = df.loc[:"2022-12-31"].copy()
    test = df.loc["2024-01-01":"2025-12-31"].copy()

    # Build targets within each period before dropping rows.
    train["target"] = train["vol_5"].shift(-5)
    test["target"] = test["vol_5"].shift(-5)

    required_columns = FEATURES + ["ewma_vol", "target"]
    train = train.dropna(subset=required_columns)
    test = test.dropna(subset=required_columns).copy()

    regression_inputs = {
        "Linear Regression (22d)": "vol_22",
        "Linear Regression (EWMA)": "ewma_vol",
    }

    # Fit each model once, then make predictions for the full test period.
    for model_name, feature in regression_inputs.items():
        model = LinearRegression()
        model.fit(train[[feature]], train["target"])
        test[model_name] = model.predict(test[[feature]])

    print(f"EWMA decay: {DECAY}")
    print(f"Training rows: {len(train)}")

    periods = {
        "2024–2025": test,
        "2024": test.loc["2024"],
        "2025": test.loc["2025"],
    }

    for period_name, rows in periods.items():
        scores = {
            model_name: calculate_metrics(rows["target"], rows[model_name])
            for model_name in regression_inputs
        }
        results = pd.DataFrame.from_dict(scores, orient="index")

        baseline_mae = scores["Linear Regression (22d)"]["MAE (pp)"]
        ewma_mae = scores["Linear Regression (EWMA)"]["MAE (pp)"]
        improvement = 1 - ewma_mae / baseline_mae

        print(f"\n===== Test: {period_name} ({len(rows)} predictions) =====")
        print(results.to_string(float_format=lambda value: f"{value:.8f}"))
        print(f"MAE improvement vs 22d regression: {improvement:.2%}")

    plot_forecast_diagnostics(test.loc["2025"])


if __name__ == "__main__":
    main()