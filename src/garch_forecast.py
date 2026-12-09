import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH, calculate_metrics
from linear_regression import FEATURES


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df.loc[:"2022-12-31"].copy()
    validation = df.loc["2023-01-01":"2023-12-31"].copy()

    # Recreate the same target and training rows as the previous baseline.
    train["target"] = train["vol_5"].shift(-5)
    validation["target"] = validation["vol_5"].shift(-5)
    baseline_train = train.dropna(subset=FEATURES + ["target"])

    baseline = LinearRegression()
    baseline.fit(baseline_train[["vol_22"]], baseline_train["target"])
    validation["pred_22d"] = baseline.predict(validation[["vol_22"]])

    # Convert decimal returns to percent for GARCH fitting.
    returns_pct = df.loc[:"2023-12-31", "log_return"].dropna() * 100

    garch = arch_model(
        returns_pct,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False,
    )
    fitted = garch.fit(last_obs=validation.index[0], disp="off")

    if fitted.convergence_flag != 0:
        raise RuntimeError(fitted.optimization_result.message)

    variance_forecasts = fitted.forecast(
        start=validation.index[0],
        horizon=5,
        align="origin",
        method="analytic",
        reindex=False,
    ).variance

    # Average the five daily variances, then convert RMS to decimal units.
    validation["pred_garch"] = np.sqrt(variance_forecasts.mean(axis=1)) / 100

    comparison = validation.dropna(
        subset=FEATURES + ["target", "pred_22d", "pred_garch"]
    )

    scores = pd.DataFrame.from_dict(
        {
            "Linear Regression (22d)": calculate_metrics(
                comparison["target"], comparison["pred_22d"]
            ),
            "GARCH(1,1)": calculate_metrics(
                comparison["target"], comparison["pred_garch"]
            ),
        },
        orient="index",
    )

    baseline_mae = scores.loc["Linear Regression (22d)", "MAE (pp)"]
    garch_mae = scores.loc["GARCH(1,1)", "MAE (pp)"]

    print(f"GARCH training returns: {fitted.nobs}")
    print(f"Validation predictions: {len(comparison)}")
    print("\n===== GARCH Parameters =====")
    print(fitted.params.to_string())
    print("\n===== 2023 Validation Results =====")
    print(scores.to_string(float_format=lambda value: f"{value:.8f}"))
    print(f"\nMAE improvement vs 22d regression: {1 - garch_mae / baseline_mae:.2%}")


if __name__ == "__main__":
    main()