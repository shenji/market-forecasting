import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH
from linear_regression import FEATURES

import matplotlib.pyplot as plt

from evaluation import DATA_PATH, ROOT_DIR


TARGET_DAILY_VOL = 0.008
TRADING_COST = 0.0005  # 5 basis points per unit of portfolio value traded.


def simulate(
    stock_returns: pd.Series,
    target_weights: pd.Series,
    trading_cost: float = TRADING_COST,
) -> pd.Series:
    weight_before_trade = 0.0
    portfolio_returns = []

    for stock_return, weight in zip(stock_returns, target_weights):
        turnover = abs(weight - weight_before_trade)
        cost = trading_cost * turnover

        gross_growth = 1 + weight * stock_return
        net_growth = (1 - cost) * gross_growth
        portfolio_returns.append(net_growth - 1)

        # The stock weight drifts as stocks move and cash stays flat.
        weight_before_trade = weight * (1 + stock_return) / gross_growth

    return pd.Series(portfolio_returns, index=stock_returns.index)


def summarize(returns: pd.Series, weights: pd.Series) -> dict[str, float]:
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    drawdown = equity / peak - 1

    return {
        "Total return": equity.iloc[-1] - 1,
        "Annualized volatility": returns.std() * np.sqrt(252),
        "Max drawdown": drawdown.min(),
        "Average stock weight": weights.mean(),
    }

def plot_spring_comparison(
    weights: dict[str, pd.Series],
    net_returns: pd.DataFrame,
) -> None:
    start = "2025-04-01"
    end = "2025-06-30"
    spring_returns = net_returns.loc[start:end]
    spring_growth = ((1 + spring_returns).cumprod() - 1) * 100

    fig, (ax_weights, ax_returns) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True
    )

    colors = {
        "Fixed allocation": "tab:blue",
        "Volatility targeting (22d)": "tab:green",
        "Volatility targeting": "tab:orange",
    }

    for name, color in colors.items():
        spring_weights = weights[name].loc[start:end] * 100
        ax_weights.step(
            spring_weights.index,
            spring_weights,
            where="pre",
            label=name,
            color=color,
        )
        ax_returns.plot(spring_growth[name], label=name, color=color)

    ax_weights.set_title("April–June 2025 Portfolio Comparison")
    ax_weights.set_ylabel("Stock allocation (%)")
    ax_weights.legend()
    ax_weights.grid(alpha=0.25)

    ax_returns.axhline(0, color="black", linewidth=0.8)
    ax_returns.set_ylabel("Cumulative return (%)")
    ax_returns.set_xlabel("Return date")
    ax_returns.grid(alpha=0.25)

    path = ROOT_DIR / "results" / "figures" / "portfolio_spring_2025.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print("\n===== April–June 2025 Net Returns =====")
    print(spring_growth[list(colors)].iloc[-1].to_string(
        float_format=lambda value: f"{value:.2f}%"
    ))
    print(f"\nSaved figure to: {path}")


def calibrate_vol_target(
    volatility: pd.Series,
    desired_average_weight: float,
) -> float:
    lower = 0.0
    upper = float(volatility.max())

    for _ in range(50):
        target = (lower + upper) / 2
        weights = target / volatility.clip(lower=target)

        if weights.mean() < desired_average_weight:
            lower = target
        else:
            upper = target

    return (lower + upper) / 2


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df.loc[:"2022-12-31"].copy()
    train["target"] = train["vol_5"].shift(-5)
    train = train.dropna(subset=FEATURES + ["target"])

    model = LinearRegression()
    model.fit(train[["vol_22"]], train["target"])

    forecast_inputs = df.loc["2023-01-01":, ["vol_22"]].dropna()
    predicted_vol = pd.Series(
        model.predict(forecast_inputs),
        index=forecast_inputs.index,
    )

    # Guard against nonpositive volatility forecasts before taking the ratio.
    decision_weights = (
        TARGET_DAILY_VOL / predicted_vol.clip(lower=TARGET_DAILY_VOL)
    )
    fixed_weight = decision_weights.loc["2023"].mean()

    # A row dated t records the return from the prior close to close t.
    df["dynamic_weight"] = decision_weights.reindex(df.index).shift(2)

    persistence_weights = TARGET_DAILY_VOL / df["vol_22"].clip(
        lower=TARGET_DAILY_VOL
    )

    df["persistence_weight"] = persistence_weights.shift(2)

    # Finish calibration before the signals used for the first 2024 returns.
    calibration_vol = forecast_inputs.loc["2023", "vol_22"].iloc[:-2]
    calibration_weight = decision_weights.loc[calibration_vol.index].mean()

    matched_target = calibrate_vol_target(
        calibration_vol,
        calibration_weight,
    )
    matched_weights = matched_target / df["vol_22"].clip(
        lower=matched_target
    )
    df["matched_22d_weight"] = matched_weights.shift(2)

    matched_calibration_weight = matched_weights.loc[
        calibration_vol.index
    ].mean()

    print(f"Calibrated 22d target volatility: {matched_target:.4%}")
    print(f"2023 calibration weight — regression: {calibration_weight:.4%}")
    print(f"2023 calibration weight — 22d: {matched_calibration_weight:.4%}")

    df["stock_return"] = np.expm1(df["log_return"])

    test = df.loc["2024-01-01":"2025-12-31"].dropna(
        subset=["dynamic_weight", "persistence_weight", "stock_return", "matched_22d_weight"]
    )

    weights_by_strategy = {
        "100% stocks": pd.Series(1.0, index=test.index),
        "Fixed allocation": pd.Series(fixed_weight, index=test.index),
        "Volatility targeting (22d)": test["persistence_weight"],
        "Volatility targeting": test["dynamic_weight"],
        "Volatility targeting (22d, matched)": test["matched_22d_weight"],
    }

    scores = {}
    net_returns = {}

    for name, weights in weights_by_strategy.items():
        returns = simulate(test["stock_return"], weights)
        net_returns[name] = returns
        scores[name] = summarize(returns, weights)

    results = pd.DataFrame.from_dict(scores, orient="index")

    print(f"Backtest return days: {len(test)}")
    print(f"Fixed stock weight based on 2023: {fixed_weight:.2%}")
    print(results.to_string(float_format=lambda value: f"{value:.2%}"))

    cost_comparison = {}

    for name in [
        "Fixed allocation",
        "Volatility targeting (22d)",
        "Volatility targeting",
        "Volatility targeting (22d, matched)",
    ]:
        gross_returns = simulate(
            test["stock_return"],
            weights_by_strategy[name],
            trading_cost=0.0,
        )
        gross_total = (1 + gross_returns).prod() - 1
        net_total = scores[name]["Total return"]

        cost_comparison[name] = {
            "No trading costs": gross_total,
            "With trading costs": net_total,
            "Return drag from costs": gross_total - net_total,
        }

    cost_results = pd.DataFrame.from_dict(cost_comparison, orient="index")
    print("\n===== Trading Cost Impact: 2024–2025 =====")
    print(cost_results.to_string(float_format=lambda value: f"{value:.2%}"))

    plot_spring_comparison(weights_by_strategy, pd.DataFrame(net_returns))


if __name__ == "__main__":
    main()