from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "sp500_features.csv"

FIGURE_DIR = ROOT_DIR / "results" / "figures"


def load_data() -> pd.DataFrame:

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"]
    )

    df = df.sort_values("date")

    df = df.set_index("date")

    return df

def plot_price(df: pd.DataFrame):

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(df.index, df["price"])

    ax.set_title("S&P 500 Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Index Price")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "01_price.png",
        dpi=150
    )

    plt.close(fig)

def plot_returns(df: pd.DataFrame):

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        df.index,
        df["log_return"] * 100,
        linewidth=0.7
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title("Daily Log Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return (%)")

    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_returns.png", dpi=150)

    plt.close(fig)

def describe_returns(df: pd.DataFrame):

    returns = df["log_return"].dropna()

    print("\n===== Descriptive Statistics =====")

    print(f"Count: {len(returns)}")
    print(f"Mean: {returns.mean():.4%}")
    print(f"Variance: {returns.var(ddof=0):.8f}")
    print(f"Daily Volatility: {returns.std(ddof=0):.4%}")

    annual_vol = returns.std(ddof=0) * np.sqrt(252)

    print(f"Annualized Volatility: {annual_vol:.4%}")

    print(f"Minimum: {returns.min():.4%}")
    print(f"Maximum: {returns.max():.4%}")

    print(f"Skewness: {returns.skew():.4f}")
    print(f"Excess Kurtosis: {returns.kurt():.4f}")

def plot_return_distribution(df: pd.DataFrame):

    returns = df["log_return"].dropna() * 100

    mu = returns.mean()
    sigma = returns.std(ddof=0)

    x = np.linspace(
        returns.min(),
        returns.max(),
        300
    )

    normal_pdf = (
        1 / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        returns,
        bins=80,
        density=True,
        alpha=0.6,
        label="Observed Returns"
    )

    ax.plot(
        x,
        normal_pdf,
        label="Normal Distribution",
        linestyle="--"
    )

    ax.set_title("Distribution of Daily Log Returns")
    ax.set_xlabel("Return (%)")
    ax.set_ylabel("Probability Density")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_distribution.png", dpi=150)

    plt.close(fig)

def plot_volatility(df: pd.DataFrame):

    fig, ax = plt.subplots(figsize=(14, 6))

    for window in [5, 22, 60]:

        ax.plot(
            df.index,
            df[f"vol_{window}"] * 100,
            label=f"{window}-day RMS",
            linewidth=1.2
        )

    ax.set_title("Rolling Market Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily RMS Volatility (%)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_volatility.png", dpi=150)

    plt.close(fig)

def plot_autocorrelations(df: pd.DataFrame):

    columns = [
        "log_return",
        "abs_return",
        "squared_return"
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    for i, column in enumerate(columns):

        series = df[column].dropna()

        plot_acf(
            series,
            lags=30,
            zero=False,
            ax=axes[i]
        )

        axes[i].set_title(f"ACF: {column}")
        axes[i].set_xlabel("Lag")
        axes[i].set_ylabel("Autocorrelation")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_autocorrelation.png", dpi=150)

    plt.close(fig)

def test_stationarity(df: pd.DataFrame):

    series_dict = {
        "Price": df["price"],
        "Log Price": np.log(df["price"]),
        "Log Return": df["log_return"],
        "Squared Return": df["squared_return"],
        "Volatility 5": df["vol_5"]
    }

    print("\n===== ADF Test =====")

    for name, series in series_dict.items():

        result = adfuller(series.dropna())

        statistic = result[0]
        p_value = result[1]

        print(f"\n{name}")
        print(f"ADF Statistic: {statistic:.4f}")
        print(f"p-value: {p_value:.6g}")

        if p_value < 0.05:
            print("Reject unit root hypothesis")
        else:
            print("Cannot reject unit root hypothesis")

def analyze_features(df: pd.DataFrame):

    features = ["vol_5", "vol_22", "vol_60"]

    columns = features + ["target"]

    valid = df[columns].dropna()

    correlation = valid.corr()

    print("\n===== Correlation Matrix =====")
    print(correlation)

    print("\n===== Feature-Target Correlation =====")
    print(correlation["target"].drop("target"))

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for i, feature in enumerate(features):

        axes[i].scatter(
            valid[feature] * 100,
            valid["target"] * 100,
            alpha=0.3,
            s=10
        )

        axes[i].set_title(feature)
        axes[i].set_xlabel("Past Volatility (%)")
        axes[i].set_ylabel("Future Volatility (%)")

        axes[i].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "06_feature_target.png", dpi=150)

    plt.close(fig)

def main():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    # Training period only
    train = df.loc[:"2022-12-31"].copy()

    # Remove targets that extend beyond the training period
    train["target"] = train["vol_5"].shift(-5)

    print(f"Training rows: {len(train)}")

    plot_price(train)

    plot_returns(train)

    describe_returns(train)

    plot_return_distribution(train)

    plot_volatility(train)

    plot_autocorrelations(train)

    test_stationarity(train)

    analyze_features(train)

    print(f"\nFigures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()