import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluation import DATA_PATH, calculate_metrics


FEATURES = ["vol_5", "vol_22", "vol_60"]


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df.loc[:"2022-12-31"].copy()
    validation = df.loc["2023-01-01":"2023-12-31"].copy()

    train["target"] = train["vol_5"].shift(-5)
    validation["target"] = validation["vol_5"].shift(-5)

    train = train.dropna(subset=FEATURES + ["target"])
    validation = validation.dropna(subset=FEATURES + ["target"])

    y_train = train["target"]
    y_validation = validation["target"]

    scores = {
        "22-day Persistence": calculate_metrics(
            y_validation, validation["vol_22"]
        ),
    }

    feature_sets = {
        "Linear Regression (22d)": ["vol_22"],
        "Linear Regression (5d, 22d, 60d)": FEATURES,
    }

    print(f"Training rows: {len(train)}")
    print(f"Validation predictions: {len(validation)}")

    for model_name, columns in feature_sets.items():
        model = LinearRegression()
        model.fit(train[columns], y_train)

        predictions = pd.Series(
            model.predict(validation[columns]),
            index=validation.index,
        )
        scores[model_name] = calculate_metrics(y_validation, predictions)

        print(f"\n{model_name}")
        print(f"Intercept: {model.intercept_:.4%}")
        print(pd.Series(model.coef_, index=columns).to_string())

    results = pd.DataFrame.from_dict(scores, orient="index")

    print("\n===== Validation Results =====")
    print(results.to_string(float_format=lambda value: f"{value:.8f}"))


if __name__ == "__main__":
    main()