import pandas as pd

df = pd.read_csv("data/raw/SP500.csv")

print("変換前のデータ型")
print(df.dtypes)

df["observation_date"] = pd.to_datetime(df["observation_date"])
df["SP500"] = pd.to_numeric(df["SP500"], errors="coerce")

print("\n変換後の表")
print(df)

print("\n変換後のデータ型")
print(df.dtypes)