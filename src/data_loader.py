
from pathlib import Path

import requests


BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_series(
    series_id: str,
    start_date: str,
    end_date: str
) -> Path:

    params = {
        "id": series_id,
        "cosd": start_date,
        "coed": end_date
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    file_path = RAW_DIR / f"{series_id}.csv"

    file_path.write_bytes(response.content)

    return file_path


if __name__ == "__main__":
    path = download_series(
        "SP500",
        "2017-01-01",
        "2025-12-31"
    )

    print(f"Saved to: {path}")
