"""Download real Deutsche Bahn delay data (Hugging Face) and German weather data (Open-Meteo)."""

from pathlib import Path
import requests
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

DB_PARQUET_URL = (
    "https://huggingface.co/datasets/piebro/deutsche-bahn-data/"
    "resolve/main/monthly_processed_data/data-2026-11.parquet"
)

# Representative German rail hub coordinates for weather enrichment
GERMAN_HUBS = {
    "Berlin": (52.525, 13.369),
    "München": (48.140, 11.558),
    "Hamburg": (53.553, 10.006),
    "Frankfurt": (50.107, 8.663),
    "Köln": (50.943, 6.958),
    "Stuttgart": (48.784, 9.182),
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Using cached file: {dest}")
        return
    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded {dest.stat().st_size / 1e6:.1f} MB")


def fetch_weather_nov_2026() -> pd.DataFrame:
    """Fetch real hourly weather for November 2026 from Open-Meteo."""
    weather_path = RAW_DIR / "weather_germany_2026_11.parquet"
    if weather_path.exists():
        return pd.read_parquet(weather_path)

    frames = []
    for city, (lat, lon) in GERMAN_HUBS.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            "&start_date=2026-11-01&end_date=2026-11-30"
            "&hourly=temperature_2m,precipitation,rain,wind_speed_10m"
            "&timezone=Europe/Berlin"
        )
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        hourly = r.json()["hourly"]
        df_w = pd.DataFrame(
            {
                "datetime": pd.to_datetime(hourly["time"]),
                "temperature_c": hourly["temperature_2m"],
                "precipitation_mm": hourly["precipitation"],
                "rain_mm": hourly["rain"],
                "wind_speed_kmh": hourly["wind_speed_10m"],
                "hub": city,
            }
        )
        frames.append(df_w)

    weather = pd.concat(frames, ignore_index=True)
    # Aggregate national hourly mean as fallback + hub-level lookup
    weather.to_parquet(weather_path, index=False)
    print(f"Saved weather data: {len(weather)} hourly records")
    return weather


def build_150k_dataset(raw_parquet: Path, weather_df: pd.DataFrame, n_rows: int = 150_000) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "trips_150k.parquet"

    print(f"Reading {raw_parquet} ...")
    df = pd.read_parquet(raw_parquet)
    print(f"Raw rows: {len(df):,}, columns: {list(df.columns)}")

    # Keep non-cancelled trips with valid arrival/departure delay
    if "is_canceled" in df.columns:
        df = df[~df["is_canceled"].fillna(False)].copy()

    # Determine delay column
    delay_col = "delay_in_min" if "delay_in_min" in df.columns else None
    if delay_col is None:
        for c in df.columns:
            if "delay" in c.lower():
                delay_col = c
                break
    if delay_col is None:
        raise ValueError(f"No delay column found in {df.columns}")

    df = df.dropna(subset=[delay_col]).copy()
    if len(df) > n_rows:
        df = df.sample(n=n_rows, random_state=42).reset_index(drop=True)

    # Standardize timestamp column
    time_col = next((c for c in ["time", "arrival_planned_time", "departure_planned_time"] if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"No timestamp column found in {df.columns}")

    df["planned_time"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["planned_time"]).copy()
    df["hour_ts"] = df["planned_time"].dt.floor("h")

    # Merge national hourly weather
    weather_hourly = (
        weather_df.groupby("datetime", as_index=False)[
            ["temperature_c", "precipitation_mm", "rain_mm", "wind_speed_kmh"]
        ]
        .mean()
        .rename(columns={"datetime": "hour_ts"})
    )
    df = df.merge(weather_hourly, on="hour_ts", how="left")

    df.to_parquet(out_path, index=False)
    print(f"Saved processed dataset: {out_path} ({len(df):,} rows)")
    return out_path


if __name__ == "__main__":
    raw_file = RAW_DIR / "db_2026_11.parquet"
    download_file(DB_PARQUET_URL, raw_file)
    weather = fetch_weather_nov_2026()
    build_150k_dataset(raw_file, weather, n_rows=150_000)
