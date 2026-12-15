"""Feature engineering for German public transport delay prediction (>5 min)."""

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time, route, station congestion, and weather features."""
    out = df.copy()

    # Target: delay > 5 minutes
    out["is_delayed_gt5"] = (out["delay_in_min"] > 5).astype(int)

    # Time features
    dt = pd.to_datetime(out["planned_time"])
    out["hour"] = dt.dt.hour
    out["day_of_week"] = dt.dt.dayofweek
    out["day_name"] = dt.dt.day_name()
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_rush_hour"] = (
        (~out["is_weekend"].astype(bool))
        & (((out["hour"] >= 7) & (out["hour"] <= 9)) | ((out["hour"] >= 16) & (out["hour"] <= 19)))
    ).astype(int)

    # Cyclical hour encoding
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    # Route & train features
    out["train_type"] = out["train_type"].fillna("UNKNOWN").astype(str)
    out["station_name"] = out["station_name"].fillna("UNKNOWN").astype(str)
    out["final_destination_station"] = out["final_destination_station"].fillna("UNKNOWN").astype(str)
    out["route_pair"] = out["station_name"] + " → " + out["final_destination_station"]
    out["train_line_station_num"] = pd.to_numeric(out["train_line_station_num"], errors="coerce").fillna(1)
    out["is_additional_stop"] = out["is_additional_stop"].fillna(False).astype(int)
    out["is_replacement_train"] = out["is_replacement_train"].fillna(False).astype(int)

    # Station congestion proxy: trips per station per hour
    station_hour_counts = (
        out.groupby(["station_name", "hour_ts"])["id"]
        .transform("count")
        .fillna(1)
    )
    out["station_congestion"] = station_hour_counts

    # Weather features
    for col, default in [
        ("temperature_c", 5.0),
        ("precipitation_mm", 0.0),
        ("rain_mm", 0.0),
        ("wind_speed_kmh", 10.0),
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(default)

    out["is_rainy"] = (out["rain_mm"] > 0.1).astype(int)
    out["is_windy"] = (out["wind_speed_kmh"] > 25.0).astype(int)

    return out


NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "train_line_station_num",
    "is_additional_stop",
    "is_replacement_train",
    "station_congestion",
    "temperature_c",
    "precipitation_mm",
    "rain_mm",
    "wind_speed_kmh",
    "is_rainy",
    "is_windy",
]

CATEGORICAL_FEATURES = ["train_type"]
