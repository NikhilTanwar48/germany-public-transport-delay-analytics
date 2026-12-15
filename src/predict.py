"""CLI & module for predicting >5 min delay risk using the trained model."""

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"


def predict_delay(
    train_type: str,
    station_name: str,
    final_destination_station: str,
    hour: int,
    day_of_week: int,
    station_congestion: int = 20,
    temperature_c: float = 6.0,
    rain_mm: float = 0.0,
    wind_speed_kmh: float = 15.0,
) -> float:
    """Return predicted probability of a >5 minute delay."""
    bundle = joblib.load(MODEL_PATH)
    encoders = bundle["target_encoders"]
    g_mean = encoders["global_mean"]

    is_weekend = int(day_of_week >= 5)
    is_rush_hour = int((not is_weekend) and ((7 <= hour <= 9) or (16 <= hour <= 19)))

    row = pd.DataFrame(
        [
            {
                "hour": hour,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "is_rush_hour": is_rush_hour,
                "hour_sin": np.sin(2 * np.pi * hour / 24.0),
                "hour_cos": np.cos(2 * np.pi * hour / 24.0),
                "train_line_station_num": 5,
                "is_additional_stop": 0,
                "is_replacement_train": 0,
                "station_congestion": station_congestion,
                "temperature_c": temperature_c,
                "precipitation_mm": rain_mm,
                "rain_mm": rain_mm,
                "wind_speed_kmh": wind_speed_kmh,
                "is_rainy": int(rain_mm > 0.1),
                "is_windy": int(wind_speed_kmh > 25.0),
                "station_delay_rate": encoders["station_name"].get(station_name, g_mean),
                "dest_delay_rate": encoders["final_destination_station"].get(
                    final_destination_station, g_mean
                ),
                "train_type": train_type,
            }
        ]
    )
    return float(bundle["pipeline"].predict_proba(row)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict >5 min German train delay probability")
    parser.add_argument("--train-type", default="ICE")
    parser.add_argument("--station", default="Frankfurt(Main)Hbf")
    parser.add_argument("--dest", default="München Hbf")
    parser.add_argument("--hour", type=int, default=8)
    parser.add_argument("--day", type=int, default=0, help="0=Mon .. 6=Sun")
    parser.add_argument("--congestion", type=int, default=25)
    parser.add_argument("--rain", type=float, default=0.0)
    args = parser.parse_args()

    prob = predict_delay(
        train_type=args.train_type,
        station_name=args.station,
        final_destination_station=args.dest,
        hour=args.hour,
        day_of_week=args.day,
        station_congestion=args.congestion,
        rain_mm=args.rain,
    )
    print(f"Predicted >5 min delay probability: {prob:.1%}")


if __name__ == "__main__":
    main()
