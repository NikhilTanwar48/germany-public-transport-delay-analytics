"""Generate publication-quality EDA & model evaluation plots in outputs/figures/."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from features import engineer_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "trips_150k.parquet"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
FI_PATH = ROOT_DIR / "models" / "feature_importance.csv"
FIG_DIR = ROOT_DIR / "outputs" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = engineer_features(pd.read_parquet(DATA_PATH))

    # 1. Peak Delay Hours: Weekday vs. Weekend
    hourly = (
        df.groupby(["hour", "is_weekend"], as_index=False)["is_delayed_gt5"]
        .mean()
        .assign(
            DayType=lambda x: np.where(x["is_weekend"] == 1, "Weekend", "Weekday"),
            DelayRatePct=lambda x: x["is_delayed_gt5"] * 100,
        )
    )
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly, x="hour", y="DelayRatePct", hue="DayType", marker="o", linewidth=2.2)
    plt.title("Peak Delay Hours: Weekday vs. Weekend (>5 Min Delay Rate)", fontsize=13, fontweight="bold")
    plt.xlabel("Hour of Day")
    plt.ylabel("Trips Delayed >5 Min (%)")
    plt.xticks(range(0, 24, 2))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_peak_delay_hours_weekday_vs_weekend.png", dpi=150)
    plt.close()

    # 2. High-Risk Train Types & Top Delayed Routes
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    by_type = (
        df.groupby("train_type", as_index=False)
        .agg(trips=("id", "count"), delay_rate=("is_delayed_gt5", "mean"))
        .query("trips >= 200")
        .sort_values("delay_rate", ascending=False)
        .head(10)
    )
    by_type["delay_rate_pct"] = by_type["delay_rate"] * 100
    sns.barplot(data=by_type, x="train_type", y="delay_rate_pct", hue="train_type", palette="Reds_r", legend=False, ax=axes[0])
    axes[0].set_title("High-Risk Train Types (>5 Min Delay %)", fontweight="bold")
    axes[0].set_xlabel("Train Type")
    axes[0].set_ylabel("Delay >5 Min (%)")

    top_routes = (
        df[df["station_name"] != df["final_destination_station"]]
        .groupby("route_pair", as_index=False)
        .agg(trips=("id", "count"), delay_rate=("is_delayed_gt5", "mean"))
        .query("trips >= 50")
        .sort_values("delay_rate", ascending=False)
        .head(10)
    )
    top_routes["delay_rate_pct"] = top_routes["delay_rate"] * 100
    sns.barplot(data=top_routes, y="route_pair", x="delay_rate_pct", hue="route_pair", palette="OrRd_r", legend=False, ax=axes[1])
    axes[1].set_title("Top 10 High-Risk Routes (min. 50 trips)", fontweight="bold")
    axes[1].set_xlabel("Delay >5 Min (%)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_high_risk_train_types_and_routes.png", dpi=150)
    plt.close()

    # 3. Key Delay Drivers: Rush Hour, Rainfall, Station Congestion
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    rush_df = (
        df.groupby("is_rush_hour", as_index=False)["is_delayed_gt5"]
        .mean()
        .assign(
            Period=lambda x: np.where(x["is_rush_hour"] == 1, "Rush Hour", "Off-Peak"),
            DelayRatePct=lambda x: x["is_delayed_gt5"] * 100,
        )
    )
    sns.barplot(data=rush_df, x="Period", y="DelayRatePct", hue="Period", palette="Blues_d", legend=False, ax=axes[0])
    axes[0].set_title("Rush Hour Impact", fontweight="bold")
    axes[0].set_ylabel("Delay >5 Min (%)")

    rain_df = (
        df.groupby("is_rainy", as_index=False)["is_delayed_gt5"]
        .mean()
        .assign(
            Weather=lambda x: np.where(x["is_rainy"] == 1, "Rainy (>0.1mm)", "Dry"),
            DelayRatePct=lambda x: x["is_delayed_gt5"] * 100,
        )
    )
    sns.barplot(data=rain_df, x="Weather", y="DelayRatePct", hue="Weather", palette="Teal_d" if False else "GnBu_d", legend=False, ax=axes[1])
    axes[1].set_title("Rainfall Impact", fontweight="bold")
    axes[1].set_ylabel("Delay >5 Min (%)")

    df["congestion_bin"] = pd.cut(
        df["station_congestion"],
        bins=[0, 1, 3, 10, 10000],
        labels=["1/hr", "2-3/hr", "4-10/hr", ">10/hr"],
    )
    cong_df = (
        df.groupby("congestion_bin", as_index=False, observed=True)["is_delayed_gt5"]
        .mean()
        .assign(DelayRatePct=lambda x: x["is_delayed_gt5"] * 100)
    )
    sns.barplot(data=cong_df, x="congestion_bin", y="DelayRatePct", hue="congestion_bin", palette="YlOrRd", legend=False, ax=axes[2])
    axes[2].set_title("Station Congestion Impact", fontweight="bold")
    axes[2].set_xlabel("Congestion Quartile")
    axes[2].set_ylabel("Delay >5 Min (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_delay_drivers_rush_rain_congestion.png", dpi=150)
    plt.close()

    # 4. Model Comparison
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    res_df = pd.DataFrame(metrics["results"]).melt(id_vars="model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=res_df, x="model", y="Score", hue="Metric", palette="viridis")
    plt.title("Model Performance Comparison (Held-Out 20% Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_model_comparison.png", dpi=150)
    plt.close()

    # 5. Feature Importance
    if FI_PATH.exists():
        fi_df = pd.read_csv(FI_PATH).head(12).sort_values("importance", ascending=True)
        plt.figure(figsize=(9, 5.5))
        plt.barh(fi_df["feature"], fi_df["importance"], color="#2b5c8f")
        plt.title(f"Top 12 Feature Importances ({metrics['best_model']})", fontsize=13, fontweight="bold")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "05_feature_importance.png", dpi=150)
        plt.close()

    print(f"Generated 5 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
