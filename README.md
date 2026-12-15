# Germany Public Transport Delay Analytics

End-to-end machine learning and data analytics pipeline analyzing **150,000 real Deutsche Bahn trip records** (sampled from 14.4M+ November 2026 records) enriched with **hourly German weather data** from Open-Meteo to identify delay drivers and predict delays over 5 minutes (`delay_in_min > 5`).

---

## Key Highlights
- **Real-World Data**: Sourced from `piebro/deutsche-bahn-data` (Hugging Face) and Open-Meteo historical weather API across 6 major German rail hubs (Berlin, München, Hamburg, Frankfurt, Köln, Stuttgart).
- **Feature Engineering**: Built time-based (`hour`, `is_weekend`, `is_rush_hour`, cyclical `hour_sin`/`hour_cos`), route/station (`train_type`, `station_congestion`, train-only smoothed target encodings), and weather (`temperature_c`, `rain_mm`, `wind_speed_kmh`, `is_rainy`, `is_windy`) features.
- **Model Benchmarking**: Trained and evaluated Logistic Regression, Random Forest, and XGBoost on an 80/20 stratified split (16.59% positive class rate).

---

## Model Performance (Held-Out 20% Test Set)

| Model | F1-Score | Precision | Recall | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.4197 | 0.3073 | 0.6614 | 0.7451 |
| Random Forest | 0.4317 | 0.3192 | 0.6669 | 0.7646 |
| **XGBoost** | **0.4441** | **0.3285** | **0.6850** | **0.7747** |

---

## Exploratory Data Analysis & Visuals

### 1. Peak Delay Hours: Weekday vs. Weekend
![Peak Delay Hours](outputs/figures/01_peak_delay_hours_weekday_vs_weekend.png)

### 2. High-Risk Train Types & Routes
![High-Risk Train Types and Routes](outputs/figures/02_high_risk_train_types_and_routes.png)

### 3. Key Delay Drivers (Rush Hour, Rainfall, Station Congestion)
![Delay Drivers](outputs/figures/03_delay_drivers_rush_rain_congestion.png)

### 4. Model Comparison & Feature Importances
| Model Comparison | Top Feature Importances |
| :---: | :---: |
| ![Model Comparison](outputs/figures/04_model_comparison.png) | ![Feature Importance](outputs/figures/05_feature_importance.png) |

---

## Project Structure

```
├── src/
│   ├── download_data.py   # Downloads Deutsche Bahn Parquet (Hugging Face) & Open-Meteo weather
│   ├── features.py        # Time, route, station congestion, and weather feature engineering
│   ├── train.py           # Trains Logistic Regression, Random Forest, and XGBoost
│   ├── eda_and_plots.py   # Generates EDA & model evaluation figures
│   └── predict.py         # CLI for predicting >5 min delay probability
├── models/
│   ├── metrics.json       # Held-out 20% test set evaluation metrics
│   └── feature_importance.csv
├── outputs/figures/       # Generated PNG charts for EDA & model evaluation
├── requirements.txt
└── .gitignore
```

---

## Quickstart

```bash
pip install -r requirements.txt
python3 src/download_data.py
python3 src/train.py
python3 src/eda_and_plots.py
python3 src/predict.py --train-type ICE --station "Frankfurt(Main)Hbf" --dest "München Hbf" --hour 8 --rain 2.5
```
