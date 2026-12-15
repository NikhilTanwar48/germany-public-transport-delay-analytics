"""Train Logistic Regression, Random Forest, and XGBoost for >5 min delay prediction."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, engineer_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "trips_150k.parquet"
MODELS_DIR = ROOT_DIR / "models"


def add_target_encodings(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str = "is_delayed_gt5"
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute smoothed target encoding on train_df only to prevent leakage."""
    global_mean = float(train_df[target_col].mean())
    smoothing = 20.0
    encoders = {"global_mean": global_mean}

    for col, new_col in [
        ("station_name", "station_delay_rate"),
        ("final_destination_station", "dest_delay_rate"),
    ]:
        stats = train_df.groupby(col)[target_col].agg(["count", "mean"])
        smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (
            stats["count"] + smoothing
        )
        mapping = smoothed.to_dict()
        encoders[col] = mapping
        train_df[new_col] = train_df[col].map(mapping).fillna(global_mean)
        test_df[new_col] = test_df[col].map(mapping).fillna(global_mean)

    return train_df, test_df, encoders


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {DATA_PATH} ...")
    raw_df = pd.read_parquet(DATA_PATH)
    df = engineer_features(raw_df)

    pos_rate = df["is_delayed_gt5"].mean()
    print(f"Dataset shape: {df.shape}, >5 min delay rate: {pos_rate:.2%}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["is_delayed_gt5"]
    )
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df, test_df, target_encoders = add_target_encodings(train_df, test_df)

    feature_cols = NUMERIC_FEATURES + ["station_delay_rate", "dest_delay_rate"] + CATEGORICAL_FEATURES
    num_cols = NUMERIC_FEATURES + ["station_delay_rate", "dest_delay_rate"]

    X_train, y_train = train_df[feature_cols], train_df["is_delayed_gt5"]
    X_test, y_test = test_df[feature_cols], test_df["is_delayed_gt5"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []
    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        print(f"Training {name} ...")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        f1 = float(f1_score(y_test, preds))
        prec = float(precision_score(y_test, preds))
        rec = float(recall_score(y_test, preds))
        auc = float(roc_auc_score(y_test, probs))

        results.append(
            {
                "model": name,
                "f1_score": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "roc_auc": round(auc, 4),
            }
        )
        print(f"  {name}: F1={f1:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, ROC-AUC={auc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipe

    # Save best model & metadata
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "target_encoders": target_encoders,
            "feature_cols": feature_cols,
            "best_model_name": best_name,
        },
        MODELS_DIR / "best_model.joblib",
    )

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # Save feature importances if available
    clf_step = best_pipeline.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        prep = best_pipeline.named_steps["prep"]
        cat_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
        all_names = num_cols + cat_names
        fi = pd.DataFrame(
            {"feature": all_names, "importance": clf_step.feature_importances_}
        ).sort_values("importance", ascending=False)
        fi.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    print(f"\nBest model: {best_name} (F1={best_f1:.4f}) saved to {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
