"""Reusable training utilities: feature selection, pipeline construction, metrics, quantiles, diurnal profiles."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

log = logging.getLogger(__name__)

TARGET = "Real_Used_Volume"
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]


def get_feature_columns(df: pd.DataFrame) -> tuple[list, list, str]:
    """Returns (numeric_features, categorical_features, target)."""
    exclude = {TARGET, "Datetime", "TEPCO_Forecast_MW", "TEPCO_Utilization_Pct", "Forecast_MW"}
    cat_cols = ["Season"]
    num_cols = [
        c for c in df.columns
        if c not in exclude and c not in cat_cols
    ]
    return num_cols, cat_cols, TARGET


def build_pipeline(model_type: str = "GradientBoosting", model_params: Optional[dict] = None) -> Pipeline:
    """ColumnTransformer (StandardScaler + OrdinalEncoder) + chosen regressor."""
    numeric_transformer = StandardScaler()
    season_transformer = OrdinalEncoder(
        categories=[SEASON_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, []),   # filled in train()
            ("cat", season_transformer, ["Season"]),
        ],
        remainder="drop",
    )

    model_params = model_params or {}

    if model_type == "GradientBoosting":
        regressor = GradientBoostingRegressor(
            n_estimators=model_params.get("n_estimators", 300),
            learning_rate=model_params.get("learning_rate", 0.07),
            max_depth=model_params.get("max_depth", 5),
            min_samples_split=model_params.get("min_samples_split", 4),
            subsample=model_params.get("subsample", 0.85),
            random_state=42,
            verbose=0,
        )
    elif model_type == "RandomForest":
        regressor = RandomForestRegressor(
            n_estimators=model_params.get("n_estimators", 200),
            max_depth=model_params.get("max_depth", 20),
            min_samples_split=model_params.get("min_samples_split", 4),
            min_samples_leaf=model_params.get("min_samples_leaf", 1),
            max_features=model_params.get("max_features", 1.0),
            n_jobs=-1,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def train_quantile_pack(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    num_cols: list[str],
    out_path: str,
) -> str:
    """Train and persist quantile models (P10/P50/P90) for uncertainty bands."""

    quantiles = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
    models = {}

    for name, alpha in quantiles.items():
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                (
                    "cat",
                    OrdinalEncoder(
                        categories=[SEASON_ORDER],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    ["Season"],
                ),
            ],
            remainder="drop",
        )

        q_model = GradientBoostingRegressor(
            loss="quantile",
            alpha=alpha,
            n_estimators=300,
            learning_rate=0.07,
            max_depth=5,
            min_samples_split=4,
            subsample=0.85,
            random_state=42,
        )

        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", q_model),
        ])
        pipe.fit(X_train, y_train)
        models[name] = pipe

    quantile_path = str(Path(out_path).with_name(f"{Path(out_path).stem}_quantiles.pkl"))
    Path(quantile_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipelines": models,
            "quantiles": quantiles,
            "trained_at": datetime.now().isoformat(),
            "source_model_path": out_path,
        },
        quantile_path,
        compress=3,
    )
    return quantile_path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    return {
        "MAE":    round(float(mae), 3),
        "RMSE":   round(float(rmse), 3),
        "R2":     round(float(r2), 5),
        "MAPE_%": round(float(mape), 3),
    }


def generate_diurnal_profile(df: pd.DataFrame, out_dir: str = "data") -> str:
    """Generate diurnal correction profile JSON from the training DataFrame."""
    season_for_month = {
        1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn",
        11: "Autumn", 12: "Winter",
    }

    df = df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["_hour"] = df["Datetime"].dt.hour
    df["_month"] = df["Datetime"].dt.month
    df["_season"] = df["_month"].map(season_for_month)

    overall_mean = df[TARGET].mean()
    hourly_means = df.groupby("_hour")[TARGET].mean()
    base = (hourly_means / overall_mean).to_dict()

    seasonal = {}
    for season in ["Spring", "Summer", "Autumn", "Winter"]:
        sdf = df[df["_season"] == season]
        if sdf.empty:
            continue
        smean = sdf[TARGET].mean()
        shourly = sdf.groupby("_hour")[TARGET].mean()
        seasonal[season] = {str(h): round(float(v), 6) for h, v in (shourly / smean).items()}

    profile = {
        "version": "1.0",
        "description": "Diurnal correction multipliers computed from training data",
        "base_profile": {str(h): round(float(v), 6) for h, v in base.items()},
        "seasonal_profiles": seasonal,
    }

    out_path_json = str(Path(out_dir) / "diurnal_profile.json")
    Path(out_path_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path_json, "w") as f:
        json.dump(profile, f, indent=2)
    log.info("── Saved diurnal profile → %s", out_path_json)
    return out_path_json
