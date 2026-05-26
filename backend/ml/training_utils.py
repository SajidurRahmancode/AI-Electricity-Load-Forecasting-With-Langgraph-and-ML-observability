# We collect our core machine learning training utilities here, managing feature
# selection, scikit-learn pipeline construction, metric calculations, and quantile modeling.

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

log = logging.getLogger(__name__)

TARGET = "Real_Used_Volume"
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]


@dataclass
class RegressionMetricsPayload:
    mae: float
    rmse: float
    r2: float
    mape_pct: float

    def to_dict(self) -> dict:
        return {
            "MAE": self.mae,
            "RMSE": self.rmse,
            "R2": self.r2,
            "MAPE_%": self.mape_pct,
        }


@dataclass
class QuantileArtifactPayload:
    pipelines: Dict[str, Pipeline]
    quantiles: Dict[str, float]
    trained_at: str
    source_model_path: str

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


def get_feature_columns(df: pd.DataFrame) -> tuple[list, list, str]:
    # Separates our DataFrame columns into distinct lists for numerical features, categorical features, and the target variable.
    exclude = {TARGET}
    cat_cols = ["Season"]
    num_cols = [
        c for c in df.columns
        if c not in exclude and c not in cat_cols
    ]
    return num_cols, cat_cols, TARGET


def build_pipeline(model_type: str = "GradientBoosting", model_params: Optional[dict] = None) -> Pipeline:
    # Assembles a scikit-learn Pipeline combining our data preprocessors with the chosen Gradient Boosting regressor.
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
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])

# Trains three separate Gradient Boosting regressors using quantile loss (0.1, 0.5, 0.9),
# saving the model bundle as a single pickle file under the name [MODEL_PATH]_quantiles.pkl.
def train_quantile_pack(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    num_cols: list[str],
    out_path: str,
) -> str:

    quantiles = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
    models = {}

    # Helper function to create the preprocessor pipeline for each quantile model
    def _make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OrdinalEncoder(categories=[SEASON_ORDER], handle_unknown="use_encoded_value", unknown_value=-1), ["Season"]),
            ],
            remainder="drop",
        )
    
    # Iterate over the quantiles and train the model for each quantile
    for name, alpha in quantiles.items():
        pipe = Pipeline([
            ("preprocessor", _make_preprocessor()),
            ("regressor", GradientBoostingRegressor(
                loss="quantile", alpha=alpha,
                n_estimators=300, learning_rate=0.07,
                max_depth=5, min_samples_split=4,
                subsample=0.85, random_state=42,
            )),
        ])
        pipe.fit(X_train, y_train)
        models[name] = pipe

    quantile_path = str(Path(out_path).with_name(f"{Path(out_path).stem}_quantiles.pkl"))
    Path(quantile_path).parent.mkdir(parents=True, exist_ok=True)
    payload = QuantileArtifactPayload(
        pipelines=models,
        quantiles=quantiles,
        trained_at=datetime.now().isoformat(),
        source_model_path=out_path,
    )
    joblib.dump(payload.to_dict(), quantile_path, compress=3)
    return quantile_path

# Computes standard regression metrics (MAE, RMSE, R2, MAPE) using numpy and sklearn.
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    payload = RegressionMetricsPayload(
        mae=round(float(mae), 3),
        rmse=round(float(rmse), 3),
        r2=round(float(r2), 5),
        mape_pct=round(float(mape), 3),
    )
    return payload.to_dict()

