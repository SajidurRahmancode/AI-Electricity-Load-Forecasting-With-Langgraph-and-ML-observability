"""
train_electricity_model.py
==========================
Trains a GradientBoosting and RandomForest model on the Tokyo electricity load
data (half-hourly, 365 days) and saves the best one as:
    data/electricity_load_model_v2.pkl

The saved artifact is a dict:
    {
        "pipeline":       sklearn Pipeline (ColumnTransformer + model),
        "feature_names":  list[str]  — exact column names fed to the pipeline,
        "target":         "Real_Used_Volume",
        "metrics":        {mae, rmse, r2, mape},
        "feature_importances": {col: importance},
        "trained_at":     ISO timestamp,
        "model_type":     "GradientBoosting" | "RandomForest",
        "version":        "1.0",
    }

Once saved, the Flask app can load this pkl and predict without the CSV.

Usage:
    .\\flasking_py311\\Scripts\\python.exe train_electricity_model.py
            [--csv  data/Generated_electricity_load_japan_past365days.csv]
            [--out  data/electricity_load_model_v2.pkl]
            [--compare]     # compare both models
            [--no-plot]     # skip feature importance plot
"""

import argparse
import json
import logging
import sys
import time
import warnings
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

from backtest_walkforward import evaluate_promotion_gate, run_walkforward_backtests
from backend.data_loader import load_training_dataframe
from backend.data_quality_gates import assert_training_quality
from backend.feature_engineering import FORWARD_FORECAST_FEATURES, build_features
from backend.model_registry import normalize_region_slug

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

DEFAULT_CSV = "data/Generated_electricity_load_japan_past365days.csv"
DEFAULT_PKL = "data/electricity_model_rf.pkl"
TARGET      = "Real_Used_Volume"

SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]


def _check_artifact_pin(
    out_path: str,
    new_metrics: dict,
    promotion_metric: str = "MAE",
) -> None:
    """Refuse to overwrite a promoted artifact with a worse model.

    Loads the existing pkl at *out_path* and compares *new_metrics* against
    its stored test metrics on *promotion_metric* (lower-is-better).  If the
    existing artifact passed its promotion gate and the new model is worse,
    raises ``RuntimeError`` so the caller can decide to ``--force-overwrite``.
    """
    path = Path(out_path)
    if not path.exists():
        return

    try:
        existing = joblib.load(path)
    except Exception as exc:
        log.warning("── Artifact pin: could not load existing %s (%s); allowing overwrite", out_path, exc)
        return

    gate = existing.get("promotion_gate") or {}
    if not gate.get("passed"):
        return

    old_val = (existing.get("test_metrics") or {}).get(promotion_metric)
    new_val = new_metrics.get(promotion_metric)
    if old_val is None or new_val is None:
        return

    if new_val > old_val:
        raise RuntimeError(
            f"Artifact pin: new model {promotion_metric}={new_val:.3f} is worse "
            f"than existing promoted artifact {promotion_metric}={old_val:.3f} at "
            f"{out_path}. Use --force-overwrite to bypass."
        )
    log.info(
        "── Artifact pin: new %s=%.3f beats existing %.3f — overwrite allowed",
        promotion_metric, new_val, old_val,
    )


def get_feature_columns(df: pd.DataFrame) -> tuple[list, list, str]:
    """
    Returns (numeric_features, categorical_features, target).
    Categorical features here are only 'Season' (ordinal).
    """
    exclude = {TARGET}
    cat_cols = ["Season"]
    num_cols = [
        c for c in df.columns
        if c not in exclude and c not in cat_cols
    ]
    return num_cols, cat_cols, TARGET


# ─── Build sklearn pipeline ───────────────────────────────────────────────────

def build_pipeline(model_type: str = "GradientBoosting", model_params: Optional[dict] = None) -> Pipeline:
    """
    ColumnTransformer:
        numeric  → StandardScaler
        Season   → OrdinalEncoder (Spring < Summer < Autumn < Winter)
    Then the chosen regressor.
    """
    numeric_transformer = StandardScaler()
    season_transformer  = OrdinalEncoder(
        categories=[SEASON_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    # Placeholder; actual column lists are set in train()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, []),   # filled in train()
            ("cat", season_transformer,  ["Season"]),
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


def _train_quantile_pack(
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


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    # MAPE: avoid division by zero
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    return {
        "MAE":        round(float(mae),  3),
        "RMSE":       round(float(rmse), 3),
        "R2":         round(float(r2),   5),
        "MAPE_%":     round(float(mape), 3),
    }


# ─── Training ─────────────────────────────────────────────────────────────────

def _generate_diurnal_profile(df: pd.DataFrame, out_dir: str = "data") -> str:
    """Generate diurnal correction profile JSON from the training DataFrame.

    Computes hourly_mean / overall_mean for each hour (0-23), plus seasonal
    variants.  Saves to ``{out_dir}/diurnal_profile.json``.
    """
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


def train(
    csv_path: str,
    out_path:  str,
    model_type: str = "GradientBoosting",
    test_ratio: float = 0.2,
    real_data_path: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
    enable_quality_gates: bool = True,
    enable_backtesting: bool = True,
    enforce_promotion_gate: bool = True,
    min_train_months: int = 3,
    min_train_seasons: int = 2,
    promotion_metric: str = "MAE",
    region: str = "Tokyo",
    train_quantiles: bool = True,
    model_params: Optional[dict] = None,
    forward_features_only: bool = False,
    generate_diurnal_profile: bool = False,
    force_overwrite: bool = False,
) -> dict:
    """
    Full pipeline: load → engineer → split → train → evaluate → save.
    Returns the metrics dict.
    """
    log.info("── Loading training data (real-first policy)")
    raw, data_source = load_training_dataframe(
        fallback_csv_path=csv_path,
        real_data_path=real_data_path,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    log.info("   Loaded %d rows × %d cols", *raw.shape)
    log.info(
        "   Source=%s path=%s fallback=%s",
        data_source.source_type,
        data_source.source_path,
        data_source.used_fallback,
    )

    quality_report = None
    if enable_quality_gates:
        quality_result = assert_training_quality(raw)
        quality_report = quality_result.to_dict()
        if quality_result.warnings:
            log.warning("── Data quality warnings: %s", quality_result.warnings)
        log.info("── Data quality gates passed")
    else:
        log.warning("── Data quality gates are disabled for this run")

    if generate_diurnal_profile:
        log.info("── Generating diurnal profile from training data …")
        _generate_diurnal_profile(raw, out_dir=str(Path(out_path).parent))

    log.info("── Engineering features …")
    df_with_time = build_features(raw, keep_datetime=True)
    df = df_with_time.drop(columns=["Datetime"], errors="ignore")
    log.info("   Feature matrix: %d rows × %d cols", *df.shape)

    num_cols, cat_cols, target = get_feature_columns(df)
    all_features = num_cols + cat_cols

    if forward_features_only:
        available = [c for c in FORWARD_FORECAST_FEATURES if c in df.columns]
        dropped = sorted(set(all_features) - set(available))
        log.info("── Forward-features mode: keeping %d of %d features (dropping %d)",
                 len(available), len(all_features), len(dropped))
        if dropped:
            log.info("   Dropped: %s", dropped[:10])
        all_features = available
        cat_cols = [c for c in cat_cols if c in available]
        num_cols = [c for c in available if c not in cat_cols]

    # Lag/rolling features create cold-start rows with insufficient history.
    # Drop rows with incomplete feature windows to keep training stable.
    feature_frame = df[all_features + [target]].copy()
    complete_mask = feature_frame.notna().all(axis=1)
    dropped_rows = int((~complete_mask).sum())
    if dropped_rows:
        log.info("── Dropping %d cold-start rows with incomplete lag/rolling features", dropped_rows)
        df = df.loc[complete_mask].reset_index(drop=True)
        df_with_time = df_with_time.loc[complete_mask].reset_index(drop=True)
        if not forward_features_only:
            num_cols, cat_cols, target = get_feature_columns(df)
            all_features = num_cols + cat_cols

    X = df[all_features]
    y = df[target].values

    # Chronological split (keep temporal order to avoid data leakage)
    split_idx = int(len(df) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx],       y[split_idx:]

    log.info(
        "── Chronological split: train=%d  test=%d  (%.0f%% / %.0f%%)",
        len(X_train), len(X_test),
        (1 - test_ratio) * 100,
        test_ratio * 100,
    )

    # Wire the numeric feature list into the pipeline
    pipe = build_pipeline(model_type, model_params=model_params)
    pipe.named_steps["preprocessor"].transformers[0] = (
        "num", StandardScaler(), num_cols
    )

    log.info("── Training %s …", model_type)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0
    log.info("   Training done in %.1fs", elapsed)

    y_pred_train = pipe.predict(X_train)
    y_pred_test  = pipe.predict(X_test)

    quantile_pack_path = None
    if train_quantiles:
        log.info("── Training uncertainty quantile models (P10/P50/P90) …")
        quantile_pack_path = _train_quantile_pack(
            X_train=X_train,
            y_train=y_train,
            num_cols=num_cols,
            out_path=out_path,
        )
        log.info("── Saved quantile pack → %s", quantile_pack_path)

    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics  = compute_metrics(y_test,  y_pred_test)

    log.info("── Train metrics: %s", json.dumps(train_metrics))
    log.info("── Test  metrics: %s", json.dumps(test_metrics))

    backtest_report = None
    promotion_gate = None
    if enable_backtesting:
        log.info("── Running walk-forward backtests (monthly + seasonal) …")

        def _make_pipeline() -> Pipeline:
            p = build_pipeline(model_type, model_params=model_params)
            p.named_steps["preprocessor"].transformers[0] = (
                "num", StandardScaler(), num_cols
            )
            return p

        backtest_report = run_walkforward_backtests(
            df_with_time=df_with_time,
            feature_names=all_features,
            target_col=TARGET,
            make_pipeline=_make_pipeline,
            min_train_months=min_train_months,
            min_train_seasons=min_train_seasons,
        )
        log.info("── Monthly backtest folds: %s", backtest_report["monthly"].get("fold_count", 0))
        log.info("── Seasonal backtest folds: %s", backtest_report["seasonal"].get("fold_count", 0))

        promotion_gate = evaluate_promotion_gate(
            backtest_report=backtest_report,
            metric=promotion_metric,
        )
        log.info("── Promotion gate (%s): %s", promotion_metric, "PASS" if promotion_gate["passed"] else "FAIL")
        if not promotion_gate["passed"]:
            log.warning("── Gate failures: %s", promotion_gate["failed_against"])

        if enforce_promotion_gate and not promotion_gate["passed"]:
            raise RuntimeError(
                "Model promotion gate failed; model did not beat all baselines "
                f"for metric={promotion_metric}."
            )
    else:
        log.warning("── Walk-forward backtesting is disabled for this run")

    # Feature importances (from regressor)
    regressor = pipe.named_steps["regressor"]
    # After ColumnTransformer: num_cols come first, then season ordinal
    transformed_names = num_cols + ["Season"]
    importances = {
        name: round(float(imp), 6)
        for name, imp in zip(
            transformed_names,
            regressor.feature_importances_,
        )
    }
    top5 = sorted(importances.items(), key=lambda x: -x[1])[:5]
    log.info("── Top-5 features: %s", top5)

    # Save artifact
    artifact = {
        "pipeline":             pipe,
        "feature_names":        all_features,
        "num_feature_names":    num_cols,
        "cat_feature_names":    cat_cols,
        "target":               TARGET,
        "train_metrics":        train_metrics,
        "test_metrics":         test_metrics,
        "feature_importances":  importances,
        "trained_at":           datetime.now().isoformat(),
        "model_type":           model_type,
        "model_params":         model_params or {},
        "train_size":           len(X_train),
        "test_size":            len(X_test),
        "version":              "2.0",
        "artifact_schema_version": "2.0",
        "feature_contract_version": "2.0",
        "region":               normalize_region_slug(region),
        "csv_source":           str(csv_path),
        "data_source":          data_source.to_dict(),
        "quality_gates":        quality_report,
        "backtest_report":      backtest_report,
        "promotion_gate":       promotion_gate,
        "quantile_pack_path":   quantile_pack_path,
        "season_order":         SEASON_ORDER,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not force_overwrite:
        _check_artifact_pin(out_path, test_metrics, promotion_metric)

    joblib.dump(artifact, out, compress=3)
    size_kb = out.stat().st_size / 1024
    log.info("── Saved → %s  (%.1f KB)", out, size_kb)

    return artifact


# ─── Comparison mode ─────────────────────────────────────────────────────────

def compare_models(
    csv_path: str,
    real_data_path: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
    enable_quality_gates: bool = True,
    enable_backtesting: bool = True,
    enforce_promotion_gate: bool = True,
    min_train_months: int = 3,
    min_train_seasons: int = 2,
    promotion_metric: str = "MAE",
    region: str = "Tokyo",
    train_quantiles: bool = True,
    focus_mae_tuning: bool = False,
) -> dict:
    """Train both models and print comparison; return metrics dict."""
    log.info("═══ Comparing candidate models%s ═══", " (focused MAE tuning)" if focus_mae_tuning else "")
    results = {}
    run_errors = {}
    candidate_specs = [
        {"id": "GradientBoosting", "model_type": "GradientBoosting", "model_params": {}},
        {"id": "RandomForest", "model_type": "RandomForest", "model_params": {}},
    ]

    if focus_mae_tuning:
        candidate_specs = [
            {"id": "GB_depth4_lr005_n500", "model_type": "GradientBoosting", "model_params": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 4, "min_samples_split": 4, "subsample": 0.9}},
            {"id": "GB_depth3_lr004_n700", "model_type": "GradientBoosting", "model_params": {"n_estimators": 700, "learning_rate": 0.04, "max_depth": 3, "min_samples_split": 6, "subsample": 0.9}},
            {"id": "GB_depth3_lr003_n900", "model_type": "GradientBoosting", "model_params": {"n_estimators": 900, "learning_rate": 0.03, "max_depth": 3, "min_samples_split": 8, "subsample": 0.95}},
            {"id": "RF_n500_depth18", "model_type": "RandomForest", "model_params": {"n_estimators": 500, "max_depth": 18, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"}},
            {"id": "RF_n700_depth24", "model_type": "RandomForest", "model_params": {"n_estimators": 700, "max_depth": 24, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 0.7}},
        ]

    for spec in candidate_specs:
        candidate_id = spec["id"]
        mtype = spec["model_type"]
        model_params = spec["model_params"]
        log.info("")
        log.info(">>> %s (%s)", candidate_id, mtype)
        if model_params:
            log.info("    params=%s", model_params)
        tmp_path = str(Path("data") / ".tmp_models" / f"{candidate_id}.tmp.pkl")
        try:
            artifact = train(
                csv_path,
                tmp_path,
                model_type=mtype,
                real_data_path=real_data_path,
                allow_synthetic_fallback=allow_synthetic_fallback,
                enable_quality_gates=enable_quality_gates,
                enable_backtesting=enable_backtesting,
                enforce_promotion_gate=enforce_promotion_gate,
                min_train_months=min_train_months,
                min_train_seasons=min_train_seasons,
                promotion_metric=promotion_metric,
                region=region,
                train_quantiles=train_quantiles,
                model_params=model_params,
            )
            results[candidate_id] = {
                "test_metrics": artifact["test_metrics"],
                "model_type": mtype,
                "model_params": model_params,
            }
        except Exception as exc:
            run_errors[candidate_id] = str(exc)
            log.error("%s failed comparison run: %s", candidate_id, exc)

    log.info("")
    log.info("═══ Comparison summary ═══")
    for candidate_id, item in results.items():
        m = item["test_metrics"]
        log.info("  %-20s  MAE=%.2f  RMSE=%.2f  R²=%.4f  MAPE=%.2f%%",
                 candidate_id, m["MAE"], m["RMSE"], m["R2"], m["MAPE_%"])

    if not results:
        raise RuntimeError(
            "No candidate model passed comparison. Errors: "
            + json.dumps(run_errors)
        )

    if focus_mae_tuning:
        winner = min(
            results,
            key=lambda k: (results[k]["test_metrics"]["MAE"], -results[k]["test_metrics"]["R2"]),
        )
        log.info("  Winner by MAE: %s", winner)
    else:
        winner = max(results, key=lambda k: results[k]["test_metrics"]["R2"])
        log.info("  Winner by R²: %s", winner)

    return results, winner


def run_retrain_from_policy(
    region: str = "Tokyo",
    real_data_path: Optional[str] = None,
    csv_path: str = DEFAULT_CSV,
    out_path: Optional[str] = None,
    model_type: str = "GradientBoosting",
    forward_features_only: bool = True,
) -> dict:
    """Programmatic retraining entrypoint used by observability policy jobs."""

    region_slug = normalize_region_slug(region)
    target_out = out_path
    if not target_out:
        if region_slug == "tokyo":
            target_out = DEFAULT_PKL
        else:
            target_out = str(Path(DEFAULT_PKL).with_name(f"electricity_load_model_{region_slug}.pkl"))

    log.info(
        "── Policy-triggered retrain start region=%s out=%s real_data=%s forward_features=%s",
        region,
        target_out,
        bool(real_data_path),
        forward_features_only,
    )

    return train(
        csv_path=csv_path,
        out_path=target_out,
        model_type=model_type,
        real_data_path=real_data_path,
        allow_synthetic_fallback=True,
        enable_quality_gates=True,
        enable_backtesting=True,
        enforce_promotion_gate=True,
        min_train_months=3,
        min_train_seasons=2,
        promotion_metric="MAE",
        region=region,
        train_quantiles=True,
        forward_features_only=forward_features_only,
    )


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Train electricity load forecasting model")
    p.add_argument("--csv",     default=DEFAULT_CSV, help="Path to source CSV")
    p.add_argument("--out",     default=DEFAULT_PKL, help="Where to save .pkl")
    p.add_argument("--model",   default="GradientBoosting",
                   choices=["GradientBoosting", "RandomForest"],
                   help="Model type to train")
    p.add_argument("--compare", action="store_true",
                   help="Train both models and save the winner")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--real-data-path", default=None,
                   help="Optional path to real load labels CSV (preferred over fallback CSV)")
    p.add_argument("--no-synthetic-fallback", action="store_true",
                   help="Disable synthetic fallback if real data is unavailable")
    p.add_argument("--skip-quality-gates", action="store_true",
                   help="Skip pre-training data quality checks")
    p.add_argument("--skip-backtesting", action="store_true",
                   help="Skip walk-forward monthly/seasonal backtesting")
    p.add_argument("--disable-promotion-gate", action="store_true",
                   help="Do not fail training when candidate does not beat baselines")
    p.add_argument("--min-train-months", type=int, default=3,
                   help="Minimum number of months required before starting monthly backtests")
    p.add_argument("--min-train-seasons", type=int, default=2,
                   help="Minimum number of seasons required before starting seasonal backtests")
    p.add_argument("--promotion-metric", default="MAE",
                   choices=["MAPE_%", "MAE", "RMSE"],
                   help="Metric used for baseline promotion gate (lower is better)")
    p.add_argument("--region", default="Tokyo",
                   help="Region/location label used for artifact metadata and routing")
    p.add_argument("--skip-quantiles", action="store_true",
                   help="Skip quantile model pack (P10/P50/P90) training")
    p.add_argument("--focus-mae", action="store_true",
                   help="Evaluate an expanded hyperparameter set and pick winner by MAE")
    p.add_argument("--forward-features", action="store_true",
                   help="Train with forward-forecast-aware features only (Tier A + B)")
    p.add_argument("--diurnal-profile", action="store_true",
                   help="Generate diurnal correction profile JSON from the training data")
    p.add_argument("--horizon", default=None, choices=["short", "medium", "long"],
                   help="Train a horizon-specific model (short=1-12h, medium=12-48h, long=48h+)")
    p.add_argument("--force-overwrite", action="store_true",
                   help="Overwrite existing promoted artifact even if new model is worse")
    args = p.parse_args()

    allow_synthetic_fallback = not args.no_synthetic_fallback
    enable_quality_gates = not args.skip_quality_gates
    enable_backtesting = not args.skip_backtesting
    enforce_promotion_gate = not args.disable_promotion_gate
    train_quantiles = not args.skip_quantiles

    out_path = args.out
    if out_path == DEFAULT_PKL and args.region and args.region.lower() != "tokyo":
        slug = normalize_region_slug(args.region)
        out_path = str(Path(DEFAULT_PKL).with_name(f"electricity_load_model_{slug}.pkl"))

    # Horizon-specific output path: append _short/_medium/_long suffix
    if args.horizon:
        p_out = Path(out_path)
        out_path = str(p_out.with_name(f"{p_out.stem}_{args.horizon}{p_out.suffix}"))
        log.info("── Horizon-specific output: %s", out_path)

    if args.compare:
        results, winner = compare_models(
            args.csv,
            real_data_path=args.real_data_path,
            allow_synthetic_fallback=allow_synthetic_fallback,
            enable_quality_gates=enable_quality_gates,
            enable_backtesting=enable_backtesting,
            enforce_promotion_gate=enforce_promotion_gate,
            min_train_months=args.min_train_months,
            min_train_seasons=args.min_train_seasons,
            promotion_metric=args.promotion_metric,
            region=args.region,
            train_quantiles=train_quantiles,
            focus_mae_tuning=args.focus_mae,
        )
        winner_spec = results[winner]
        log.info("")
        log.info("Training winner (%s) and saving to %s …", winner, out_path)
        train(
            args.csv,
            out_path,
            model_type=winner_spec["model_type"],
            test_ratio=args.test_ratio,
            real_data_path=args.real_data_path,
            allow_synthetic_fallback=allow_synthetic_fallback,
            enable_quality_gates=enable_quality_gates,
            enable_backtesting=enable_backtesting,
            enforce_promotion_gate=enforce_promotion_gate,
            min_train_months=args.min_train_months,
            min_train_seasons=args.min_train_seasons,
            promotion_metric=args.promotion_metric,
            region=args.region,
            train_quantiles=train_quantiles,
            model_params=winner_spec["model_params"],
            force_overwrite=args.force_overwrite,
        )
    else:
        train(
            args.csv,
            out_path,
            model_type=args.model,
            test_ratio=args.test_ratio,
            real_data_path=args.real_data_path,
            allow_synthetic_fallback=allow_synthetic_fallback,
            enable_quality_gates=enable_quality_gates,
            enable_backtesting=enable_backtesting,
            enforce_promotion_gate=enforce_promotion_gate,
            min_train_months=args.min_train_months,
            min_train_seasons=args.min_train_seasons,
            promotion_metric=args.promotion_metric,
            region=args.region,
            train_quantiles=train_quantiles,
            forward_features_only=args.forward_features,
            generate_diurnal_profile=args.diurnal_profile,
            force_overwrite=args.force_overwrite,
        )

    log.info("")
    log.info("✅  Model ready at: %s", out_path)
    log.info("    Run:  python test_electricity_model.py  to verify predictions")


if __name__ == "__main__":
    main()
