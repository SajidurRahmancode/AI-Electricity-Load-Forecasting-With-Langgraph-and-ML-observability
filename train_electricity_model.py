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
    .\\.venv\\Scripts\\python.exe train_electricity_model.py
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
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.core.config import MLFLOW_TRACKING_URI

from backtest_walkforward import evaluate_promotion_gate, run_walkforward_backtests
from backend.ml.data_loader import load_training_dataframe
from backend.ml.data_quality_gates import assert_training_quality
from backend.ml.feature_engineering import FORWARD_FORECAST_FEATURES, build_features
from backend.ml.model_registry import normalize_region_slug
from backend.ml.training_utils import (
    get_feature_columns,
    build_pipeline,
    train_quantile_pack as _train_quantile_pack,
    compute_metrics,
    generate_diurnal_profile as _generate_diurnal_profile,
    TARGET,
    SEASON_ORDER,
)

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

DEFAULT_CSV = "data/Generated_electricity_load_japan_past365days.csv"
DEFAULT_PKL = "data/electricity_model_gb.pkl"
DEFAULT_Q_PKL = "data/electricity_model_gb_quantiles.pkl"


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
    generate_diurnal_profile: bool = True,
    force_overwrite: bool = False,
    save_to_disk: bool = True,
) -> dict:
    """
    Full pipeline: load → engineer → split → train → evaluate → save.
    Returns the metrics dict.
    """
    log.info("── Loading training data (real-first policy)")
    raw, data_source = load_training_dataframe(
        csv_path=csv_path,
        real_data_path=real_data_path,
    )
    log.info("   Loaded %d rows × %d cols", *raw.shape)
    log.info(
        "   Source=%s path=%s",
        data_source["source_type"],
        data_source["source_path"],
    )

    quality_report = None
    if enable_quality_gates:
        quality_result = assert_training_quality(raw)
        quality_report = quality_result
        if quality_result["warnings"]:
            log.warning("── Data quality warnings: %s", quality_result["warnings"])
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
        "data_source":          data_source,
        "quality_gates":        quality_report,
        "backtest_report":      backtest_report,
        "promotion_gate":       promotion_gate,
        "quantile_pack_path":   quantile_pack_path,
        "season_order":         SEASON_ORDER,
    }

    if save_to_disk:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not force_overwrite:
            _check_artifact_pin(out_path, test_metrics, promotion_metric)

        # MLflow tracking
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(f"Electricity_Forecasting_{region}")

    with mlflow.start_run() as run:
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("region", region)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        if model_params:
            mlflow.log_params(model_params)

        mlflow.log_metrics({
            "train_mae": train_metrics["MAE"],
            "train_rmse": train_metrics["RMSE"],
            "train_r2": train_metrics["R2"],
            "test_mae": test_metrics["MAE"],
            "test_rmse": test_metrics["RMSE"],
            "test_r2": test_metrics["R2"],
        })

        model_name = f"ElectricityModel_{region}"
        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            artifact_path="model",
            registered_model_name=model_name
        )

        client = MlflowClient()
        try:
            prod_model = client.get_model_version_by_alias(model_name, "Production")
            prod_run = client.get_run(prod_model.run_id)
            prod_mae = prod_run.data.metrics.get("test_mae", float('inf'))
        except Exception:
            prod_mae = None

        if prod_mae is not None:
            if test_metrics["MAE"] < prod_mae or force_overwrite:
                log.info(f"── MLflow: New model MAE {test_metrics['MAE']:.3f} beats Production {prod_mae:.3f} (or force-overwrite). Promoting.")
                client.set_registered_model_alias(model_name, "Production", model_info.registered_model_version)
            else:
                log.info(f"── MLflow: New model MAE {test_metrics['MAE']:.3f} is worse than Production {prod_mae:.3f}. Not promoting.")
        else:
            log.info("── MLflow: No existing Production model found. Promoting this run to Production.")
            client.set_registered_model_alias(model_name, "Production", model_info.registered_model_version)

        # Maintain local pkl dump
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
        try:
            artifact = train(
                csv_path,
                out_path="dummy",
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
                save_to_disk=False,
            )
            results[candidate_id] = {
                "test_metrics": artifact["test_metrics"],
                "model_type": mtype,
                "model_params": model_params,
                "artifact": artifact,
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
        log.info("")
        log.info("Saving winner (%s) to %s …", winner, out_path)
        winner_artifact = results[winner]["artifact"]
        
        # Save logic extracted for winner
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not args.force_overwrite:
            _check_artifact_pin(out_path, winner_artifact["test_metrics"], args.promotion_metric)
            
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(f"Electricity_Forecasting_{args.region}")
        with mlflow.start_run() as run:
            mlflow.log_param("model_type", winner_artifact["model_type"])
            mlflow.log_param("region", args.region)
            if winner_artifact.get("model_params"):
                mlflow.log_params(winner_artifact["model_params"])
            mlflow.log_metrics({
                "test_mae": winner_artifact["test_metrics"]["MAE"],
                "test_r2": winner_artifact["test_metrics"]["R2"],
            })
            model_name = f"ElectricityModel_{args.region}"
            model_info = mlflow.sklearn.log_model(
                sk_model=winner_artifact["pipeline"],
                artifact_path="model",
                registered_model_name=model_name
            )
            client = MlflowClient()
            try:
                prod_model = client.get_model_version_by_alias(model_name, "Production")
                prod_run = client.get_run(prod_model.run_id)
                prod_mae = prod_run.data.metrics.get("test_mae", float('inf'))
            except Exception:
                prod_mae = None
            if prod_mae is not None and (winner_artifact["test_metrics"]["MAE"] < prod_mae or args.force_overwrite):
                client.set_registered_model_alias(model_name, "Production", model_info.registered_model_version)
            elif prod_mae is None:
                client.set_registered_model_alias(model_name, "Production", model_info.registered_model_version)

        joblib.dump(winner_artifact, out, compress=3)
        log.info("── Saved → %s", out)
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
    log.info("    Run:  python test_predict.py  to verify predictions")


if __name__ == "__main__":
    main()
