# This script trains a LightGBM model on electricity demand data for comparison with GradientBoosting.
# Mirrors the structure of train_electricity_model.py but uses LightGBM for better performance.

import argparse
import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import os
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from ml.data.data_loader import load_training_dataframe
from ml.data.data_quality_gates import assert_training_quality
from ml.feature_engineering.feature_engineering import FORWARD_FORECAST_FEATURES, build_features
from ml.training.backtest_walkforward import (
    evaluate_promotion_gate,
    run_walkforward_backtests,
)
from ml.utils.training_utils import (
    get_feature_columns,
    compute_metrics,
    TARGET,
    SEASON_ORDER,
)

# LightGBM import
try:
    from lightgbm import LGBMRegressor
except ImportError:
    raise ImportError("LightGBM not installed. Run: pip install lightgbm")

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Default dataset configuration
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = _REPO_ROOT / "shared" / "data" / "tepco_real_multiyear.csv"
DEFAULT_PKL = "shared/data/electricity_model_lgbm.pkl"


def _check_artifact_pin(
    out_path: str,
    new_metrics: dict,
    promotion_metric: str = "MAE",
) -> None:
    """Protects production models by refusing to overwrite if new model performs worse."""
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


def build_lgbm_pipeline(model_params: Optional[dict] = None, num_cols: list = None, cat_cols: list = None) -> Pipeline:
    """Build LightGBM pipeline with preprocessing."""
    
    # Default LightGBM parameters optimized for time series
    default_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'max_depth': 7,
        'learning_rate': 0.05,
        'n_estimators': 500,
        'min_child_samples': 20,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,       # L1 regularization
        'reg_lambda': 0.1,      # L2 regularization
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1,
        'importance_type': 'gain'
    }
    
    # Merge with user params
    params = {**default_params, **(model_params or {})}
    
    # Create preprocessor
    from sklearn.preprocessing import OrdinalEncoder
    numeric_transformer = StandardScaler()
    season_transformer = OrdinalEncoder(
        categories=[SEASON_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols or []),
            ("cat", season_transformer, ["Season"]),
        ],
        remainder="drop",
    )
    
    # Create LightGBM regressor
    regressor = LGBMRegressor(**params)
    
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def train_lgbm_quantile_pack(
    X_train,
    y_train: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    out_path: str,
) -> str:
    """Train LightGBM quantile models for uncertainty estimation."""
    
    quantiles = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
    models = {}
    
    for name, alpha in quantiles.items():
        log.info(f"   Training quantile {name} (α={alpha})...")
        
        quantile_params = {
            'objective': 'quantile',
            'alpha': alpha,
            'metric': 'quantile',
            'num_leaves': 63,
            'max_depth': 7,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'min_child_samples': 20,
            'subsample': 0.8,
            'subsample_freq': 1,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        pipe = build_lgbm_pipeline(quantile_params, num_cols, cat_cols)
        pipe.fit(X_train, y_train)
        models[name] = pipe
    
    # Save quantile pack
    quantile_path = str(Path(out_path).with_name(f"{Path(out_path).stem}_quantiles.pkl"))
    Path(quantile_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipelines": models,
            "quantiles": quantiles,
            "trained_at": datetime.now().isoformat(),
            "source_model_path": out_path,
            "model_type": "LightGBM"
        },
        quantile_path,
        compress=3,
    )
    return quantile_path


def train(
    csv_path: str,
    out_path: str,
    test_ratio: float = 0.2,
    real_data_path: Optional[str] = None,
    promotion_metric: str = "MAE",
    train_quantiles: bool = True,
    model_params: Optional[dict] = None,
    forward_features_only: bool = True,
    force_overwrite: bool = False,
    run_backtest: bool = True,
) -> dict:
    """Runs complete LightGBM training pipeline.

    ``run_backtest`` controls the rolling-origin walk-forward evaluation that
    produces the promotion gate. It refits the model per fold, so it is the
    slow part of training, but without it the artifact carries no gate and the
    artifact pin that protects a promoted model cannot engage.
    """
    
    log.info("=" * 70)
    log.info("🚀 LightGBM Training Pipeline")
    log.info("=" * 70)
    
    # Load data
    log.info("── Loading training data")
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

    # Data quality gates — raise before spending time training on bad data.
    log.info("── Running data quality gates …")
    quality_gates = assert_training_quality(raw)
    log.info("   Quality gates passed: rows=%s", quality_gates["stats"]["rows"])

    # Feature engineering
    log.info("── Engineering features …")
    df_with_time = build_features(raw, keep_datetime=True)
    df = df_with_time.drop(columns=["Datetime"], errors="ignore")
    log.info("   Feature matrix: %d rows × %d cols", *df.shape)

    num_cols, cat_cols, target = get_feature_columns(df)
    all_features = num_cols + cat_cols

    # Feature selection (forward features only)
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

    # Drop rows with NaN (cold-start)
    feature_frame = df[all_features + [target]].copy()
    complete_mask = feature_frame.notna().all(axis=1)
    dropped_rows = int((~complete_mask).sum())
    if dropped_rows:
        log.info("── Dropping %d cold-start rows with incomplete lag/rolling features", dropped_rows)
        df = df.loc[complete_mask].reset_index(drop=True)
        df_with_time = df_with_time.loc[complete_mask].reset_index(drop=True)

    X = df[all_features]
    y = df[target].values

    # Chronological split
    split_idx = int(len(df) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    log.info(
        "── Chronological split: train=%d  test=%d  (%.0f%% / %.0f%%)",
        len(X_train), len(X_test),
        (1 - test_ratio) * 100,
        test_ratio * 100,
    )

    # Build and train LightGBM pipeline
    log.info("── Building LightGBM pipeline …")
    pipe = build_lgbm_pipeline(model_params, num_cols, cat_cols)

    log.info("── Training LightGBM …")
    log.info("   Parameters:")
    lgbm_params = pipe.named_steps["regressor"].get_params()
    for k in ['n_estimators', 'learning_rate', 'max_depth', 'num_leaves', 'subsample']:
        log.info(f"     {k}: {lgbm_params.get(k)}")
    
    t0 = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0
    log.info("   ✅ Training done in %.1fs", elapsed)

    # Predictions
    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    # Train quantile pack
    quantile_pack_path = None
    if train_quantiles:
        log.info("── Training uncertainty quantile models (P10/P50/P90) …")
        quantile_pack_path = train_lgbm_quantile_pack(
            X_train=X_train,
            y_train=y_train,
            num_cols=num_cols,
            cat_cols=cat_cols,
            out_path=out_path,
        )
        log.info("   ✅ Saved quantile pack → %s", quantile_pack_path)

    # Compute metrics
    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics = compute_metrics(y_test, y_pred_test)
    
    # Add training time
    train_metrics["training_time_seconds"] = elapsed
    test_metrics["training_time_seconds"] = elapsed

    log.info("── Train metrics: %s", json.dumps(train_metrics, indent=2))
    log.info("── Test  metrics: %s", json.dumps(test_metrics, indent=2))

    # Rolling-origin backtest and promotion gate. The candidate must beat the
    # naive baselines in both the monthly and seasonal runs; the result is
    # stored on the artifact so _check_artifact_pin can enforce it later.
    backtest_report = None
    promotion_gate = None
    if run_backtest:
        log.info("── Running walk-forward backtests (refits per fold) …")
        try:
            backtest_report = run_walkforward_backtests(
                df_with_time=df_with_time,
                feature_names=all_features,
                target_col=target,
                make_pipeline=lambda: build_lgbm_pipeline(model_params, num_cols, cat_cols),
            )
            promotion_gate = evaluate_promotion_gate(backtest_report)
            log.info(
                "   Promotion gate: passed=%s failed_against=%s",
                promotion_gate.get("passed"),
                promotion_gate.get("failed_against"),
            )
        except Exception as exc:
            # A failed backtest must not silently look like a passed gate.
            log.error("   Backtest failed: %s", exc, exc_info=True)
            promotion_gate = {
                "passed": False,
                "metric": "MAPE_%",
                "failed_against": [f"backtest_error: {type(exc).__name__}"],
                "checks": [],
            }
    else:
        log.warning("── Backtest skipped; artifact will carry no promotion gate")

    # Feature importances
    regressor = pipe.named_steps["regressor"]
    transformed_names = num_cols + ["Season"]
    importances = {
        name: round(float(imp), 6)
        for name, imp in zip(
            transformed_names,
            regressor.feature_importances_,
        )
    }
    top10 = sorted(importances.items(), key=lambda x: -x[1])[:10]
    log.info("── Top-10 features:")
    for feat, imp in top10:
        log.info(f"     {feat}: {imp:.6f}")

    # Build artifact
    artifact = {
        "pipeline": pipe,
        "feature_names": all_features,
        "num_feature_names": num_cols,
        "cat_feature_names": cat_cols,
        "target": TARGET,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "feature_importances": importances,
        "trained_at": datetime.now().isoformat(),
        "model_type": "LightGBM",
        "model_params": model_params or lgbm_params,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "training_time_seconds": elapsed,
        "version": "2.0",
        "artifact_schema_version": "2.0",
        "feature_contract_version": "2.0",
        "region": "Tokyo",
        "csv_source": str(csv_path),
        "data_source": data_source,
        "quality_gates": quality_gates,
        "backtest_report": backtest_report,
        "promotion_gate": promotion_gate,
        "quantile_pack_path": quantile_pack_path,
        "season_order": SEASON_ORDER,
    }

    # Save artifact
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not force_overwrite:
        _check_artifact_pin(out_path, test_metrics, promotion_metric)

    joblib.dump(artifact, out, compress=3)
    size_kb = out.stat().st_size / 1024
    log.info("── Saved → %s  (%.1f KB)", out, size_kb)
    
    log.info("=" * 70)
    log.info("✅ LightGBM Training Complete!")
    log.info("=" * 70)

    return artifact


def main():
    p = argparse.ArgumentParser(description="Train LightGBM electricity load forecasting model")
    p.add_argument("--csv", default=DEFAULT_CSV, help="Path to source CSV")
    p.add_argument("--out", default=DEFAULT_PKL, help="Where to save .pkl")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--real-data-path", default=None,
                   help="Optional path to real load labels CSV")
    p.add_argument("--skip-quantiles", action="store_true",
                   help="Skip quantile model pack (P10/P50/P90) training")
    p.add_argument("--force-overwrite", action="store_true",
                   help="Overwrite existing promoted artifact even if new model is worse")
    p.add_argument("--skip-backtest", action="store_true",
                   help="Skip walk-forward backtests (faster, but no promotion gate)")
    args = p.parse_args()

    train_quantiles = not args.skip_quantiles

    train(
        args.csv,
        args.out,
        test_ratio=args.test_ratio,
        real_data_path=args.real_data_path,
        train_quantiles=train_quantiles,
        forward_features_only=True,
        force_overwrite=args.force_overwrite,
        run_backtest=not args.skip_backtest,
    )

    log.info("")
    log.info("✅  LightGBM Model ready at: %s", args.out)
    log.info("    Run comparison notebook to evaluate vs GradientBoosting")


if __name__ == "__main__":
    main()
