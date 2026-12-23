# This script trains the production Gradient Boosting model on our electricity demand data,
# then saves a single artifact that the FastAPI backend can load directly.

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
from sklearn.preprocessing import StandardScaler

# Add the project root to sys.path so we can import backend modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from ml.data.data_loader import load_training_dataframe
from ml.feature_engineering.feature_engineering import FORWARD_FORECAST_FEATURES, build_features
from ml.utils.training_utils import (
    get_feature_columns,
    build_pipeline,
    train_quantile_pack as _train_quantile_pack,
    compute_metrics,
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

# Default dataset configuration
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = _REPO_ROOT / "shared" / "data" / "tepco_real_multiyear.csv"
DEFAULT_PKL = "shared/data/electricity_model_gb.pkl"


def _check_artifact_pin(
    out_path: str,
    new_metrics: dict,
    promotion_metric: str = "MAE",
) -> None:
    # Protects our active production models by refusing to overwrite a promoted artifact if a newly trained candidate performs worse on key test metrics.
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
    promotion_metric: str = "MAE",
    train_quantiles: bool = True,
    model_params: Optional[dict] = None,
    forward_features_only: bool = True,
    force_overwrite: bool = False,
) -> dict:
    # Runs the complete end-to-end training pipeline—from data loading and feature engineering to model fitting, evaluation, and saving.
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
        "region":               "Tokyo",
        "csv_source":           str(csv_path),
        "data_source":          data_source,
        "quality_gates":        None,
        "backtest_report":      None,
        "promotion_gate":       None,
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


# Parses command-line arguments and runs one supported training path.
def run_retrain_from_policy(
    region: str,
    csv_path: Optional[str] = None,
    out_path: Optional[str] = None,
    real_data_path: Optional[str] = None,
    model_type: str = "LightGBM",
    forward_features_only: bool = True,
    train_quantiles: bool = True,
) -> dict:
    """Retrain one region's model in response to a drift-policy trigger.

    Produces a *candidate* artifact alongside the artifact serving reads; it is
    not promoted here. Defaults to LightGBM because that is what serving loads
    (GradientBoosting was superseded), so a retrain no longer trains a
    superseded algorithm into a filename no request reads.
    """
    from ml.models.model_registry import SERVING_MODEL_PATH, candidate_artifact_path

    source_csv = str(csv_path or DEFAULT_CSV)
    target_out = out_path or os.getenv("RETRAIN_OUT_PATH") or candidate_artifact_path(
        SERVING_MODEL_PATH, region
    )
    requested = (model_type or "LightGBM").strip().lower()

    log.info(
        "Drift-triggered retrain: region=%s model=%s source=%s out=%s",
        region, model_type, source_csv, target_out,
    )

    if requested in ("lightgbm", "lgbm"):
        from ml.training.train_electricity_model_lgbm import train as train_lgbm

        artifact = train_lgbm(
            csv_path=source_csv,
            out_path=target_out,
            real_data_path=real_data_path,
            train_quantiles=train_quantiles,
            forward_features_only=forward_features_only,
        )
    elif requested in ("gradientboosting", "gb"):
        artifact = train(
            csv_path=source_csv,
            out_path=target_out,
            model_type="GradientBoosting",
            real_data_path=real_data_path,
            train_quantiles=train_quantiles,
            forward_features_only=forward_features_only,
        )
    else:
        raise ValueError(
            f"Unsupported RETRAIN_MODEL_TYPE={model_type!r}; expected LightGBM or GradientBoosting"
        )

    artifact = dict(artifact)
    artifact["candidate_path"] = target_out
    artifact["promoted"] = False

    gate = artifact.get("promotion_gate") or {}
    log.info(
        "Retrain candidate written to %s (promotion_gate passed=%s). "
        "Serving reads %s and is unchanged until the candidate is promoted.",
        target_out, gate.get("passed"), SERVING_MODEL_PATH,
    )

    return artifact


def main():
    p = argparse.ArgumentParser(description="Train electricity load forecasting model")
    p.add_argument("--csv",     default=DEFAULT_CSV, help="Path to source CSV")
    p.add_argument("--out",     default=DEFAULT_PKL, help="Where to save .pkl")
    p.add_argument("--model",   default="GradientBoosting",
                   choices=["GradientBoosting"],
                   help="Model type to train")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--real-data-path", default=None,
                   help="Optional path to real load labels CSV")
    p.add_argument("--skip-quantiles", action="store_true",
                   help="Skip quantile model pack (P10/P50/P90) training")
    p.add_argument("--force-overwrite", action="store_true",
                   help="Overwrite existing promoted artifact even if new model is worse")
    args = p.parse_args()

    train_quantiles = not args.skip_quantiles

    out_path = args.out

    train(
        args.csv,
        out_path,
        model_type=args.model,
        test_ratio=args.test_ratio,
        real_data_path=args.real_data_path,
        train_quantiles=train_quantiles,
        forward_features_only=True,
        force_overwrite=args.force_overwrite,
    )

    log.info("")
    log.info("✅  Model ready at: %s", out_path)
    log.info("    Run:  python run_poc_tests.py  to verify predictions")


if __name__ == "__main__":
    main()
