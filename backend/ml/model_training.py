import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

log = logging.getLogger(__name__)

DEFAULT_CSV = "data/Generated_electricity_load_japan_past365days.csv"
DEFAULT_PKL = "data/electricity_model_rf.pkl"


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
