import json
import logging
from pathlib import Path
from typing import Optional

from backend.ml.model_training import train

log = logging.getLogger(__name__)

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
