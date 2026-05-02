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
import logging
from pathlib import Path
import warnings

from backend.ml.model_training import train, run_retrain_from_policy, DEFAULT_CSV, DEFAULT_PKL
from backend.ml.model_comparison import compare_models
from backend.ml.model_registry import normalize_region_slug

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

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
