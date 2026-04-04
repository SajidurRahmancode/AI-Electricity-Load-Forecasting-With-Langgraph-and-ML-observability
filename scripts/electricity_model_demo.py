"""Quick demo runner for active electricity model artifact predictions."""

from pathlib import Path

import pandas as pd

from test_electricity_model import PKL_PATH, build_single_row, load_artifact


def main() -> int:
    print("\n" + "=" * 60)
    print("  Electricity Load Model - Quick Demo")
    print("=" * 60)

    if not Path(PKL_PATH).exists():
        print(f"PKL not found: {PKL_PATH}")
        print("Run: python train_electricity_model.py")
        return 1

    art = load_artifact()
    pipe = art["pipeline"]
    feat = art["feature_names"]
    metrics = art["test_metrics"]

    print(f"\n  Model type  : {art['model_type']}")
    print(f"  Trained at  : {art['trained_at']}")
    print(f"  Test R2     : {metrics['R2']:.4f}")
    print(f"  Test MAE    : {metrics['MAE']:.2f} MW")
    print(f"  Test MAPE   : {metrics['MAPE_%']:.2f}%")
    print(f"  Test RMSE   : {metrics['RMSE']:.2f} MW\n")

    scenarios = [
        (
            "Winter midnight (low demand)",
            "2025-01-10 01:00:00",
            "Winter",
            "Friday",
            5.0,
            50,
            20000,
            900,
        ),
        (
            "Summer afternoon (peak)",
            "2025-07-20 15:00:00",
            "Summer",
            "Monday",
            35.0,
            75,
            23000,
            1400,
        ),
        (
            "Spring morning (moderate)",
            "2025-04-05 09:00:00",
            "Spring",
            "Saturday",
            18.0,
            65,
            17000,
            1100,
        ),
    ]

    for label, dt_str, season, dow, temp, humidity, users, belnder_v in scenarios:
        row = build_single_row(
            dt_str,
            season=season,
            day_of_week=dow,
            forecast_temp=temp,
            forecast_humidity=float(humidity),
            user_amount=users,
            belnder_forecast=float(belnder_v),
        )
        df = pd.DataFrame([row])
        pred = float(pipe.predict(df[feat])[0])
        print(f"  {label}")
        print(f"      -> Predicted load: {pred:.1f} MW\n")

    print("=" * 60)
    print("  Run pytest test_electricity_model.py -v for full tests")
    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
