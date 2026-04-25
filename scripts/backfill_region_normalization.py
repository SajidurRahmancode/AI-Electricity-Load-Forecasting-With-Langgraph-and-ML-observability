"""One-off backfill utility to canonicalize persisted region/location keys.

Usage:
  python scripts/backfill_region_normalization.py --dry-run
  python scripts/backfill_region_normalization.py --apply --batch-size 500
  python scripts/backfill_region_normalization.py --apply --include-load-forecast
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app
from backend.ml.model_registry import normalize_region_slug
from backend.models import ForecastActualLoadLink, LoadForecast, db


@dataclass
class BackfillStats:
    scanned: int = 0
    changed: int = 0


def _normalize_or_default(value: object) -> str:
    return normalize_region_slug(str(value or "default"))


def _backfill_field(model, field_name: str, apply: bool, batch_size: int) -> tuple[BackfillStats, Counter]:
    stats = BackfillStats()
    mappings = Counter()
    pending = 0

    rows = model.query.order_by(model.id.asc()).all()
    for row in rows:
        stats.scanned += 1
        old_value = str(getattr(row, field_name) or "default")
        new_value = _normalize_or_default(old_value)
        if old_value == new_value:
            continue

        stats.changed += 1
        mappings[f"{old_value} -> {new_value}"] += 1
        if apply:
            setattr(row, field_name, new_value)
            pending += 1
            if pending >= batch_size:
                db.session.commit()
                pending = 0

    if apply and pending:
        db.session.commit()

    return stats, mappings


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonicalize region/location values using normalize_region_slug")
    parser.add_argument("--apply", action="store_true", help="Persist changes to the database")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing (default mode)")
    parser.add_argument("--include-load-forecast", action="store_true", help="Also normalize LoadForecast.location")
    parser.add_argument("--batch-size", type=int, default=500, help="Commit batch size when --apply is set")
    args = parser.parse_args()

    dry_run = args.dry_run or not args.apply
    apply = not dry_run
    batch_size = max(1, int(args.batch_size or 500))

    with app.app_context():
        print("\n=== Region Normalization Backfill ===")
        print(f"Mode: {'APPLY' if apply else 'DRY-RUN'}")
        print(f"Batch size: {batch_size}")

        link_stats, link_mappings = _backfill_field(
            ForecastActualLoadLink,
            "region",
            apply=apply,
            batch_size=batch_size,
        )

        print("\nTable: forecast_actual_load_link.region")
        print(f"Scanned: {link_stats.scanned}")
        print(f"Would change: {link_stats.changed}")
        for mapping, count in link_mappings.most_common(20):
            print(f"  {mapping} ({count})")

        if args.include_load_forecast:
            load_stats, load_mappings = _backfill_field(
                LoadForecast,
                "location",
                apply=apply,
                batch_size=batch_size,
            )
            print("\nTable: load_forecast.location")
            print(f"Scanned: {load_stats.scanned}")
            print(f"Would change: {load_stats.changed}")
            for mapping, count in load_mappings.most_common(20):
                print(f"  {mapping} ({count})")

        if not apply:
            print("\nDry-run complete. Re-run with --apply to persist changes.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
