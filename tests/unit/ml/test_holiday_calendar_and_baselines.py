from datetime import date

import inspect

from app.backend.infrastructure.holiday_calendar import is_school_break
from ml.models.baseline_models import (
    evaluate_baselines,
    last_day_baseline,
    last_week_same_hour_baseline,
)


def test_school_break_covers_january_tail_across_year_boundary():
    # Regression test for the off-by-one: Jan 1-7 is the tail of the
    # previous winter break and must be flagged regardless of year.
    assert is_school_break(date(2026, 1, 1)) is True
    assert is_school_break(date(2026, 1, 7)) is True
    assert is_school_break(date(2025, 12, 24)) is True
    assert is_school_break(date(2025, 12, 31)) is True
    # A day clearly outside any break window
    assert is_school_break(date(2026, 2, 15)) is False


def test_baseline_default_cadence_is_hourly():
    assert inspect.signature(last_day_baseline).parameters["step_per_day"].default == 24
    assert inspect.signature(last_week_same_hour_baseline).parameters["step_per_day"].default == 24
    assert inspect.signature(evaluate_baselines).parameters["step_per_day"].default == 24
