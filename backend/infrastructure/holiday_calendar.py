# We define our Japanese calendar rules here, tracking major school breaks and national holidays
# that act as exogenous factors in our electricity load forecasting models.

from __future__ import annotations

from datetime import date


def _is_date_in_ranges(day: date, ranges: list[tuple[date, date]]) -> bool:
    # Checks if a specific date falls within any of our defined start and end ranges.
    return any(start <= day <= end for start, end in ranges)


def is_school_break(day: date) -> bool:
    # Determines whether a date falls during major Japanese school vacations (Summer, Winter, or Spring break).

    year = day.year
    ranges = [
        (date(year, 7, 20), date(year, 8, 31)),
        (date(year, 12, 24), date(year + 1, 1, 7)),
        (date(year, 3, 20), date(year, 4, 7)),
    ]
    return _is_date_in_ranges(day, ranges)


def is_major_public_holiday_window(day: date) -> bool:
    # Identifies high-impact national holiday periods—like Golden Week and Obon—where power demand drops significantly.

    year = day.year
    ranges = [
        (date(year, 1, 1), date(year, 1, 3)),
        (date(year, 4, 29), date(year, 5, 5)),
        (date(year, 8, 13), date(year, 8, 16)),
        (date(year, 12, 29), date(year, 12, 31)),
    ]
    return _is_date_in_ranges(day, ranges)
