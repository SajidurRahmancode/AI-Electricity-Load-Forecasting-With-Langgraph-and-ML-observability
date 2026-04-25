"""Lightweight Japan calendar helpers for exogenous load features."""

from __future__ import annotations

from datetime import date


def _is_date_in_ranges(day: date, ranges: list[tuple[date, date]]) -> bool:
    return any(start <= day <= end for start, end in ranges)


def is_school_break(day: date) -> bool:
    """Return True when date is likely within major Japanese school breaks."""

    year = day.year
    ranges = [
        (date(year, 7, 20), date(year, 8, 31)),
        (date(year, 12, 24), date(year + 1, 1, 7)),
        (date(year, 3, 20), date(year, 4, 7)),
    ]
    return _is_date_in_ranges(day, ranges)


def is_major_public_holiday_window(day: date) -> bool:
    """Approximate high-impact public holiday windows without external deps."""

    year = day.year
    ranges = [
        (date(year, 1, 1), date(year, 1, 3)),
        (date(year, 4, 29), date(year, 5, 5)),
        (date(year, 8, 13), date(year, 8, 16)),
        (date(year, 12, 29), date(year, 12, 31)),
    ]
    return _is_date_in_ranges(day, ranges)
