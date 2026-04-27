"""Lightweight Japan calendar helpers for exogenous load features."""

from __future__ import annotations

from datetime import date


def _is_date_in_ranges(day: date, ranges: list[tuple[date, date]]) -> bool:
    """Check whether *day* falls within any (start, end) date range."""
    return any(start <= day <= end for start, end in ranges)


def is_school_break(day: date) -> bool:
    """Return True when *day* falls in a major Japanese school break.

    Windows: Summer (Jul 20 – Aug 31), Winter (Dec 24 – Jan 7),
    Spring (Mar 20 – Apr 7).
    """

    year = day.year
    ranges = [
        (date(year, 7, 20), date(year, 8, 31)),
        (date(year, 12, 24), date(year + 1, 1, 7)),
        (date(year, 3, 20), date(year, 4, 7)),
    ]
    return _is_date_in_ranges(day, ranges)


def is_major_public_holiday_window(day: date) -> bool:
    """Return True when *day* is inside a high-impact public holiday window.

    Windows: New Year (Jan 1–3), Golden Week (Apr 29 – May 5),
    Obon (Aug 13–16), Year-end (Dec 29–31).
    """

    year = day.year
    ranges = [
        (date(year, 1, 1), date(year, 1, 3)),
        (date(year, 4, 29), date(year, 5, 5)),
        (date(year, 8, 13), date(year, 8, 16)),
        (date(year, 12, 29), date(year, 12, 31)),
    ]
    return _is_date_in_ranges(day, ranges)
