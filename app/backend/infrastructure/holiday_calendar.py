# This module provides utility functions to determine if a given date falls within major Japanese school breaks 
# or public holiday windows, which are critical for accurately modeling electricity demand patterns.

from __future__ import annotations

from datetime import date


def _is_date_in_ranges(day: date, ranges: list[tuple[date, date]]) -> bool:
    # Checks if a specific date falls within any of our defined start and end ranges.
    return any(start <= day <= end for start, end in ranges)


def is_school_break(day: date) -> bool:
    # Determines whether a date falls during major Japanese school vacations (Summer, Winter, or Spring break).

    year = day.year
    ranges = [
        (date(year, 1, 1), date(year, 1, 7)), # Tail of previous winter break
        (date(year, 7, 20), date(year, 8, 31)), # Summer break
        (date(year, 12, 24), date(year, 12, 31)), # Start of winter break
        (date(year, 3, 20), date(year, 4, 7)),# Spring break
    ]
    return _is_date_in_ranges(day, ranges)


def is_major_public_holiday_window(day: date) -> bool:
    # Identifies high-impact national holiday periods—like Golden Week and Obon—where power demand drops significantly.

    year = day.year
    ranges = [
        (date(year, 1, 1), date(year, 1, 3)), # New Year's holidays
        (date(year, 4, 29), date(year, 5, 5)), # Golden Week
        (date(year, 8, 13), date(year, 8, 16)), # Obon
        (date(year, 12, 29), date(year, 12, 31)), # Year-end holidays
    ]
    return _is_date_in_ranges(day, ranges)
