"""Simple event flags used as exogenous load drivers."""

from __future__ import annotations

from datetime import date

from backend.infrastructure.holiday_calendar import is_major_public_holiday_window


# City-specific notable dates as (month, day) tuples that drive load spikes
_LOCATION_EVENT_DATES = {
    "tokyo": {
        (1, 1),   # New Year
        (3, 31),  # Fiscal year-end surge window
        (12, 31),
    },
    "osaka": {
        (1, 1),
        (3, 31),
        (12, 31),
    },
}


def is_major_event(day: date, location: str | None = None) -> bool:
    """Return True for coarse major-event dates and national holiday windows.

    Combines national public-holiday windows (from ``holiday_calendar``) with
    city-specific event dates defined in ``_LOCATION_EVENT_DATES``.

    Args:
        day: Date to check.
        location: Optional city name (e.g. ``"Tokyo"``). Case-insensitive.

    Returns:
        ``True`` if *day* falls in a holiday window or city event date.
    """

    if is_major_public_holiday_window(day):
        return True

    loc = (location or "").strip().lower()
    event_dates = _LOCATION_EVENT_DATES.get(loc, set())
    return (day.month, day.day) in event_dates
