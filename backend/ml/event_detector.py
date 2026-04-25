"""Simple event flags used as exogenous load drivers."""

from __future__ import annotations

from datetime import date

from backend.infrastructure.holiday_calendar import is_major_public_holiday_window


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
    """Return True for coarse major-event dates and national holiday windows."""

    if is_major_public_holiday_window(day):
        return True

    loc = (location or "").strip().lower()
    event_dates = _LOCATION_EVENT_DATES.get(loc, set())
    return (day.month, day.day) in event_dates
