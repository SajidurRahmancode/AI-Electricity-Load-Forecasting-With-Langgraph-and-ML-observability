from typing import Dict

# Tokyo monthly climatological averages (JMA 1991-2020 normals).
# Used as fallback weather values when Open-Meteo data is unavailable.
TOKYO_MONTHLY_WEATHER: Dict[int, Dict[str, float]] = {
    1:  {"temp": 5.2,  "humidity": 52, "solar": 3.2, "wind": 3.4, "rain": 1.7, "cloud": 3.8},
    2:  {"temp": 5.7,  "humidity": 53, "solar": 3.5, "wind": 3.5, "rain": 1.8, "cloud": 4.2},
    3:  {"temp": 8.7,  "humidity": 56, "solar": 4.0, "wind": 3.8, "rain": 3.5, "cloud": 5.0},
    4:  {"temp": 13.9, "humidity": 62, "solar": 4.5, "wind": 3.5, "rain": 4.2, "cloud": 5.5},
    5:  {"temp": 18.2, "humidity": 68, "solar": 5.0, "wind": 3.2, "rain": 4.5, "cloud": 5.8},
    6:  {"temp": 21.4, "humidity": 75, "solar": 4.0, "wind": 2.8, "rain": 6.5, "cloud": 7.0},
    7:  {"temp": 25.0, "humidity": 77, "solar": 4.5, "wind": 2.9, "rain": 5.2, "cloud": 6.5},
    8:  {"temp": 26.4, "humidity": 73, "solar": 5.0, "wind": 2.8, "rain": 4.0, "cloud": 5.5},
    9:  {"temp": 22.8, "humidity": 69, "solar": 3.8, "wind": 2.7, "rain": 6.2, "cloud": 6.2},
    10: {"temp": 17.5, "humidity": 65, "solar": 3.5, "wind": 2.8, "rain": 5.5, "cloud": 5.5},
    11: {"temp": 12.1, "humidity": 60, "solar": 3.2, "wind": 2.9, "rain": 2.8, "cloud": 4.5},
    12: {"temp": 7.6,  "humidity": 56, "solar": 3.0, "wind": 3.2, "rain": 1.8, "cloud": 3.8},
}

# Approximate Japanese public holiday (month, day) ranges — no external deps.
# Each entry is ((start_month, start_day), (end_month, end_day)).
HOLIDAY_WINDOWS = [
    ((1, 1), (1, 3)),     # New Year
    ((2, 11), (2, 11)),   # National Foundation Day
    ((2, 23), (2, 23)),   # Emperor's Birthday
    ((3, 21), (3, 21)),   # Vernal Equinox
    ((4, 29), (4, 29)),   # Showa Day
    ((5, 3), (5, 5)),     # Golden Week
    ((7, 19), (7, 19)),   # Marine Day (approx 3rd Monday)
    ((8, 11), (8, 11)),   # Mountain Day
    ((9, 19), (9, 19)),   # Respect for Aged (approx 3rd Monday)
    ((9, 23), (9, 23)),   # Autumnal Equinox
    ((10, 10), (10, 10)), # Sports Day (approx 2nd Monday)
    ((11, 3), (11, 3)),   # Culture Day
    ((11, 23), (11, 23)), # Labor Thanksgiving
    ((12, 29), (12, 31)), # Year-end
    ((8, 13), (8, 16)),   # Obon
]
