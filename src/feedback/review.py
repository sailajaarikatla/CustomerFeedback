"""Due dates for the human review queue: serious comments within three business days."""
from __future__ import annotations

from datetime import date, datetime, timedelta

# Add company holidays here (or load them from a file).
HOLIDAYS: set[date] = {date(2026, 12, 25), date(2027, 1, 1)}


def add_business_days(start: date | datetime, days: int, holidays: set[date] | None = None) -> date:
    holidays = HOLIDAYS if holidays is None else holidays
    current = start.date() if isinstance(start, datetime) else start
    added = 0
    while added < days:
        current += timedelta(days=1)
        if current.weekday() < 5 and current not in holidays:
            added += 1
    return current
