"""Ex-ante XAUUSD break guard. Never infer an upcoming close from the next quote."""

import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path


LIMIT = timedelta(hours=2)
MINUTE = timedelta(minutes=1)
BUFFER = 15 * MINUTE
SCHEDULE = Path(__file__).resolve().parent.parent / "data" / "ftmo_xauusd_breaks.csv"


def load_schedule(path=SCHEDULE):
    with path.open(encoding="utf-8") as file:
        return tuple(tuple(datetime.fromisoformat(row[k]) for k in
                           ("known_utc", "close_utc", "blocked_until_utc"))
                     for row in csv.DictReader(file))


def holiday_risk(day):
    """Conservative fallback for potential early closes, not an exchange calendar."""
    m, d, w = day.month, day.day, day.weekday()
    if w == 0 and ((m in (1, 2) and 15 <= d <= 21) or (m == 5 and d >= 25) or (m == 9 and d <= 7)):
        return True
    if m == 11 and ((w == 3 and 22 <= d <= 28) or (w == 4 and 23 <= d <= 29)):
        return True
    if (m, d) in ((12, 24), (12, 31)):
        return True
    return any(m == month and (d == k or (w == 4 and d == k - 1) or (w == 0 and d == k + 1))
               for month, k in ((6, 19), (7, 4)))


class BreakCalendar:
    def __init__(self, periods):
        self.periods = tuple((known, start, end) for known, start, end in periods if end - start > LIMIT)

    @lru_cache(maxsize=4096)
    def phase(self, stamp):
        now = datetime.fromisoformat(stamp).astimezone(timezone.utc)
        # The weekly research cutoff is earlier than the normal Friday rollover.
        if now.weekday() >= 5:
            return "closed"
        weekend = now.weekday() == 4 and (now.hour, now.minute) >= (19, 45)
        action = "flatten" if weekend else "open"
        covered = False
        for known, start, end in self.periods:
            if known <= now < end:
                covered |= start.date() == now.date()
                if start <= now:
                    return "closed"
                if now >= start - BUFFER:
                    action = "flatten"
        if not covered and (now.hour, now.minute) >= (15, 45) and holiday_risk(now):
            return "flatten"
        return action

    def crossed(self, previous, now):
        return any(known <= now and previous < start <= now for known, start, _ in self.periods)


CALENDAR = BreakCalendar(load_schedule())
