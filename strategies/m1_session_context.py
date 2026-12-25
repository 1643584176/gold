"""Describe each completed XAUUSD minute against the current and preceding sessions."""

import csv
from collections import defaultdict, deque
from datetime import datetime
from fractions import Fraction
from zoneinfo import ZoneInfo

from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_ftmo_sequence import midnight_utc
from .m1_reclaim import ROOT


TOKYO = ZoneInfo("Asia/Tokyo")
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")
SHANGHAI = ZoneInfo("Asia/Shanghai")
PHASES = ("asia", "asia_europe", "europe", "europe_us", "us")


def session(now):
    tokyo, london, ny = (now.astimezone(tz) for tz in (TOKYO, LONDON, NEW_YORK))
    asia = 9 <= tokyo.hour < 18
    europe = 8 <= london.hour < 17
    if 8 <= ny.hour < 17:
        return ("europe_us" if europe else "us"), ny
    if europe:
        return ("asia_europe" if asia else "europe"), london
    if asia:
        return "asia", tokyo
    return None, None


def relation(high, low, close, prior):
    if not prior:
        return "unknown"
    top, bottom = prior
    if high > top and low < bottom:
        return "both"
    if high > top:
        return "above" if close > top else "back_below_high"
    if low < bottom:
        return "below" if close < bottom else "back_above_low"
    if high == top or low == bottom:
        return "touch"
    return "inside"


class Context:
    def __init__(self):
        self.days = defaultdict(lambda: deque(maxlen=20))
        self.day = self.phase = self.last = self.ref = None
        self.widths = deque(maxlen=30)

    def update(self, now, high, low, close):
        phase, clock = session(now)
        if not phase or now.weekday() >= 5:
            return None
        date = now.date()
        if date != self.day:
            self.day, self.phase, self.ref = date, None, None
            self.asia = self.london = None
            self.widths.clear()
        contiguous = self.last is not None and now - self.last == MINUTE
        if not contiguous:
            self.widths.clear()
        if phase != self.phase:
            # Freeze the quoted pre-London range, the pre-NY London range and
            # finally the full London range. Never use an unfinished range.
            if phase == "asia_europe":
                self.ref = self.asia if self.phase == "asia" and contiguous else None
            elif phase == "europe" and self.phase != "asia_europe":
                self.ref = None
            elif phase == "europe_us":
                self.ref = self.london if self.phase == "europe" and contiguous else None
            elif phase == "us":
                self.ref = self.london if self.phase == "europe_us" and contiguous else None
            self.phase = phase
        if phase == "asia":
            self.asia = (max(high, self.asia[0]), min(low, self.asia[1])) if self.asia else (high, low)
        if phase in ("asia_europe", "europe", "europe_us"):
            self.london = (max(high, self.london[0]), min(low, self.london[1])) if self.london else (high, low)
        key = phase, clock.hour, clock.minute
        prev = self.days[key]
        width = high - low
        result = (phase, clock.strftime("%H:%M"), width, len(self.widths),
                  sum(w < width for w in self.widths), len(prev), sum(w < width for w in prev),
                  sum(w == width for w in prev), *(self.ref or ("", "")), relation(high, low, close, self.ref))
        prev.append(width)
        self.widths.append(width)
        self.last = now
        return result


def compare_days(path):
    """Retrospective counts only. Do not feed daily totals to Context."""
    days = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            days[row["utc"][:10]][row["session"]].append(int(row["range_cents"]))
    with path.with_name("m1_session_days.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("utc_date", "threshold_cents", *(field for name in PHASES
                         for field in (name + "_hits", name + "_minutes")), "highest_share"))
        for date, groups in days.items():
            if any(len(groups[p]) < 60 for p in PHASES):
                continue
            for limit in (200, 300, 500):
                counts = [(sum(w >= limit for w in groups[p]), len(groups[p])) for p in PHASES]
                shares = [Fraction(*pair) for pair in counts]
                best = max(shares)
                leaders = [p for p, s in zip(PHASES, shares) if s == best]
                writer.writerow((date, limit, *(n for pair in counts for n in pair), "|".join(leaders)))


def main():
    context = Context()
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    start = midnight_utc("2026-10-24")
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_session_context.csv"
    ).open("w", encoding="utf-8", newline="") as out:
        reader, writer = csv.reader(f), csv.writer(out)
        next(reader)
        writer.writerow(("utc", "beijing", "open", "high", "low", "close", "session", "local_minute",
                         "range_cents", "local_n", "local_smaller", "history_n", "history_smaller",
                         "history_equal", "prior_high_cents", "prior_low_cents", "position", "break_phase"))
        previous = ""
        for stamp, op, high, low, close, *_ in reader:
            if stamp < "2026-08":
                continue
            if stamp <= previous:
                print("Non-increasing timestamp", stamp)
                return
            previous = stamp
            now = datetime.fromisoformat(stamp)
            guard = CALENDAR.phase(stamp)
            if guard == "closed":
                continue
            info = context.update(now, *(round(float(x) * 100) for x in (high, low, close)))
            if info and stamp >= start:
                writer.writerow((stamp, now.astimezone(SHANGHAI).isoformat(), op, high, low, close,
                                 *info, guard))
    compare_days(folder / "m1_session_context.csv")


if __name__ == "__main__":
    main()
