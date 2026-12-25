"""Session boundary sensitivity. Features stop at the signal close, outcomes start next open."""

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import groupby

from .m1_ftmo_breakout import RECENT
from .m1_ftmo_breaks import CALENDAR
from .m1_ftmo_sequence import START
from .m1_price_line import Point, first_touch
from .m1_session_context import LONDON, NEW_YORK, ROOT


OFFSETS = (-60, -30, 0, 30, 60)
OUTCOMES = ("extend", "reverse", "both", "timeout", "missing")


def opening(day, zone):
    local = datetime.fromisoformat(day).replace(hour=8, tzinfo=zone)
    return local.astimezone(timezone.utc).hour * 60


def signals(bars, start, boundary):
    """First fresh excursion per boundary, then the first retest after a close outside."""
    # Use only the uninterrupted run into the handoff, allowing for the Asia open gap.
    begin = boundary
    while begin > start and begin - 1 in bars:
        begin -= 1
    if boundary - begin < 60:
        return
    top = max(bars[i].high for i in range(begin, boundary))
    bottom = min(bars[i].low for i in range(begin, boundary))
    for t in range(boundary, boundary + 60):
        p = bars.get(t)
        if p is None:
            return
        up, down = p.high > top, p.low < bottom
        if not (up or down):
            continue
        if up and down:
            yield t, "two_sides", 0, 0, 0
            return
        side, level = (1, top) if up else (-1, bottom)
        recent = [bars[i] for i in range(t - 15, t)]
        width = max(q.high for q in recent) - min(q.low for q in recent)
        if not width:
            return
        held = side * (p.close - level) > 0
        yield t, "outside" if held else "returned", side, level, width
        if held:
            for j in range(t + 1, t + 16):
                q = bars.get(j)
                if q is None:
                    return
                if (q.low <= level if up else q.high >= level):
                    state = "retest_held" if side * (q.close - level) > 0 else "retest_lost"
                    yield j, state, side, level, width
                    return
        return


def outcome(bars, t, side, distance):
    if t + 1 not in bars:
        return "missing"
    anchor = bars[t + 1].op
    for j in range(t + 1, t + 31):
        if j not in bars:
            return "missing"
        reached = first_touch(bars[j], anchor, distance)
        if reached is not None:
            if reached == 0:
                return "both"
            return "extend" if reached == side else "reverse"
    return "timeout"


def daily(source):
    previous = ""
    for day, rows in groupby(source, lambda r: r[0][:10]):
        if day < START or datetime.fromisoformat(day).weekday() >= 5:
            continue
        bars = {}
        for stamp, op, high, low, close, *_ in rows:
            if stamp <= previous:
                print("Non-increasing timestamp", stamp)
                return
            previous = stamp
            minute = int(stamp[11:13]) * 60 + int(stamp[14:16])
            if minute >= 15 * 60 + 45 or CALENDAR.phase(stamp) != "open":
                continue
            bars[minute] = Point(round(float(op) * 100), round(float(close) * 100), 0,
                                 round(float(high) * 100), round(float(low) * 100))
        yield day, bars


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(Counter)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_handoff_recent.csv"
    ).open("w", newline="", encoding="utf-8") as events:
        reader = csv.reader(f)
        next(reader)
        writer = csv.writer(events)
        writer.writerow(("day", "market", "shift_minutes", "bar_utc", "state", "side",
                         "level_cents", "width_cents", "half", "full"))
        for day, bars in daily(reader):
            london, ny = opening(day, LONDON), opening(day, NEW_YORK)
            periods = (day[:4], "recent" if day >= RECENT else "previous")
            for market, start, boundary in (("London", 0, london), ("NewYork", london, ny)):
                for shift in OFFSETS:
                    for t, state, side, level, width in signals(bars, start, boundary + shift):
                        labels = []
                        for scale, dist in (("half", (width + 1) // 2), ("full", width)):
                            label = outcome(bars, t, side, dist) if side else "unclassified"
                            labels.append(label)
                            for period in periods:
                                stats[period, market, shift, state, scale][label] += 1
                        if day >= RECENT:
                            writer.writerow((day, market, shift, f"{t//60:02}:{t%60:02}", state,
                                             side, level, width, *labels))
    with (folder / "m1_handoff.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(("period", "market", "shift_minutes", "state", "scale", "events",
                      *OUTCOMES, "unclassified"))
        for key, counts in sorted(stats.items()):
            out.writerow((*key, sum(counts.values()), *(counts[k] for k in (*OUTCOMES, "unclassified"))))


if __name__ == "__main__":
    main()
