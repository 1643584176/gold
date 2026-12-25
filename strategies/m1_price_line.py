"""Measure M1 direction persistence in elapsed time and in price distance."""

import csv
from collections import Counter, defaultdict
from datetime import datetime
from math import sqrt
from typing import NamedTuple

from .m1_ftmo import PRAGUE
from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_ftmo_intraday import beijing_cutoff
from .m1_ftmo_sequence import START, midnight_utc
from .m1_reclaim import ROOT


DISTANCES = (50, 100, 200, 500, 1000, 2000)  # cents
HORIZONS = (5, 15, 30, 60)


class Point(NamedTuple):
    op: int
    close: int
    spread: int
    high: int
    low: int


def segments(rows, start=START):
    """Never connect across a missing minute, a day change, or a liquidation boundary."""
    begin = midnight_utc(start)
    previous = day = None
    line = []
    for raw in rows:
        if raw[0] < begin:
            continue
        now = datetime.fromisoformat(raw[0])
        if previous and now <= previous:
            print("Non-increasing timestamp", raw[0])
            return
        local = now.astimezone(PRAGUE)
        today = local.date()
        if day != today or now - previous != MINUTE:
            if line:
                yield day.isoformat(), line, None
            line = []
        previous, day = now, today
        minute = local.hour * 60 + local.minute
        if minute > beijing_cutoff(local):
            continue
        phase = CALENDAR.phase(raw[0])
        point = Point(round(float(raw[1]) * 100), round(float(raw[4]) * 100), max(20, int(raw[6])),
                      round(float(raw[2]) * 100), round(float(raw[3]) * 100))
        if minute == beijing_cutoff(local) or phase != "open":
            if line:
                yield day.isoformat(), line, None if phase == "closed" else point.op
            line = []
        else:
            line.append(point)
    if line:
        yield day.isoformat(), line, None


def steps(line, distance):
    """Close-only comparator. The intrabar analysis uses first_touch instead."""
    anchor, last, run = line[0].close, 0, 0
    for i, p in enumerate(line):
        delta = p.close - anchor
        if abs(delta) >= distance:
            side = 1 if delta > 0 else -1
            run = run + 1 if last == side else 1
            anchor, last = p.close, side
            yield i, side, run


def minimum_path(p):
    """Lower bound on within-bar variation given the two possible extreme orders."""
    return 2 * (p.high - p.low) - abs(p.close - p.op)


def first_touch(p, anchor, distance):
    """Known opening crossings take priority. Zero indicates unknowable ordering."""
    upper, lower = anchor + distance, anchor - distance
    if p.op >= upper:
        return 1
    if p.op <= lower:
        return -1
    if p.high >= upper:
        return 0 if p.low <= lower else 1
    if p.low <= lower:
        return -1
    return None


def touches(line, distance):
    anchor = line[0].op
    for i, p in enumerate(line):
        side = first_touch(p, anchor, distance)
        if side is None:
            continue
        if not side:
            state = "ambiguous"
        elif side * (p.close - anchor) >= distance:
            state = "held"
        elif side * (p.close - anchor) > 0:
            state = "retraced"
        else:
            state = "returned"
        yield i, side, state, anchor
        # The next measurement begins after the entire bar is known. Never invent
        # another crossing in the same minute or reuse its high or low.
        anchor = p.close


def study_touches(line, groups):
    path = groups["path"]
    path["bars"] += len(line)
    path["body"] += sum(abs(p.close - p.op) for p in line)
    path["minimum"] += sum(minimum_path(p) for p in line)
    path["span"] += sum(p.high - p.low for p in line)
    for distance in DISTANCES:
        prev = None
        for i, side, state, anchor in touches(line, distance):
            p = line[i]
            for tag in ("all", state):
                c = groups[distance, tag]
                c["n"] += 1
                c["open_cross"] += abs(p.op - anchor) >= distance
                c["both"] += p.high >= anchor + distance and p.low <= anchor - distance
                c["close_inside"] += abs(p.close - anchor) < distance
            if prev is not None:
                j, direction, prior = prev
                for tag in ("all", prior, "up" if direction == 1 else "down"):
                    c = groups[distance, tag]
                    c["minutes"] += i - j
                    c["unknown" if not side else "same" if side == direction else "opposite"] += 1
            prev = (i, side, state) if side else None
            if side:
                groups[distance, "up" if side == 1 else "down"]["n"] += 1
        if prev is not None:
            for tag in ("all", prev[2], "up" if prev[1] == 1 else "down"):
                groups[distance, tag]["unfinished"] += 1


def write_touch_reports(folder, daily, periods):
    with (folder / "m1_price_line_touch.csv").open("w", encoding="utf-8", newline="") as f, (
        folder / "m1_price_line_path.csv"
    ).open("w", encoding="utf-8", newline="") as path:
        out, paths = csv.writer(f), csv.writer(path)
        paths.writerow(("period", "bars", "mean_body", "mean_range", "mean_minimum_path", "body_share_pct"))
        out.writerow(("period", "distance", "state", "events", "open_cross", "both", "close_inside",
                      "next_same", "next_opposite", "next_unknown", "unfinished", "same_pct_known",
                      "lower_pct", "upper_pct", "mean_minutes"))
        for period, use in periods.items():
            agg = defaultdict(Counter)
            for day, rows in daily.items():
                if use(day):
                    for key, counts in rows.items():
                        agg[key].update(counts)
            p = agg["path"]
            if not p["bars"]:
                continue
            paths.writerow((period, p["bars"], *(round(p[k] / p["bars"] / 100, 4)
                            for k in ("body", "span", "minimum")),
                            round(100 * p["body"] / p["minimum"], 2) if p["minimum"] else ""))
            for d in DISTANCES:
                for state in ("all", "held", "retraced", "returned", "ambiguous", "up", "down"):
                    c = agg[d, state]
                    known = c["same"] + c["opposite"]
                    n = known + c["unknown"]
                    out.writerow((period, d / 100, state, c["n"],
                                  *(c[k] if state not in ("up", "down") else ""
                                    for k in ("open_cross", "both", "close_inside")),
                                  c["same"], c["opposite"], c["unknown"], c["unfinished"],
                                  round(100 * c["same"] / known, 2) if known else "",
                                  round(100 * c["same"] / n, 2) if n else "",
                                  round(100 * (c["same"] + c["unknown"]) / n, 2) if n else "",
                                  round(c["minutes"] / n, 2) if n else ""))


def mark(line, boundary, i, j, side):
    # At each open only the previous completed minute's spread is available.
    if i + 1 >= len(line):
        return None
    out = line[j + 1].op if j + 1 < len(line) else boundary
    if out is None:
        return None
    gross = side * (out - line[i + 1].op)
    cost = (line[i].spread if side > 0 else line[j].spread) + 10
    return gross, gross - cost


def record(c, line, boundary, i, j, side, complete):
    c["signals"] += 1
    if complete:
        delta = side * (line[j].close - line[i].close)
        c["same" if delta > 0 else "opposite" if delta < 0 else "flat"] += 1
        c["duration"] += j - i
    else:
        c["unfinished"] += 1
    # Include the final partial move at the scheduled close, never backfill a gap.
    result = mark(line, boundary, i, j, side)
    if result is not None:
        gross, net = result
        c["priced"] += 1
        c["gross"] += gross
        c["net"] += net
        c["positive"] += net > 0


def analyze(line, boundary, groups):
    for cents in DISTANCES:
        size = cents / 100
        total = groups["distance", size, "all"]
        prev = None
        for event in steps(line, cents):
            if prev is not None:
                i, side, run = prev
                record(total, line, boundary, i, event[0], side, True)
                record(groups["distance", size, "up" if side > 0 else "down"],
                       line, boundary, i, event[0], side, True)
                record(groups["distance", size, f"run_{min(run, 3)}"],
                       line, boundary, i, event[0], side, True)
            prev = event
        if prev is not None:
            i, side, run = prev
            for tag in ("all", "up" if side > 0 else "down", f"run_{min(run, 3)}"):
                record(groups["distance", size, tag], line, boundary, i, len(line) - 1, side, False)
    for h in HORIZONS:
        c = groups["minutes", h, "all"]
        # Non-overlapping forward windows. The starting phase comes from the first quote.
        for i in range(h, len(line) - h, h):
            change = line[i].close - line[i - h].close
            if change:
                record(c, line, boundary, i, i + h, 1 if change > 0 else -1, True)


def summarize(sample):
    totals = Counter()
    for c in sample:
        totals.update(c)
    n = totals["same"] + totals["opposite"] + totals["flat"]
    trades = totals["priced"]
    rate = totals["same"] / n if n else 0
    days = [c for c in sample if c["same"] + c["opposite"] + c["flat"]]
    # Cluster by Prague day so many events on one day do not imply independent evidence.
    se = None
    if len(days) > 1:
        sq = sum((c["same"] - rate * (c["same"] + c["opposite"] + c["flat"])) ** 2 for c in days)
        se = sqrt(sq * len(days) / (len(days) - 1)) / n
    return (len(days), n, totals["same"], totals["opposite"], totals["flat"],
            round(rate * 100, 2) if n else "", round(196 * se, 2) if se is not None else "",
            round(totals["duration"] / n, 2) if n else "", totals["unfinished"], trades,
            round(totals["gross"] / trades / 100, 4) if trades else "",
            round(totals["net"] / trades / 100, 4) if trades else "",
            round(totals["net"] / trades / 5, 2) if trades else "",
            round(100 * totals["positive"] / trades, 2) if trades else "")


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    daily = defaultdict(lambda: defaultdict(Counter))
    touch_daily = defaultdict(lambda: defaultdict(Counter))
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        data = csv.reader(f)
        next(data)
        for day, line, boundary in segments(data):
            analyze(line, boundary, daily[day])
            study_touches(line, touch_daily[day])
    periods = {"all": lambda d: True, "recent": lambda d: d >= "2026-10-24",
               "outside_mar26": lambda d: not d.startswith("2026-03"),
               "since_apr26": lambda d: d >= "2026-04-01"}
    for year in range(2020, 2027):
        periods[str(year)] = lambda d, y=str(year): d.startswith(y)
    write_touch_reports(folder, touch_daily, periods)
    keys = sorted({k for groups in daily.values() for k in groups})
    with (folder / "m1_price_line.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("period", "axis", "size", "group", "days", "observations", "same", "opposite",
                      "flat", "same_pct", "approx_95_half_width_pp", "mean_minutes", "unfinished",
                      "priced", "gross_per_oz", "net_per_oz", "mean_net_20oz", "positive_pct"))
        for label, use in periods.items():
            subset = [g for d, g in daily.items() if use(d)]
            for key in keys:
                out.writerow((label, *key, *summarize([g[key] for g in subset if key in g])))
    print("Price line:", len(daily), "quote days", min(daily), max(daily))


if __name__ == "__main__":
    main()
