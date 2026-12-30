"""Compare adjacent directional changes using only closes available at confirmation."""
import csv
import json
from collections import defaultdict, deque
from itertools import product
from typing import NamedTuple

from .m1_directional import changes, legs, threshold, write_row
from .m1_idle_swing import SOURCE
from .m1_market import ROOT, get_day, quote_index, save
from .m1_setup import span


class Push(NamedTuple):
    start: int
    minutes: int
    displacement: int
    travel: int


def pace(previous, current):
    # Compare ratios exactly. Equal duration or efficiency belongs to the residual group.
    diff = current.displacement * previous.travel - previous.displacement * current.travel
    if current.minutes < previous.minutes and diff > 0:
        return "fast"
    if current.minutes > previous.minutes and diff < 0:
        return "slow"
    return "other"


def boundary(level, pivot, price, side):
    """A low must break strictly below the old low. Highs use the mirror rule."""
    if side*(pivot-level) >= 0:
        return "held"
    return "reclaimed" if side*(price-level) >= 0 else "outside"


def features(closes, times, distance):
    previous = None
    pivots = deque(maxlen=2)
    for a, b, d in changes(closes, distance):
        travel = sum(abs(closes[i]-closes[i-1]) for i in range(a+1, b+1))
        current = Push(a, times[b]-times[a], d*(closes[b]-closes[a]), travel)
        start = previous.start if previous else a
        missing = times[b]-times[start]-(b-start)
        label = "first" if previous is None else "gap" if missing else pace(previous, current)
        level = None
        status = "initial"
        if len(pivots) == 2:
            old = pivots[0]
            level = closes[old]
            status = ("gap" if times[b]-times[old] != b-old
                      else boundary(level, closes[a], closes[b], d))
        yield dict(bar=b, direction=d, group=label, missing_before=missing,
                   boundary=status, level=level,
                   minutes=current.minutes, move=current.displacement, travel=current.travel,
                   prev_minutes=previous.minutes if previous else None,
                   prev_move=previous.displacement if previous else None,
                   prev_travel=previous.travel if previous else None)
        previous = current
        pivots.append(a)


def scan():
    offsets = quote_index()
    baseline = json.loads(SOURCE.read_text(encoding="utf-8"))
    history = deque(maxlen=20)
    temp = ROOT/"swing_pace.partial"
    writer = None
    with temp.open("w", encoding="utf-8", newline="") as stream:
        for date in sorted(offsets):
            if not "2016-11-01" <= date < "2026-12-24":
                continue
            day = get_day(date, offsets)
            if not 0 < day.cutoff < len(day.times):
                continue
            if date >= "2017":
                ref = baseline.get(date)
                if len(history) != 20 or (date >= "2020" and not ref):
                    print("Missing history or reference", date)
                    return
                base = (ref.get("both") or ref["base"]) if ref else None
                closes = day.q.close[:day.cutoff-1].tolist()
                times = day.times.tolist()
                signals = features(closes, times, threshold(history))
                index = {stamp: i for i, stamp in enumerate(day.q.stamps)}
                for info, leg in zip(signals, legs(day, history, base), strict=True):
                    b = info["bar"]
                    if day.q.stamps[b+1] != leg["entry"] or info["direction"] != leg["side"]:
                        print("Signal mismatch", date, b)
                        return
                    j = index[leg["exit"]]
                    record = dict(date=date, **info, entry=leg["entry"], exit=leg["exit"],
                                  missing_after=times[j]-times[b]-(j-b), idle=leg["idle"],
                                  gross=20*leg["side"]*(leg["exit_bid"]-leg["bid"]),
                                  follow=leg["follow"], fade=leg["fade"])
                    writer = write_row(stream, writer, record)
            history.append(span(day))
    temp.replace(ROOT/"swing_pace.csv")
    return True


def stats(rows):
    result = dict(n=len(rows), gross=sum(int(r["gross"]) for r in rows))
    for mode in ("follow", "fade"):
        daily = defaultdict(int)
        for row in rows:
            daily[row["date"]] += int(row[mode])
        total = sum(daily.values())
        result[mode] = dict(net=total, days=len(daily), wins=sum(x > 0 for x in daily.values()),
                            ex_top5=sum(sorted(daily.values())[:-5]),
                            extra4=total-400*len(rows), extra8=total-800*len(rows))
    return result


def summarize():
    groups = defaultdict(list)
    with (ROOT/"swing_pace.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            year = row["date"][:4]
            periods = (year, "early" if year < "2020" else "reference")
            states = ["all"]
            if row["idle"]:
                states.append("idle" if row["idle"] == "1" else "busy")
            if row["missing_before"] == row["missing_after"] == "0":
                states.append("continuous")
            labels = (row["group"], "level_"+row["boundary"], "all")
            for key in product(periods, labels, ("both", row["direction"]), states):
                groups["/".join(key)].append(row)
    print(save("swing_pace_stats", {k: stats(v) for k, v in sorted(groups.items())}))


if __name__ == "__main__" and scan():
    summarize()
