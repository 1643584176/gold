"""Rebuild the frozen UTC baseline as one continuous study on the current M1 export."""
from collections import deque

from .m1_baseline import generate
from .m1_clock_replay import replay
from .m1_direction_profit import classify
from .m1_directional import threshold
from .m1_fixed_clock import OUTPUT, write
from .m1_market import FILES, get_day, quote_index
from .m1_setup import span


# Retain one whole prior month in the file. The final UTC date is still in progress.
PERIOD = ("ten", "2016-12-30", "2017-02-01", "2026-12-30")


def rebuild():
    period, warmup, start, end = PERIOD
    index = quote_index(FILES, OUTPUT/"quote_index.json")
    if min(index) != warmup or max(index) != end:
        return None
    days, closed, labels = {}, [], {}
    history = deque(maxlen=20)
    rows = gaps = 0
    for d in sorted(index):
        day = get_day(d, index)
        rows += len(day.times)
        gaps += int(((day.times[1:]-day.times[:-1]) > 1).sum())
        if d >= end:
            continue
        if day.cutoff == 0:
            closed.append(d)
            continue
        if day.cutoff == len(day.times):
            print("Unavailable cutoff", d)
            return None
        if d >= start:
            if len(history) < 20:
                return None
            unit = threshold(history)
            bars = list(zip(day.times[:day.cutoff].tolist(), day.q.close[:day.cutoff].tolist()))
            labels[d] = dict(unit=unit, group=classify(bars, 4*unit), finer=classify(bars, 2*unit))
        history.append(span(day))
        days[d] = day
    plans = generate(days.values(), start=start)
    if not plans or list(plans) != list(labels):
        return None
    name = "base_"+period
    scope = dict(period=PERIOD, rows=rows, intraday_gaps=gaps, closed=closed,
                 warmup=len(days)-len(plans), sessions=len(plans), last=max(plans))
    print(scope, flush=True)
    write(name+"_scope", scope)
    write(name+"_scale", labels)
    write(name+"_plans", plans)
    return bool(replay(days, plans, start, name, writer=write))


if __name__ == "__main__":
    print(rebuild())
