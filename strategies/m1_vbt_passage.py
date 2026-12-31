"""All-session swing breaks, prior-session crossings and a vectorbt parameter grid."""
from collections import Counter, deque
from itertools import product
import os

import numpy as np

from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, get_day
from .m1_setup import span
from .m1_ten_year import PERIOD
from .m1_vbt_levels import signatures


DIVISORS = (4, 8)
TIMINGS = ("break", "return")
DIRECTIONS = ("trend", "fade", "path", "inverse")
EXITS = ("hold", "trail")
GRID = tuple(product(DIVISORS, TIMINGS, DIRECTIONS, EXITS))
INPUT = "passage_ten_grid"


def scale(history, divisor):
    n = len(history)*divisor
    return (sum(history)+n-1)//n


def triggers(day, step):
    """One close break per confirmed extreme. A new break supersedes a pending return."""
    prices = day.q.close.tolist()
    clock = day.times.tolist()
    top = bottom = pending = None
    trend = high = low = 0
    for i in range(min(day.cutoff-1, len(prices))):
        p = prices[i]
        if not i or clock[i]-clock[i-1] != 1:
            top = bottom = pending = None
            trend, high, low = 0, i, i
            continue
        if p >= prices[high]:
            high = i
        if p <= prices[low]:
            low = i
        if trend != 1 and p-prices[low] >= step:
            bottom, trend, high = (low, i), 1, i
        elif trend != -1 and prices[high]-p >= step:
            top, trend, low = (high, i), -1, i
        broken = None
        if trend == 1 and top and p > prices[top[0]]:
            broken, top = (1, *top, i), None
        elif trend == -1 and bottom and p < prices[bottom[0]]:
            broken, bottom = (-1, *bottom, i), None
        if clock[i+1]-clock[i] != 1:
            continue
        if broken:
            pending = broken
            yield (i+1, 0, *broken)
        elif pending and pending[0]*(p-prices[pending[1]]) < 0:
            yield (i+1, 1, *pending)
            pending = None


def previous_passages(day):
    """Strict crossings on adjacent quoted minutes. Neither touches nor gaps qualify."""
    p = day.q.close[:day.cutoff]
    mask = (np.diff(day.times[:day.cutoff]) == 1) & (p[1:] != p[:-1])
    return (np.sort(np.minimum(p[1:], p[:-1])[mask]),
            np.sort(np.maximum(p[1:], p[:-1])[mask]))


def count_at(intervals, price):
    lower, upper = intervals
    return int(lower.searchsorted(price, side="left")-upper.searchsorted(price, side="right"))


def apply_grid(size, phase, direction, passes, divisor, timing, policy, exit_rule):
    """Signed 1 = normal stop and cutoff. Signed 2 = also exit on a one-step retreat."""
    sign = np.where(passes < 2, 1, -1) if policy >= 2 else 1
    if policy % 2:
        sign = -sign
    return np.where((size == divisor) & (phase == timing), direction*sign*(1+exit_rule), 0)


def codes(vbt, raw):
    factory = vbt.IndicatorFactory(
        input_names=["size", "phase", "direction", "passes"],
        param_names=["divisor", "timing", "policy", "exit_rule"],
        output_names=["decision"]).from_apply_func(apply_grid)
    results = factory.run(*np.asarray(raw, dtype=np.int64).T, list(DIVISORS),
                          [0, 1], list(range(len(DIRECTIONS))), [0, 1], param_product=True)
    expected = list(product(DIVISORS, range(2), range(4), range(2)))
    if list(results.decision.columns) != expected:
        print("Parameter layout mismatch", results.decision.columns)
        return None
    return results.decision.to_numpy()


def generate():
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    os.environ["MPLCONFIGDIR"] = str(OUTPUT/"mpl_cache")
    import vectorbt as vbt

    idx = read("quote_index")
    if idx["files"] != signatures(FILES) or tuple(read("base_ten_scope")["period"]) != PERIOD:
        return None
    history, previous = deque(maxlen=20), None
    rows, raw, counts = {}, [], Counter()
    for d in sorted(idx["days"]):
        if not PERIOD[1] <= d < PERIOD[3]:
            continue
        day = get_day(d, idx["days"])
        if day.cutoff == 0:
            continue
        if day.cutoff == len(day.times):
            return None
        if d >= PERIOD[2]:
            if len(history) != 20:
                return None
            rows[d] = {}
            for size in DIVISORS:
                step = scale(history, size)
                items = []
                for evt in triggers(day, step):
                    k, phase, side, pivot, confirmed, cross = evt
                    if not pivot < confirmed < cross <= k-1:
                        return None
                    price = int(day.q.close[pivot])
                    n = count_at(previous, price)
                    raw.append((size, phase, side, n))
                    items.append([*evt, price, n])
                    counts[f"{size}_{TIMINGS[phase]}"] += 1
                rows[d][str(size)] = dict(step=step, items=items)
        history.append(span(day))
        previous = previous_passages(day)
    if list(rows) != list(read("base_ten_plans")) or not raw:
        return None
    print("Events", counts, flush=True)
    signal = codes(vbt, raw)
    if signal is None:
        return None
    i = 0
    for group in rows.values():
        for size in DIVISORS:
            for item in group[str(size)]["items"]:
                offset = (DIVISORS.index(size)*2+item[1])*8
                subset = signal[i, offset:offset+8]
                if np.count_nonzero(signal[i]) != 8 or not np.all(subset):
                    return None
                item.append(subset.tolist())
                i += 1
    if i != len(raw) or signatures(FILES) != idx["files"]:
        return None
    return write(INPUT, dict(version=vbt.__version__, files=idx["files"], days=rows,
                             params=GRID, counts=counts))


if __name__ == "__main__":
    print(generate())
