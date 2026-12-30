"""Price-path study at frozen regular entries. No orders or hindsight date selection."""
from collections import Counter, deque
from math import log, tanh

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_directional import changes, threshold
from .m1_execution import net, valid
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_market import FILES, get_day, prefix
from .m1_reverse_signals import opposite
from .m1_setup import span


def levels(day, k, side, stop, unit, previous):
    """Distances on the signal bid scale. The short stop itself stays on ask."""
    q = day.q
    price, spread = int(q.close[k-1]), int(q.spread[k-1])
    radius = side*(price+(spread if side < 0 else 0)-stop)
    gaps = np.flatnonzero(np.diff(day.times[:k]) != 1)
    start = int(gaps[-1])+1 if gaps.size else 0
    prices = q.close[start:k].tolist()
    pivots = {}
    for a, b, direction in changes(prices, unit):
        # An upward confirmation identifies a low on the long stop's side.
        pivots[direction] = (prices[a], q.stamps[start+a], q.stamps[start+b])

    def describe(d):
        line = price-d*radius
        row = dict(bid=line, stop=line+(spread if d < 0 else 0), state="missing")
        if d in pivots:
            p, pivot, confirmed = pivots[d]
            distance = d*(price-p)
            state = ("passed" if distance <= 0 else "between" if distance < radius
                     else "at" if distance == radius else "far")
            row.update(state=state, price=p, pivot=pivot, confirmed=confirmed,
                       distance=distance, margin=radius-distance)
        return row

    used = int(q.high[:k].max()-q.low[:k].min())
    return dict(unit=unit, radius=radius, price=price, spread=spread,
                volatility=[log(unit/100), tanh(previous/(8*unit)-1), tanh(used/(8*unit)),
                            log(radius/unit)], original=describe(side), inverse=describe(-side))


def path(day, k, side, info):
    """Raw first touches; a gap only censors the question still unresolved then."""
    q, end = day.q, day.cutoff
    def hit(d, level):
        extreme = q.low[k:end] if d > 0 else q.high[k:end]+q.spread[k-1:end-1]
        found = np.flatnonzero(d*(extreme-level) <= 0)
        return k+int(found[0]) if found.size else end

    a = hit(side, info["original"]["stop"])
    b = hit(-side, info["inverse"]["stop"])
    gaps = np.flatnonzero(np.diff(day.times[k-1:end+1]) != 1)
    gap = k+int(gaps[0]) if gaps.size else end+1
    if gap <= min(a, b):
        first = "gap"
    elif a == b:
        first = "none" if a == end else "same"
    else:
        first = "original" if a < b else "inverse"
    both = None
    if first in ("original", "inverse") and gap > max(a, b):
        both = max(a, b) < end
    return dict(first=first, both=both, original_bar=a, inverse_bar=b,
                gap=q.stamps[gap] if gap <= end else None, cutoff=end)


def retry_timing(day, regular, inverse, outcome):
    """Outcome attribution only. The second entry may precede the opposite touch."""
    retries = regular[1:]
    result = dict(retry_net=sum(map(net, retries)), mirror_retry_net=sum(map(net, inverse[1:])),
                  retry=day.q.stamps[retries[0][0]] if retries else None)
    if outcome["first"] == "original" and outcome["both"]:
        j = outcome["inverse_bar"]
        timing = ("no_retry" if not retries else "before" if j < retries[0][0]
                  else "entry_bar" if j == retries[0][0] else "later")
        result.update(timing=timing, opposite_touch=day.q.stamps[j])
    return result


def extract(period, warmup, start, end, index):
    plans = read(f"base_{period}_plans")
    pairs = read("direction_pairs_"+period)
    scales = read(f"base_{period}_scale")
    history, rows, conflicts = deque(maxlen=20), [], Counter()
    for d in sorted(index):
        if not warmup <= d < end:
            continue
        day = get_day(d, index)
        if d >= start:
            base = prepare(day, plans[d])
            if not base or len(history) != 20:
                return None
            regular = base[int(day.times[base[0][0]] < 360):]
            inverse = opposite(day, regular, conflicts)
            if not inverse or not all(map(valid, regular)):
                return None
            k, side, _, stop = regular[0][:4]
            unit = threshold(history)
            if (not 0 < k < day.cutoff or day.times[k]-day.times[k-1] != 1
                    or unit != scales[d]["unit"] or inverse[0][0] != k):
                return None
            args = k, side, stop, unit, history[-1]
            info = levels(prefix(day, k), *args)
            if info != levels(day, *args) or info["inverse"]["stop"] != inverse[0][3]:
                return None
            outcome = path(day, k, side, info)
            if (outcome["original_bar"], outcome["inverse_bar"]) != (regular[0][4], inverse[0][4]):
                return None
            pair = dict(entry=day.q.stamps[k], side=side, original=sum(map(net, regular)),
                        inverse=sum(map(net, inverse)))
            if pairs[d] != pair:
                return None
            rows.append(dict(date=d, signal=day.q.stamps[k-1], levels=info, **outcome, **pair,
                             **retry_timing(day, regular, inverse, outcome),
                             first_delta=net(inverse[0])-net(regular[0]),
                             day_delta=pair["inverse"]-pair["original"]))
        history.append(span(day))
    if [r["date"] for r in rows] == list(plans) == list(pairs):
        return rows
    return None


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        print("Rebuild fixed UTC+0 inputs first")
        return
    for args in PERIODS:
        rows = extract(*args, index["days"])
        if not rows:
            print("Signal, price or execution mismatch", args[0])
            return
        print(write("stop_pair_"+args[0], rows), Counter(r["first"] for r in rows), flush=True)
    return True


if __name__ == "__main__":
    print(run())
