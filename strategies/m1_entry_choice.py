"""Separate the decision to wait from direction, on the frozen regular signal stream."""
from collections import Counter
from multiprocessing import Pool

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_clock_replay import PERIODS
from .m1_execution import valid
from .m1_market import prefix
from .m1_reverse_signals import mirror


MODES = ("base", "first", "first_flip", "first_long", "first_short",
         "second", "second_flip", "second_long", "second_short")


def signals(day, base):
    """Pass only the already emitted regular fill instructions to the selector."""
    return [(t[0], t[1], t[3]) for t in base if day.times[t[0]] >= 360]


def select(day, emitted, index, reverse):
    if len(emitted) <= index:
        return None
    k, side, stop = emitted[index]
    if index:
        i, prior, level = emitted[0]
        if i >= k or side != prior:
            return None
        q = day.q
        worst = q.low[i:k] if prior > 0 else q.high[i:k]+q.spread[i-1:k-1]
        if not np.any(prior*(worst-level) <= 0):
            return None
    ref = int(day.q.close[k-1])+(int(day.q.spread[k-1]) if side < 0 else 0)
    return k, -side if reverse else side, side*(ref-stop)


def plans(day, base, distance):
    regular = [t for t in base if day.times[t[0]] >= 360]
    emitted = signals(day, base)
    paths, counts = {"base": base}, Counter()
    for i, mode in enumerate(("first", "second")):
        flip = mode+"_flip"
        paths[mode] = paths[flip] = paths[mode+"_long"] = paths[mode+"_short"] = ()
        if i >= len(regular):
            counts[mode+"_empty"] += 1
            continue
        t = regular[i]
        k, side = t[:2]
        view = prefix(day, k)
        if i and regular[0][4] >= k:
            return None
        opp = mirror(day, t)
        if mirror(day, opp)[:6] != t[:6]:
            return None
        for m, tr in ((mode, t), (flip, opp)):
            s = tr[1]
            anchor = int(view.q.close[-1])+(int(view.q.spread[-1]) if s < 0 else 0)
            known = select(view, emitted[:i+1], i, m == flip)
            if known != (k, s, s*(anchor-tr[3])):
                return None
            if not valid(tr):
                counts[m+"_invalid"] += 1
                continue
            paths[m] = (tr,)
            paths[mode+("_long" if s == 1 else "_short")] = (tr,)
            counts[m+"_signals"] += 1
    # No fallback to the original signal on a day without a second opportunity.
    primary = dict(paths)
    primary["base"] = limited(day, base)
    return paths, {m: {} for m in MODES}, primary, {}, counts


def run(args):
    return replay((*args, 0), study="entry_choice", modes=MODES, builder=plans)


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run, PERIODS))
