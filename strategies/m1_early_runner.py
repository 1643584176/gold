"""Carry an early winner past its scheduled exit only when it has earned its own risk."""
from collections import Counter

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_recent import PERIOD


MODES = ("base", "runner")


def mark(view, side, entry):
    q = view.q
    price = int(q.close[-1])+(int(q.spread[-1]) if side < 0 else 0)
    return (side*(price-entry)-30)*20


def release(view, start, side, entry):
    """First observed close that would no longer leave positive net at normal costs."""
    q = view.q
    for i in range(start, len(q.close)):
        price = int(q.close[i])+(int(q.spread[i]) if side < 0 else 0)
        if side*(price-entry) <= 30:
            return i+1
    return None


def extend(day, early):
    k, side, entry, stop, end = early[:5]
    if day.times[end] != 345 or day.times[end-1] != 344:
        return early
    risk = (side*(entry-stop)+30)*20
    last = mark(prefix(day, end), side, entry)
    if last != early[7][-1]:
        return None
    if last < risk:
        return early
    full = order(day, k, side)
    if full[:4] != early[:4] or full[4] < end:
        return None
    # Ignore the old scheduled exit, keep the original stop from the entry minute.
    breaches = np.flatnonzero(full[7][end-k:] <= 0)
    j = end+int(breaches[0])+1 if breaches.size else None
    if release(prefix(day, j or full[4]), end, side, entry) != j:
        return None
    return cut(full, j) if j is not None else full


class Runner:
    def __init__(self):
        self.days = {}

    def __call__(self, day, base, distance):
        paths = dict.fromkeys(MODES, base)
        primary = dict.fromkeys(MODES, limited(day, base))
        count = Counter()
        if day.times[base[0][0]] < 360:
            early, regular = base[:2]
            run = extend(day, early)
            if run is None:
                return None
            if run is not early:
                # If still occupied at the first regular entry, none of its retries exist.
                free = run[4] < regular[0]
                paths["runner"] = (run, *base[1:]) if free else (run,)
                count["eligible"] += 1
                count["blocked"] += int(not free)
                q = day.q
                self.days[day.date] = dict(entry=q.stamps[run[0]], scheduled=q.stamps[early[4]],
                                           mark=int(early[7][-1]), exit=q.stamps[run[4]],
                                           regular=q.stamps[regular[0]], blocked=not free)
        return paths, dict.fromkeys(MODES, {}), primary, {}, count


def run():
    builder = Runner()
    name = replay((*PERIOD, 0), study="early_runner", modes=MODES, builder=builder)
    if not name:
        return None
    logs = read(name+"_trades")["runner"]
    actual = {}
    for t in logs:
        d = t["entry"][:10]
        event = builder.days.get(d)
        if not event or t["ounces"] != 20:
            continue
        if t["entry"] == event["entry"]:
            if t["exit"] > event["exit"]:
                return None
            if t["exit"] > event["scheduled"]:
                actual[d] = t["exit"]
        elif d in actual and event["blocked"]:
            return None
    print("Extended", len(actual), "of", len(builder.days))
    if actual:
        return write(name+"_events", dict(period=PERIOD, events=builder.days, actual=actual))
    return None


if __name__ == "__main__":
    print(run())
