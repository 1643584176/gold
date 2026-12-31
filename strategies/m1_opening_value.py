"""First normal spread of a quote day relative to the previous session's median mid."""
from collections import Counter

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_recent import PERIOD


MODES = ("base", "discount", "premium", "buy", "fade", "follow")


def reference(day):
    """Lower median of available pre-cutoff midquotes (twice cents) and spread (cents)."""
    n = day.cutoff
    j = (n-1)//2
    fee = day.q.spread[:n]
    mid = day.q.close[:n]*2+fee
    return day.date, int(np.partition(mid, j)[j]), int(np.partition(fee, j)[j])


def first(day, prior):
    old, level, normal = prior
    if old >= day.date:
        return None
    for k in range(1, min(len(day.q.close)+1, day.cutoff)):
        if day.times[k] >= 345:
            break
        fee = int(day.q.spread[k-1])
        if fee > normal or day.times[k]-day.times[k-1] != 1:
            continue
        bid = int(day.q.close[k-1])
        position = int(2*bid > level)-int(2*(bid+fee) < level)
        return k, position
    return None


def policy(mode, zone):
    if mode == "buy":
        return 1
    if mode == "discount":
        return int(zone < 0)
    if mode == "premium":
        return int(zone > 0)
    if mode == "fade":
        return -zone
    if mode == "follow":
        return zone
    return 0


def combine(base, trade):
    """Existing orders win ties. The morning addition has no effect on regular signals."""
    if trade is None or base[0][0] <= trade[0]:
        return base
    return (trade, *(t for t in base if t[0] > trade[4]))


def morning(day, k, side):
    t = order(day, k, side)
    if not valid(t):
        return None
    end = min(day.cutoff, int(day.times.searchsorted(345)))
    return cut(t, end) if t[4] >= end else t


class Study:
    def __init__(self, prior):
        self.prior = prior
        self.events = {}

    def __call__(self, day, base, distance):
        if self.prior[0] >= day.date:
            return None
        found = first(day, self.prior)
        data = dict(prior=self.prior, slots={})
        self.events[day.date] = data
        paths = dict.fromkeys(MODES, base)
        counts = Counter()
        if found:
            k, zone = found
            if first(prefix(day, k), self.prior) != found:
                return None
            data.update(signal=day.q.stamps[k-1], entry=day.q.stamps[k], zone=zone)
            options = {s: morning(day, k, s) for s in (-1, 1)}
            for m in MODES[1:]:
                side = policy(m, zone)
                seq = combine(base, options.get(side))
                if seq is base:
                    continue
                t = seq[0]
                if (not all(a[4] < b[0] for a, b in zip(seq, seq[1:]))
                        or any(b[0] not in [z[0] for z in seq] for b in base if day.times[b[0]] >= 360)):
                    return None
                data["slots"][m] = dict(side=side, stop=t[3], exit=day.q.stamps[t[4]],
                                        displaced=len(seq) == len(base))
                paths[m] = seq
                counts[m+"_scheduled"] += 1
        self.prior = reference(day)
        return paths, dict.fromkeys(MODES, {}), dict.fromkeys(MODES, limited(day, base)), {}, counts


def audit(name, events, modes):
    logs = read(name+"_trades")
    actual = {}
    for m in modes:
        active = []
        for t in logs[m]:
            event = events[t["entry"][:10]]
            slot = event["slots"].get(m)
            if not slot or t["entry"] != event["entry"]:
                continue
            if (t["side"] != slot["side"] or t["stop"] != slot["stop"]
                    or t["exit"] > slot["exit"] or t["ounces"] != 20):
                return None
            active.append(t["entry"])
        if not active:
            return None
        actual[m] = active
    return write(name+"_events", dict(period=PERIOD, days=events, actual=actual))


def run():
    warm = read("base_recent_scope")["warmup"]
    prior = reference(get_day(warm[-1], read("quote_index")["days"]))
    study = Study(prior)
    name = replay((*PERIOD, 0), study="opening_value", modes=MODES, builder=study)
    if name:
        return audit(name, study.events, MODES[1:])
    return None


if __name__ == "__main__":
    print(run())
