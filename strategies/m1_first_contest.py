"""First regular entry: compare two net moves off the same open before a new adverse break."""
from collections import Counter

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_recent import PERIOD


MODES = ("base", "close", "turn")


def moves(view, k, side, entry):
    """Hypothetical opposite entry is a price reference only. Values in cents/oz."""
    q = view.q
    opposite = int(q.op[k])+(int(q.spread[k-1]) if side < 0 else 0)-side*10
    bid, ask = q.close[k:], q.close[k:]+q.spread[k:]
    own = side*((bid if side > 0 else ask)-entry)-30
    other = -side*((ask if side > 0 else bid)-opposite)-30
    return own, other


def contest(own, other):
    """First positive side, first recovery, then which side exceeds the first excursion."""
    positive = np.flatnonzero(own > 0)
    if not positive.size:
        return None
    recovery = int(positive[0])
    if not recovery:
        return None
    low = int(other[:recovery].argmax())
    hurdle = int(other[low])
    if hurdle <= 0:
        return None
    hits = np.flatnonzero((own[recovery:] >= hurdle) | (other[recovery:] > hurdle))
    if not hits.size:
        return None
    j = recovery+int(hits[0])
    if own[j] >= hurdle:
        return None
    return low, recovery, j, hurdle, int(own[recovery:j].max())


def confirm(view, k, side, entry):
    """Replicate the decision one bar at a time, without seeing the pending open."""
    q = view.q
    counter = int(q.op[k])+(int(q.spread[k-1])+10 if side < 0 else -10)
    first = bounce = None
    hurdle = best = 0
    for j in range(k, len(q.close)):
        bid, ask = int(q.close[j]), int(q.close[j]+q.spread[j])
        own = side*((bid if side > 0 else ask)-entry)-30
        other = -side*((ask if side > 0 else bid)-counter)-30
        if bounce is None:
            if other > hurdle:
                hurdle, first = other, j-k
            if own > 0:
                bounce = j-k
        if bounce is not None:
            best = max(best, own)
            if best >= hurdle:
                return None
            if other > hurdle:
                return first, bounce, j-k, hurdle, best
    return None


class Contest:
    def __init__(self):
        self.events = {}

    def __call__(self, day, base, distance):
        pos = int(day.times[base[0][0]] < 360)
        trade = base[pos]
        k, side, entry, _, end = trade[:5]
        paths = dict.fromkeys(MODES, base)
        count = Counter()
        q = day.q
        if end > k:
            view = prefix(day, end)
            hit = contest(*moves(view, k, side, entry))
            if confirm(view, k, side, entry) != hit:
                return None
            if hit is not None:
                low, recovery, j, hurdle, best = hit
                i = k+j+1
                if confirm(prefix(day, i), k, side, entry) != hit:
                    return None
                if day.times[i]-day.times[k] != i-k or i >= day.cutoff:
                    count["gap_or_cutoff"] += 1
                else:
                    # Since the original stop no longer governs, discard all its retries.
                    close = base[:pos]+(cut(trade, i),)
                    paths["close"] = paths["turn"] = close
                    count["close"] += 1
                    event = dict(entry=q.stamps[k], side=side, first=q.stamps[k+low],
                                 recovery=q.stamps[k+recovery], trigger=q.stamps[i-1],
                                 hurdle=hurdle, best=best, exit=q.stamps[i], turn=None)
                    self.events[day.date] = event
                    if i+1 < day.cutoff and day.times[i+1]-day.times[i] == 1:
                        _, opp = moves(prefix(day, i+1), k, side, entry)
                        if opp[-1] > hurdle:
                            fresh = order(day, i+1, -side)
                            if valid(fresh):
                                paths["turn"] = close+(fresh,)
                                event["turn"] = q.stamps[i+1]
                                count["turn"] += 1
        # Keep the original regular signal on defensive and minimum-day accounts.
        primary = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), primary, {}, count


def run():
    builder = Contest()
    name = replay((*PERIOD, 0), study="first_contest", modes=MODES, builder=builder)
    if not name:
        return None
    logs, checks = read(name+"_trades"), {}
    for mode in MODES[1:]:
        closed, turns = [], []
        for t in logs[mode]:
            d = t["entry"][:10]
            event = builder.events.get(d)
            if not event or t["ounces"] != 20:
                continue
            if t["entry"] == event["entry"] and t["exit"] == event["exit"]:
                closed.append(d)
            if (mode == "turn" and t["entry"] == event["turn"] and d in closed
                    and t["side"] == -event["side"]):
                turns.append(d)
        if not closed or (mode == "turn" and not turns):
            return None
        checks[mode] = dict(closed=closed, turns=turns)
        print(mode, len(closed), len(turns), flush=True)
    return write(name+"_events", dict(period=PERIOD, events=builder.events, actual=checks))


if __name__ == "__main__":
    print(run())
