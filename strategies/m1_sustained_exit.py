"""A fixed exit reference from the first sustained favorable move of a regular fill."""
from collections import Counter

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_ten_year import PERIOD


MODES = ("base", "sustained")
WIDTH = 15


def signal(times, distances, risk, width=WIDTH):
    """Use the first complete favorable interval only. A later high never moves it."""
    if len(times) < width or risk <= 0:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(distances, width)
    continuous = (times[width-1:]-times[:len(times)-width+1]) == width-1
    lows = windows.min(axis=1)
    starts = np.flatnonzero(continuous & (lows > risk))
    if not starts.size:
        return None
    start = int(starts[0])
    lock = int(lows[start])
    losses = np.flatnonzero(distances[start+width:] < lock)
    if not losses.size:
        return None
    return start+width-1, lock, start+width+int(losses[0])


def verify(view, k, side, entry, risk):
    """Streaming replication on a truncated history, without the exit bar."""
    q = view.q
    run, ref, armed = [], None, None
    for j in range(k, len(q.close)):
        quote = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
        move = side*(quote-entry)
        if armed is not None:
            if move < ref:
                return armed-k, ref, j-k
            continue
        if j > k and view.times[j] != view.times[j-1]+1:
            run.clear()
        if move <= risk:
            run.clear()
        else:
            run.append(move)
        if len(run) == WIDTH:
            armed, ref = j, min(run)
    return None


class ExitStudy:
    def __init__(self):
        self.changed = {}
        self.plans = {}

    def __call__(self, day, base, distance):
        first = int(day.times[base[0][0]] < 360)
        seq = base
        for pos, trade in enumerate(base[first:], first):
            k, side, entry, stop, end = trade[:5]
            risk = side*(entry-stop)
            close = day.q.close[k:end]
            if side < 0:
                close = close+day.q.spread[k:end]
            outcome = signal(day.times[k:end], side*(close-entry), risk)
            if outcome is None:
                continue
            armed, ref, marker = outcome
            j = k+marker+1
            if j > end or verify(prefix(day, j), k, side, entry, risk) != outcome:
                return None
            # This closes the regular sequence. No later stop-dependent attempts.
            seq = base[:pos]+(cut(trade, j),)
            stamp = day.q.stamps[k]
            self.changed[stamp] = dict(armed=day.q.stamps[k+armed], distance=ref, risk=risk,
                                       signal=day.q.stamps[j-1], exit=day.q.stamps[j],
                                       original=day.q.stamps[end], removed=len(base)-pos-1)
            break
        paths = dict(base=base, sustained=seq)
        for t in seq:
            self.plans[day.q.stamps[t[0]]] = (t[1], t[2], t[3], day.q.stamps[t[4]])
        return (paths, dict.fromkeys(MODES, {}), {m: limited(day, s) for m, s in paths.items()},
                {}, Counter(changed=int(seq is not base)))


def run():
    builder = ExitStudy()
    name = replay((*PERIOD, 0), study="sustained", modes=MODES, builder=builder)
    if not name:
        return None
    logs = read(name+"_trades")
    actual, before = [], {t["entry"]: t for t in logs["base"] if t["ounces"] == 20}
    for t in logs["sustained"]:
        key = t["entry"]
        if key not in builder.plans:
            return None
        side, entry, stop, end = builder.plans[key]
        if t["side"] != side or t["price"] != entry:
            return None
        if t["ounces"] == 1:
            continue
        if t["stop"] != stop or t["exit"] > end:
            return None
        if key in builder.changed and t["exit"] == end:
            prior = before.get(key)
            actual.append(dict(entry=key, exit=end, pnl=t["pnl"],
                               base_pnl=prior["pnl"] if prior else None,
                               base_exit=prior["exit"] if prior else None))
    if not actual:
        return None
    print(len(builder.changed), "planned", len(actual), "filled")
    return write(name+"_audit", dict(changed=builder.changed, actual=actual))


if __name__ == "__main__":
    print(run())
