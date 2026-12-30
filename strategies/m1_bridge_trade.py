"""Trade one failed price impulse per session. Signals consume only closed bars."""
import json
from collections import defaultdict

import numpy as np

from .m1_deep_entry import insert
from .m1_directional import changes
from .m1_execution import cut, net, order, stop_distance, valid
from .m1_idle_swing import sessions
from .m1_market import ROOT, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "bridge")


def shape(op, close, a, b, side, unit):
    """a is the original confirmation. b is the first opposite confirmation."""
    n = b-a
    if n <= 0:
        return None
    origin = int(op[a+1])
    move = side*(close[a+1:b+1]-origin)
    if np.any(np.abs(move) >= 4*unit):
        return None
    peak = int(move.max())
    endpoint = int(move[-1])
    # Twice the signed sum of deviations from the straight chord. No rounding at zero.
    area2 = 2*int(move.sum())-(n+1)*endpoint
    return dict(origin=origin, endpoint=endpoint, peak=peak, steps=n,
                area2=area2, area=area2/(2*n*unit))


def reversals(op, close, times, unit):
    edges = [0, *(np.flatnonzero(np.diff(times) != 1)+1).tolist(), len(close)]
    for start, end in zip(edges, edges[1:]):
        previous = None
        for _, j, new in changes(close[start:end], unit):
            b = j+start
            if previous is not None:
                record = shape(op, close, previous, b, -new, unit)
                if record:
                    yield dict(a=previous, b=b, side=-new, unit=unit, **record)
            previous = b


def contexts():
    # Alignment in the cache is relative to the newly confirmed direction.
    rows = json.loads((ROOT/"swing_streak.json").read_text(encoding="utf-8"))["rows"]
    index = defaultdict(dict)
    for r in rows:
        index[r["bar"][:10]][r["bar"]] = (r["unit"], r["side"], r["features"]["h1"],
                                          r["features"]["h4"])
    return index


def signal(day, limit, base, context):
    q = day.q
    unit = next(iter(context.values()))[0]
    for r in reversals(q.op[:limit], q.close[:limit], day.times[:limit], unit):
        b = r["b"]
        state = context.get(q.stamps[b])
        if not state or state[:2] != (unit, -r["side"]):
            return False
        if (r["area2"] > 0 and r["peak"] > 0 and r["endpoint"] < 0 and
                state[2:] == (1, 1) and not any(t[0] <= b < t[4] for t in base)):
            return r
    return None


def placement(day, r):
    q, k, side = day.q, r["b"]+1, -r["side"]
    target = r["origin"]+side*4*r["unit"]
    if not 0 < side*(int(q.op[k])-r["origin"]) < 4*r["unit"]:
        return None
    distance = min(r["peak"]-r["endpoint"], stop_distance(q.close[k-1]))
    trade = order(day, k, side, distance=distance)
    if not valid(trade):
        return None
    hits = np.flatnonzero(side*(q.close[k:trade[4]]-target) >= 0)
    if hits.size:
        return cut(trade, k+int(hits[0])+1), "target"
    return trade, "stop" if trade[4] < day.cutoff else "cutoff"


def planner(index):
    def alternatives(day, base, info, choices):
        plans = dict.fromkeys(choices, base)
        q, n = day.q, day.cutoff
        context = index.get(day.date)
        if not context:
            return None
        r = signal(day, n, base, context)
        if r is False:
            return None
        if r is None:
            return plans
        k = r["b"]+1
        visible = [(t[0], t[1], None, None, min(k, t[4])) for t in base if t[0] < k]
        if signal(day, k, visible, {s: v for s, v in context.items() if s <= q.stamps[k-1]}) != r:
            return None
        info.update(r, launch=q.stamps[r["a"]], reversal=q.stamps[k-1])
        if k >= n or day.times[k]-day.times[k-1] != 1:
            info["skip"] = "cutoff" if k >= n else "gap"
            return plans
        if any(t[0] == k for t in base):
            info["skip"] = "original_first"
            return plans
        result = placement(day, r)
        if result is None:
            info["skip"] = "open_invalid"
            return plans
        trade, why = result
        sequence = insert(day, base, trade)
        if any(a[4] >= b[0] for a, b in zip(sequence, sequence[1:])):
            return None
        kept = {t[0] for t in sequence}
        info.update(entry=q.stamps[k], exit=q.stamps[trade[4]], direction=trade[1],
                    why=why, price=trade[2], stop=trade[3], net=net(trade),
                    removed=[q.stamps[t[0]] for t in base if t[0] not in kept])
        plans["bridge"] = sequence
        return plans
    return alternatives


def main():
    variants = planner(contexts())
    summaries = {}
    for name, records, start in (("bridge_trade", sessions(), "2020-01-01"),
                                 ("bridge_trade_early", earlier(), "2017-01-01")):
        if not replay(records, name, start, modes=MODES, variants=variants):
            print("Account replay failed", name)
            return
        summaries[name] = report(name, MODES)
        print(name, summaries[name], flush=True)
    windows = rolling(modes=MODES, planner=variants)
    if not windows:
        print("Window replay failed")
        return
    save("bridge_trade_windows", windows)
    for mode, records in windows.items():
        print(mode, opportunity(records)[:3])
    wins = [r for records in windows.values() for r in records if r[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))
    print(save("bridge_trade_summary", summaries))


if __name__ == "__main__":
    main()
