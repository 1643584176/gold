"""Trade the first eligible high-scoring confirmation, using prior years only."""
import numpy as np

from .m1_deep_entry import insert
from .m1_execution import cut, net, order, valid
from .m1_idle_swing import sessions
from .m1_market import get_day, quote_index, save
from .m1_recover31 import replay, report
from .m1_swing_competing import CAUSES, FULL, load, multinomial, softmax
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "competing")


def candidates(data, units):
    """Refit from past labels. A current candidate uses only the score and opening status."""
    rows = data["rows"]
    years = np.array([int(r["bar"][:4]) for r in rows])
    x = np.array([[1, *(r["features"][k] for k in FULL)] for r in rows])
    signals, fits = {}, {}
    for year in sorted(set(years.tolist()))[1:]:
        train = years < year
        y = np.eye(len(CAUSES))[[CAUSES.index(rows[i]["cause"]) for i in np.flatnonzero(train)]]
        beta = multinomial(x[train], y)
        if beta is None:
            return None
        cutoff = float(np.quantile(softmax(x[train], beta)[:, 0], .9))
        fits[year] = dict(cutoff=cutoff, coefficients=beta.tolist(), training=len(y))
        ids = np.flatnonzero(years == year)
        for i, p in zip(ids, softmax(x[ids], beta)[:, 0]):
            r = rows[i]
            if year >= 2020 and (abs(r["predictions"]["complete"]["competing"]-p) > 1e-10 or
                                 r["selected"]["competing"] != (p >= cutoff)):
                return None
            date = r["bar"][:10]
            if p >= cutoff and date not in signals:
                signals[date] = dict(signal=r["bar"], tick=r["entry"], side=r["features"]["side"],
                                     unit=units[date], score=float(p), threshold=cutoff)
    return signals, fits


def placement(day, k, side, unit):
    """Use the normal protective stop and exit at the next open after a closing trigger."""
    q = day.q
    trade = order(day, k, side)
    if not valid(trade):
        return None
    origin = side*int(q.op[k])
    best = side*int(q.close[k-1])
    for j in range(k, trade[4]):
        level = side*int(q.close[j])
        best = max(best, level)
        if best-level >= unit:
            return cut(trade, j+1), "reversal"
        if level-origin >= 4*unit:
            return cut(trade, j+1), "target"
    return trade, "stop" if trade[4] < day.cutoff else "cutoff"


def planner(signals):
    def alternatives(day, base, info, choices):
        plans = dict.fromkeys(choices, base)
        r = signals.get(day.date)
        if not r:
            return plans
        info.update(r)
        q = day.q
        k = q.stamps.index(r["tick"])
        if (k < 1 or k >= day.cutoff or q.stamps[k-1] != r["signal"] or
                day.times[k]-day.times[k-1] != 1 or any(t[0] <= k <= t[4] for t in base)):
            return None
        placed = placement(day, k, r["side"], r["unit"])
        if placed is None:
            info.update(skip="invalid_stop")
            return plans
        trade, why = placed
        sequence = insert(day, base, trade)
        if any(a[4] >= b[0] for a, b in zip(sequence, sequence[1:])):
            return None
        kept = {t[0] for t in sequence}
        info.update(entry=q.stamps[k], exit=q.stamps[trade[4]], price=trade[2],
                    stop=trade[3], net=net(trade), why=why,
                    removed=[q.stamps[t[0]] for t in base if t[0] not in kept])
        plans["competing"] = sequence
        return plans
    return alternatives


def historical():
    index = quote_index()
    for date, ref in load("swing_competing_early_plans").items():
        yield get_day(date, index), ref


def main():
    units = {r["bar"][:10]: r["unit"] for r in load("swing_streak")["rows"]}
    result = candidates(load("swing_competing"), units)
    if not result:
        print("Walk-forward score mismatch")
        return
    signals, fits = result
    variants = planner(signals)
    summary = dict(fits=fits, features=FULL, causes=CAUSES)
    for name, records, start in (("competing_trade", sessions(), "2020-01-01"),
                                 ("competing_trade_early", historical(), "2017-01-01")):
        if not replay(records, name, start, modes=MODES, variants=variants):
            print("Account replay failed", name)
            return
        summary[name] = report(name, MODES)
        print(name, summary[name]["competing"]["actual"], flush=True)
    save("competing_trade_summary", summary)
    run_windows(variants)


def run_windows(variants, costs=(0, 20, 40)):
    for cost in costs:
        windows = rolling(modes=MODES, planner=variants, cost=cost)
        if not windows:
            print("Window replay failed", cost)
            return
        suffix = f"_{cost}" if cost else ""
        print(save("competing_trade_windows"+suffix, windows), flush=True)
        for mode, records in windows.items():
            print(mode, opportunity(records)[:3])
        wins = [r for records in windows.values() for r in records if r[2] == "target_reached"]
        print("Combined disjoint", len(disjoint(wins)), flush=True)


if __name__ == "__main__":
    main()
