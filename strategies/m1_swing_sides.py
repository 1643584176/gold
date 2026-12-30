"""Separate four-unit movement in either direction from which side gets there first."""
import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .m1_market import ROOT, get_day, quote_index, save
from .m1_swing_duration import evaluate, fit_sample


TARGETS = ("either", "follows")


def passage(op, close, signal, side, unit, reason):
    """One uninterrupted quote block ending before the gap or liquidation bar."""
    k = signal+1
    if k >= len(close):
        return reason, None
    origin = int(op[k])
    reaches = np.flatnonzero(np.abs(close[k:]-origin) >= 4*unit)
    if not len(reaches):
        return reason, None
    j = k+int(reaches[0])
    return ("same" if side*(int(close[j])-origin) > 0 else "opposite"), j


def observe(day, signals, prior):
    if len(signals) != len(prior):
        return None
    q, end = day.q, day.cutoff
    edges = [*(np.flatnonzero(np.diff(day.times[:end]) != 1)+1).tolist(), end]
    indexes = {stamp: i for i, stamp in enumerate(q.stamps[:end])}
    rows, free = [], 0
    for r, old in zip(signals, prior):
        if any(r[k] != old[k] for k in ("bar", "side", "end")) or r["bar"] not in indexes:
            return None
        i = indexes[r["bar"]]
        z = next(edge for edge in edges if edge > i)
        result, j = passage(q.op[:z], q.close[:z], i, r["side"], old["unit"],
                            "gap" if z < end else "cutoff")
        if r["end"] == "target" and result != "same":
            return None
        # After a selected window resolves at a close, a signal on that close can
        # start the next observation at the following open. Gaps reset the clock.
        separate = i >= free
        if separate:
            free = z if j is None else j
        hit = j is not None
        rows.append(dict(bar=r["bar"], side=r["side"], end=r["end"], steps=r["steps"],
                         daily_first=r["daily_first"], features=r["features"], path=result,
                         separate=separate, hit=q.stamps[j] if hit else None,
                         labels=dict(either=hit, follows=result == "same" if hit else None),
                         predictions={}))
    return rows


def counts(rows):
    steps, cross = defaultdict(Counter), defaultdict(Counter)
    months = defaultdict(lambda: np.zeros(3))
    for r in rows:
        steps[r["steps"]][r["path"]] += 1
        cross[r["end"]][r["path"]] += 1
        m = months[r["bar"][:7]]
        m[0] += r["path"] in ("same", "opposite")
        m[1] += r["path"] == "same"
        m[2] += r["path"] == "same" and r["end"] == "reversal"
    result = dict(steps=steps, cross=cross, paths=Counter(r["path"] for r in rows))
    n = len(months)
    if n:
        weights = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
        samples = weights@np.array(list(months.values()))
        for name, col in (("same_given_hit", 1), ("reversal_given_same", 2)):
            ok = samples[samples[:, col-1] > 0]
            if len(ok):
                result[name] = np.quantile(ok[:, col]/ok[:, col-1], [.025, .975]).tolist()
    return result


def analyze(rows, refit=False):
    out = fit_sample(rows, refit, TARGETS)
    if not out:
        return None
    current = [r for r in rows if r["bar"] >= "2020"]
    separate = [r for r in current if r["separate"]]
    out["separate"] = {k: evaluate(separate, k, out["months"]) for k in TARGETS}
    out["counts"] = dict(all=counts(current), first=counts([r for r in current if r["daily_first"]]),
                         separate=counts(separate), early=counts([r for r in rows if r["bar"] < "2020"]))
    return out


def main():
    signals = json.loads((ROOT/"swing_duration.json").read_text(encoding="utf-8"))["rows"]
    prior = json.loads((ROOT/"swing_bipower.json").read_text(encoding="utf-8"))["rows"]
    if len(signals) != len(prior):
        print("Inconsistent event counts")
        return
    rows, index = [], quote_index()
    for date, group in groupby(signals, key=lambda r: r["bar"][:10]):
        batch = list(group)
        observed = observe(get_day(date, index), batch, prior[len(rows):len(rows)+len(batch)])
        if not observed:
            print("Symmetric outcome mismatch", date)
            return
        rows.extend(observed)
    out = analyze(rows)
    multi = analyze([dict(r, predictions={}) for r in rows if r["steps"] > 1], refit=True)
    if not out or not multi:
        print("Could not estimate annual models")
        return
    out.update(refit=multi, rows=rows)
    print(save("swing_sides", out))


if __name__ == "__main__":
    main()
