"""Price response to a deepened retracement, conditional on the frozen book."""
import json
from collections import Counter, defaultdict

import numpy as np

from .m1_market import ROOT, get_day, quote_index, save
from .m1_retrace_positions import position
from .m1_swing_retrace import resolve, setups


STATES = ("flat", "held", "other")


def exposure(fills, first, deep, side):
    """From the first reversal close through the deepening close, inclusively."""
    at_first = position(fills, first, side)
    at_deep = position(fills, deep, side)
    if at_first[0] == "aligned" and at_first == at_deep:
        return "held"
    if at_first[0] == "flat" and not any(first < f["entry"] <= deep for f in fills):
        return "flat"
    return "other"


def response(op, close, deep, side, first_close, limit):
    # The next open defines the symmetric distance on the second leg only.
    result = resolve(op, close, dict(b=deep, side=side, peak=first_close), limit)
    if result["end"] == "past_peak":
        result["end"] = "already_back"
    return result


def verify_prefix(op, close, t, unit, event):
    """Regenerate the first signal and both sides of its race at this exact close."""
    first = event["b"]
    prefix = list(setups(op[:first+1], close[:first+1], t[:first+1], unit))
    if not prefix or prefix[-1] != event:
        return False
    prior = resolve(op, close, event, "cutoff")
    return prior["end"] == "extend" and prior["elapsed"] == len(close)-first-1


def observe(day, fills, previous):
    q, times, end = day.q, day.times, day.cutoff
    unit = previous[0]["unit"]
    expected = {r["bar"]: r for r in previous}
    edges = [0, *(np.flatnonzero(np.diff(times[:end]) != 1)+1).tolist(), end]
    rows = []
    for a, z in zip(edges, edges[1:]):
        op, close, t = q.op[a:z], q.close[a:z], times[a:z]
        limit = "gap" if z < end else "cutoff"
        for event in setups(op, close, t, unit):
            b, side = event["b"], event["side"]
            first = q.stamps[a+b]
            original = expected.pop(first, None)
            race = resolve(op, close, event, limit)
            if (not original or original["unit"] != unit or original["launch"] != q.stamps[a+event["i"]]
                    or any(original[k] != v for k, v in {**event, **race}.items())):
                return None
            if race["end"] != "extend":
                continue
            i = b+race["elapsed"]
            if not verify_prefix(op[:i+1], close[:i+1], t[:i+1], unit, event):
                return None
            deep = q.stamps[a+i]
            state = exposure(fills, first, deep, side)
            result = response(op, close, i, side, event["price"], limit)
            resolved = result["end"] in ("recover", "extend")
            rows.append(dict(first=first, bar=deep, side=side, unit=unit, state=state,
                             price=event["price"], peak=event["peak"], deep_price=int(close[i]),
                             decision=q.stamps[a+i+result["elapsed"]] if resolved else None,
                             **result))
    if expected:
        return None
    rows.sort(key=lambda r: (r["bar"], r["first"]))
    seen = set()
    for i, r in enumerate(rows):
        r.update(first_daily=i == 0, first_in_state=r["state"] not in seen)
        seen.add(r["state"])
    return rows


def describe(rows):
    ends = Counter(r["end"] for r in rows)
    known = ends["recover"]+ends["extend"]
    return dict(n=len(rows), days=len({r["bar"][:10] for r in rows}), ends=ends,
                rate=ends["recover"]/known if known else None)


def by_state(rows):
    return {s: describe([r for r in rows if r["state"] == s]) for s in STATES}


def intervals(rows):
    """Resample whole months together across both groups, conditional on resolved events."""
    months = defaultdict(lambda: np.zeros(4))
    for r in rows:
        v = months[r["bar"][:7]]
        if r["state"] in ("flat", "held") and r["end"] in ("recover", "extend"):
            i = 0 if r["state"] == "flat" else 2
            v[i:i+2] += [r["end"] == "recover", 1]
    n = len(months)
    if not n:
        return {}
    weights = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), 10000)
    sims = weights@np.array(list(months.values()))
    out = {"months": n}
    for i, state in ((0, "flat"), (2, "held")):
        ok = sims[sims[:, i+1] > 0]
        if len(ok):
            out[state] = np.quantile(ok[:, i]/ok[:, i+1], [.025, .975]).tolist()
    paired = sims[(sims[:, 1] > 0) & (sims[:, 3] > 0)]
    if len(paired):
        diff = paired[:, 0]/paired[:, 1]-paired[:, 2]/paired[:, 3]
        out["flat_minus_held_pp"] = np.quantile(100*diff, [.025, .975]).tolist()
    return out


def report(rows):
    return dict(groups=by_state(rows), intervals=intervals(rows),
                years={y: by_state([r for r in rows if r["bar"].startswith(y)])
                       for y in sorted({r["bar"][:4] for r in rows})},
                sides={d: by_state([r for r in rows if r["side"] == d]) for d in (-1, 1)})


def main():
    source = json.loads((ROOT/"retrace_profile.json").read_text(encoding="utf-8"))["rows"]
    ledger = json.loads((ROOT/"retrace_positions.json").read_text(encoding="utf-8"))
    fills = defaultdict(list)
    days = defaultdict(lambda: defaultdict(list))
    for f in ledger["fills"]:
        fills[f["entry"][:10]].append(f)
    for name, group in source.items():
        for r in group:
            if r["bar"] >= "2020":
                days[r["bar"][:10]][name].append(r)
    index = quote_index()
    rows = {k: [] for k in source}
    for date, groups in sorted(days.items()):
        day = get_day(date, index)
        for name, previous in groups.items():
            events = observe(day, fills[date], previous)
            if events is None:
                print("Retracement mismatch", date, name)
                return
            rows[name].extend(events)
    summary = {k: dict(all=report(v), first=report([r for r in v if r["first_daily"]]),
                       first_in_state=report([r for r in v if r["first_in_state"]]))
               for k, v in rows.items()}
    print(save("deep_retrace", dict(rows=rows, report=summary)))
    for k, stats in summary.items():
        print(k, stats["all"]["groups"])


if __name__ == "__main__":
    main()
