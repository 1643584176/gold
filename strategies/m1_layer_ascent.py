"""Independent returns from below into the intraday closing range, UTC M1."""
from collections import Counter
from datetime import datetime, timedelta
from functools import partial

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_density import densest, zone
from .m1_intraday_layers import SOURCE as FROZEN, attribution, layers, zone_change
from .m1_layer_shift import ARM, snapshot
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_holding import occupancy
from .m1_shift_timing import NAME as TIMING, checked, plan, signals
from .m1_shift_verdict import NAME as VERDICT, hold
from .m1_two_directions import step


LABEL = "layer_ascent"
NAME = LABEL+"_recent_0_"
RULES = ("prior", "rise", "both", "prior_hold", "rise_hold", "both_hold")
MODES = ("base", *RULES, *("solo_"+m for m in RULES))
CONTROLS = {"prior": (TIMING, "directional"), "prior_hold": (VERDICT, "late_hold")}


def ascent(day, j, lower, upper):
    """Last low of the uninterrupted excursion and exact median in half cents."""
    p = day.q.close
    if j < 1 or p[j-1] >= lower or not lower <= p[j] < upper:
        return None
    start = j-1
    while start and p[start-1] < lower:
        start -= 1
    if day.times[j]-day.times[start] != j-start:
        return None
    trough = j-1-int(np.argmin(p[start:j][::-1]))
    low = int(p[trough])
    interior = sorted(int(x) for x in p[trough+1:j] if low < x < lower)
    n = len(interior)
    if not n:
        return None
    return dict(j=j, start=start, trough=trough, low=low, lower=lower, upper=upper,
                median2=interior[(n-1)//2]+interior[n//2], n=n, close=int(p[j]))


def freeze(day):
    """Compute the range from preceding real bid closes, using the real cost scale."""
    p = day.q.close
    end = min(day.cutoff, len(p))
    rows, counts = [], Counter()
    for i in np.flatnonzero(p[1:end] > p[:end-1]):
        j = int(i)+1
        w = step(day, j)
        count, spans = densest(p[:j], w)
        lower, last = spans[0][0], spans[-1][1]
        upper = last+w
        if count < 2 or last >= lower+w:
            counts["sparse" if count < 2 else "tie"] += 1
            continue
        if p[j-1] >= lower or p[j] < lower:
            continue
        if p[j] >= upper:
            counts["jump"] += 1
            continue
        view = prefix(day, j+1)
        z = zone(view, j)
        if (z["lo"], z["hi"]) != (lower, upper):
            return None
        row = ascent(view, j, lower, upper)
        if z["kind"] == "gap" or day.times[j]-day.times[j-1] != 1:
            counts["gap"] += 1
        elif row is None:
            start = j-1
            while start and p[start-1] < lower:
                start -= 1
            counts["gap" if day.times[j]-day.times[start] != j-start else "no_middle"] += 1
        else:
            rows.append(row)
    return rows, counts


def stamp(day, k):
    """A truncated view contains the pending decision time but no quote for it."""
    if k < len(day.q.stamps):
        return day.q.stamps[k]
    return (datetime.fromisoformat(day.q.stamps[k-1])+timedelta(minutes=1)).isoformat()


def observe(day, rows):
    """Reflect only the close comparisons in layers. Orders always use real quotes."""
    view = day._replace(q=day.q._replace(close=-day.q.close))
    signed = [dict(j=r["j"], high=-r["low"], median2=-r["median2"]) for r in rows]
    at = {r["j"]: r for r in rows}
    _, _, tests = layers(view, signed)
    orders, events = {}, {}
    for k, t in tests.items():
        armed = snapshot(view, signed, k).get(k)
        if not armed or "first" in armed or any(armed[a] != t[a] for a in ARM):
            return None
        old, new = at[t["outer"]], at[t["local"]]
        change = zone_change(old, new)
        high, target2 = -armed["floor"], -armed["ceiling2"]
        if (high != int(day.q.close[new["j"]:k].max()) or target2 != old["median2"]
                or not target2 < 2*int(day.q.close[k-1]) <= new["median2"]):
            return None
        row = dict(k=k, local=new["j"], outer=old["j"], high=high, target2=target2,
                   local2=new["median2"], close=-armed["price"], shift=change,
                   status=t["end"], until=t["until"])
        if "first" in t:
            i = t["decision"]
            seen = snapshot(view, signed, i).get(k)
            if (not seen or seen.get("first") != t["first"] or seen.get("decision") != i
                    or any(seen[a] != armed[a] for a in ARM)):
                return None
            # Audit the first crossing in the original, unreflected price coordinates.
            earlier = day.q.close[k:i-1]
            price = int(day.q.close[i-1])
            side = 1 if t["first"] == "failure" else -1
            if (np.any(earlier > high) or np.any(2*earlier <= target2)
                    or (side > 0 and price <= high) or (side < 0 and 2*price > target2)
                    or day.times[i]-day.times[k-1] != i-k+1):
                return None
            agree = change == ("up" if side > 0 else "down")
            row.update(status="agree" if agree else "other", entry=stamp(day, i),
                       boundary="high" if side > 0 else "median", decision=i)
            if agree:
                orders[i] = side
        events[stamp(day, k)] = row
    return orders, events


def evidence(day):
    frozen = freeze(day)
    if frozen is None:
        return None
    rows, counts = frozen
    result = observe(day, rows)
    if result is None:
        return None
    orders, events = result
    return orders, dict(rows=rows, excluded=counts, tests=events)


def merge(prior, rise):
    """Keep at most one signal per open, skipping simultaneous disagreement."""
    together, shared, conflicts = {}, [], []
    for k in sorted(prior.keys() | rise.keys()):
        if k in prior and k in rise:
            if prior[k] != rise[k]:
                conflicts.append(k)
                continue
            shared.append(k)
        together[k] = prior.get(k, rise.get(k))
    return together, shared, conflicts


def routes(day, base, sources, modes):
    main, guards, plans = dict(base=base), dict(base=limited(day, base)), {}
    for m in modes[1:]:
        policy = m.removeprefix("solo_")
        directions = sources[policy.removesuffix("_hold")]
        fill = partial(hold, directions=directions) if policy.endswith("_hold") else None
        result = plan(day, base, directions, m.startswith("solo_"), fill=fill)
        if result is None:
            return None
        main[m], guards[m], plans[m] = result
    return plans, (main, dict.fromkeys(modes, {}), guards, {}, Counter())


class Ascent:
    def __init__(self):
        self.source = read(FROZEN+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        old = signals(day, self.source[day.date]["events"]["frozen"])
        new = evidence(day)
        if old is None or new is None:
            return None
        prior = old[0]["directional"]
        rise, info = new
        both, shared, conflicts = merge(prior, rise)
        sources = dict(prior=prior, rise=rise, both=both)
        result = routes(day, base, sources, MODES)
        if result is None:
            return None
        plans, paths = result
        self.days[day.date] = dict(events=info, plans=plans,
                                   shared=[day.q.stamps[k] for k in shared],
                                   conflicts=[day.q.stamps[k] for k in conflicts])
        return paths


def changes(before, after):
    return dict(gained=sorted(after-before), lost=sorted(before-after))


def compare(books, windows, previous, mode):
    a, b = (books[m+"-0-0"][-1] for m in (previous, mode))
    if a.keys() != b.keys() or [r[0] for r in windows[previous]] != [r[0] for r in windows[mode]]:
        return None
    profit = changes(*({d for d, pnl in daily.items() if pnl > 0} for daily in (a, b)))
    targets = changes(*({r[0] for r in windows[m] if r[2] == "target_reached"} for m in (previous, mode)))
    delta = {d: b[d]-a[d] for d in a if b[d] != a[d]}
    return dict(profit=profit, targets=targets, delta=delta,
                ex_top5=sum(sorted((b[d]-v for d, v in a.items()), reverse=True)[5:]))


def overlaps(days, logs, fills, mode):
    """Locate every new opportunity in the actual merged book, including exit opens."""
    outcomes = {}
    for d, row in days.items():
        prior = set(row["plans"]["prior"]["eligible"])
        active = [t for t in logs[mode] if t["entry"][:10] == d]
        for k in row["plans"]["rise"]["eligible"]:
            trade = next((t for t in active if t["entry"] <= k <= t["exit"]), None)
            if k in row["conflicts"]:
                reason = "conflict"
            elif k in row["shared"]:
                reason = "shared"
            elif k in fills:
                reason = "filled"
            elif trade is None:
                reason = "flat_skipped"
            elif trade["entry"] not in fills:
                reason = "original_or_micro"
            elif trade["entry"] in prior:
                reason = "prior"
            else:
                reason = "rise"
            outcomes[k] = reason
    return outcomes


def review(study):
    results = {}
    for suffix in ("trades", "books", "windows"):
        data = results[suffix] = read(NAME+suffix)
        references = {name: read(name+suffix) for name in (TIMING, VERDICT)}
        for key, value in data.items():
            m, sep, end = key.partition("-")
            rule = m.removeprefix("solo_")
            if rule in CONTROLS:
                source, control = CONTROLS[rule]
                ref = ("solo_" if m.startswith("solo_") else "")+control+sep+end
                if references[source][ref] != value:
                    return None
    logs = results["trades"]
    audit = {}
    for m in MODES[1:]:
        fills = checked(logs[m], study.days, m)
        if not fills:
            return None
        row = audit[m] = dict(actual=len(fills),
                              eligible=sum(len(v["plans"][m]["eligible"]) for v in study.days.values()))
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
            row["comparison"] = occupancy(logs, m, fills)
        if "both" in m:
            row["coverage"] = overlaps(study.days, logs, fills, m)
            prior = m.replace("both", "prior")
            row["vs_prior"] = compare(results["books"], results["windows"], prior, m)
            if row["vs_prior"] is None:
                return None
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Ascent()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
