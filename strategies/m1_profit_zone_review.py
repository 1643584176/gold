"""Reconcile marked exits, actual exposure, identical entries and account turnover."""
from collections import Counter

import numpy as np

from .m1_approach_review import rebuild
from .m1_excursion_review import omit
from .m1_execution import order
from .m1_fixed_clock import read, write
from .m1_layer_ascent import compare
from .m1_market import prefix
from .m1_prior_excursion import band
from .m1_profit_zone import CONTROLS, MODES, NAME, SOURCE, Routes, protect, signals, trigger_for
from .m1_recent_quotes import sessions
from .m1_shift_timing import checked


def recover(day, events):
    if rebuild(day, events) is not None:
        return signals(events)
    return None


def verify(day, data):
    """Recompute exits using only signed liquidation closes available at each trigger."""
    index = {stamp: i for i, stamp in enumerate(day.q.stamps)}
    count = 0
    for stamp, sample in data["protection"].items():
        k, d, width = index[stamp], sample["side"], sample["width"]
        tr = order(day, k, d)
        if tr[4] != sample["end"]:
            return None
        ends = {r["at"] for r in sample["decisions"].values()}
        for at in ends:
            if not k < at <= tr[4]:
                return None
            view = prefix(day, at)
            prices = view.q.close[k:]+(view.q.spread[k:] if d < 0 else 0)
            marks = d*(prices-tr[2])-30
            tests = protect(marks.tolist(), view.times, k, width)
            expected = {x: t for x, t in sample["decisions"].items() if t["at"] <= at}
            if expected != {f"{rule}_{c}": t for (rule, c), t in tests.items()}:
                return None
            for (rule, cost), r in tests.items():
                if r["at"] != at:
                    continue
                p = r["set_at"]
                if not k <= r["armed"] <= p < at-1 or not r["mark"] < r["boundary"]:
                    return None
                gaps = np.flatnonzero(np.diff(view.times[k:p+1]) != 1)
                begin = int(gaps[-1])+1 if len(gaps) else 0
                current = band(marks[begin:p-k+1], width)
                if not current or current["lower"] != r["boundary"] or current["lower"] <= cost:
                    return None
                if rule == "fixed" and (r["armed"] != p or r["moves"]):
                    return None
            count += 1
    return count


def effects(original, new, triggers, delta):
    """Account for all differences. Only compare identical positions opened at the same time."""
    earlier, other = {}, {}
    for k in sorted(original.keys() & new.keys()):
        before, after = original[k], new[k]
        if any(before[x] != after[x] for x in ("side", "price", "stop", "ounces")):
            return None
        difference = after["pnl"]-before["pnl"]
        if triggers.get(k) == after["exit"] < before["exit"]:
            earlier[k] = difference
        else:
            other[k] = difference
    lost = {k: original[k]["pnl"] for k in sorted(original.keys()-new.keys())}
    added = {k: new[k]["pnl"] for k in sorted(new.keys()-original.keys())}
    remainder = delta-sum(earlier.values())-sum(other.values())-sum(added.values())+sum(lost.values())
    return dict(earlier=earlier, other=other, lost=lost, added=added, remainder=remainder,
                saved=sum(max(x, 0) for x in earlier.values()),
                forgone=sum(min(x, 0) for x in earlier.values()))


def audit():
    days, logs, books, windows, summary = (read(NAME+k) for k in
                                           ("events", "trades", "books", "windows", "summary"))
    fills = {m: checked(logs[m], days, m) for m in MODES[1:]}
    if not all(fills.values()):
        return None
    stamps, snapshots = {}, 0
    for d, day in sessions().items():
        count = verify(day, days[d])
        if count is None:
            return None
        snapshots += count
        for stamp, v in days[d]["protection"].items():
            stamps[stamp] = {rule: day.q.stamps[row["at"]] for rule, row in v["decisions"].items()}
            fixed = v["decisions"].get("fixed_0")
            if trigger_for("apart", v["width"], 0, {("fixed", 0): fixed}):
                stamps[stamp]["apart_0"] = stamps[stamp]["fixed_0"]
    audit = {}
    for m, actual in fills.items():
        parent, rule = m.rsplit("_", 1)
        hold = parent+"_hold"
        exits = {k: stamps[k].get(rule+"_0") for k in actual} if rule != "hold" else {}
        delta = summary[m+"-0-0"]["net"]-summary[hold+"-0-0"]["net"]
        change = effects(fills[hold], actual, exits, delta)
        if change is None or (m.startswith("solo_") and change["remainder"] != 0
                              and not any(t["ounces"] == 1 for t in logs[m]+logs[hold])):
            return None
        row = audit[m] = dict(actual=len(actual), effects=change, delta=delta,
                              eligible=sum(len(x["plans"][m]["eligible"]) for x in days.values()),
                              vs_hold=compare(books, windows, hold, m),
                              vs_base=compare(books, windows, "base", m))
        row["protected"] = {k: t["pnl"] for k, t in actual.items() if exits.get(k) == t["exit"]}
        if not row["vs_hold"] or not row["vs_base"]:
            return None
    write(NAME+"audit", audit)
    return snapshots


def sensitivity():
    if not omit(NAME, MODES, recover, build_routes=Routes()):
        return None
    return summarize()


def summarize():
    current, previous = read(NAME+"omissions"), read(SOURCE+"omissions")
    if any(current[m] != previous[m] for m in CONTROLS[1:]):
        return None
    audit = read(NAME+"audit")
    sensitivity = {}
    for m, outcomes in current.items():
        if len(outcomes) != audit[m]["actual"]:
            return None
        sensitivity[m] = dict(passes=Counter(t["passed"] for t in outcomes.values()),
                              lowest=min(t["net"] for t in outcomes.values()),
                              highest=max(t["net"] for t in outcomes.values()))
    return write(NAME+"review", sensitivity)


if __name__ == "__main__":
    count = audit()
    print(count, flush=True)
    if count is not None:
        print(sensitivity())
