"""Paired path diagnostics. Observing the other path is for comparison only."""
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from .m1_fixed_clock import read, write
from .m1_quote_unseal import measure
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def first_break(day, row):
    """Use a strict Bid close outside the pre-existing 16-close range."""
    high, low = max(row["path"]), min(row["path"])
    for h in range(1, 16):
        bid = int(day.q.close[row["j"]+h])
        if bid > high or bid < low:
            return h, 1 if bid > high else -1
    return 16, 0


def before(day, row):
    j = row["j"]
    if j < 75 or day.times[j]-day.times[j-75] != 75:
        return None
    ix = slice(j-75, j-15)
    return float(np.median(day.q.high[ix]-day.q.low[ix]))


def excursion(day, row, elapsed, side, minutes=None):
    """Test both directions at every remaining open, with spread and two-way costs."""
    q = day.q
    k = row["j"]+1+elapsed
    j = k+minutes if minutes is not None else row["j"]+16
    bid = int(q.op[k])
    change = q.op[k+1:j+1]-bid
    buy = change-int(q.spread[k-1])-40
    sell = -change-q.spread[k:j]-40
    along, against = (buy, sell) if side == 1 else (sell, buy)
    hits = np.flatnonzero((along > 0) | (against > 0))
    best = int(np.argmax(along))
    # A favourable open is only an observation. Separately check what had been
    # visible on the immediately preceding close, and what the next open gave.
    close = q.close[k:j]-bid
    pnl = close-int(q.spread[k-1])-40 if side == 1 else -close-q.spread[k:j]-40
    green = np.flatnonzero(pnl > 0)
    seen = int(green[0]) if len(green) else None
    return dict(first=("none" if not len(hits) else "along" if along[hits[0]] > 0 else "against"),
                green_at=q.stamps[k+seen] if seen is not None else None,
                next_net=int(along[seen]) if seen is not None else None,
                best=int(along[best]), best_at=q.stamps[k+1+best], finish=int(along[-1]))


def separation(pair, days):
    rows = [pair["a"], pair["b"]]
    events = [first_break(days[r["day"]], r) for r in rows]
    n = 0 if events[0][0] <= events[1][0] else 1
    h, side = events[n]
    if h == 16:
        return dict(kind="inside")
    if h == events[1-n][0]:
        return dict(kind="tie")
    if h == 15:
        return dict(kind="late")
    a, b = rows[n], rows[1-n]
    kind = "continue" if side == a["side"] else "reverse"
    obs = dict(kind=kind, elapsed=h, side=side, first=a["stamp"], other=b["stamp"])
    for name, r in (("lead", a), ("peer", b)):
        day = days[r["day"]]
        current = measure(day, dict(r, j=r["j"]+h, side=side), 15-h)
        baseline = measure(day, dict(r, side=side))
        observed = excursion(day, r, h, side)
        if observed["finish"] != current["same"]:
            return None
        obs[name] = dict(start=current["start"], end=current["end"],
                         before2=baseline["move2"]-current["move2"], after2=current["move2"],
                         net=current["same"], opposite=current["opposite"],
                         before_bid=baseline["bid"], bid=current["bid"], ask=current["ask"],
                         end_bid=current["end_bid"], end_ask=current["end_ask"], path=observed)
    return obs


def ranges(pair, days, marks):
    a, b = pair["a"], pair["b"]
    x, y = before(days[a["day"]], a), before(days[b["day"]], b)
    if x is None or y is None or x == y:
        return None
    a, b = (a, b) if x > y else (b, a)
    result = dict(busy=a["stamp"], quiet=b["stamp"])
    for label, r in (("high", a), ("low", b)):
        v = marks[r["stamp"]]
        result[label] = dict(abs2=abs(v["move2"]), net=v["same"],
                             within=int(abs(v["move2"]) <= v["cost2"]))
    return result


def outcome_group(path):
    if path["finish"] > 0:
        return "positive"
    return "gave_back" if path["best"] > 0 else "never_positive"


def attribution(paths):
    groups = defaultdict(list)
    for path in paths:
        groups[outcome_group(path)].append(path)
    return {name: dict(n=len(v), end_sum=sum(p["finish"] for p in v),
                       green=sum(p["green_at"] is not None for p in v),
                       next_sum=sum(p["next_net"] or 0 for p in v),
                       end_if_green=sum(p["finish"] for p in v if p["green_at"] is not None),
                       kept_next=sum((p["next_net"] or 0) > 0 for p in v))
            for name, v in groups.items()}


def horizon_check(entries, days):
    """Only later dates. Reserve the entire hour before inspecting any prices in it."""
    last, grouped, dropped = {}, defaultdict(list), Counter()
    for row, h, side in sorted(entries, key=lambda v: v[0]["stamp"]):
        d, j = row["day"], row["j"]
        if j-15 <= last.get(d, -1):
            dropped["overlap"] += 1
            continue
        day, k = days[d], j+1+h
        last[d] = k+60
        if k+60 > day.cutoff or k+60 >= len(day.q.op):
            dropped["cutoff"] += 1
            continue
        if day.times[k+60]-day.times[k] != 60:
            dropped["gap"] += 1
            continue
        for label, n in (("original", None), ("15", 15), ("30", 30), ("60", 60)):
            path = excursion(day, row, h, side, minutes=n)
            grouped[label].append(path)
    transitions = {}
    for label in ("original", "15", "30"):
        table = defaultdict(Counter)
        for early, late in zip(grouped[label], grouped["60"], strict=True):
            table[outcome_group(early)][outcome_group(late)] += 1
        transitions[label] = table
    return dict(excluded=dropped, to_60=transitions,
                horizons={k: attribution(v) for k, v in grouped.items()})


def summary(cases, moves):
    result = dict(counts=Counter(r["kind"] for r in cases))
    result["attribution"] = attribution(r["lead"]["path"] for r in cases if "lead" in r)
    for label in ("continue", "reverse"):
        v = [r for r in cases if r["kind"] == label]
        if v:
            result[label] = dict(n=len(v), wait=median(r["elapsed"] for r in v),
                used=mean(r["lead"]["before2"] for r in v)/2,
                left=mean(r["lead"]["after2"] for r in v)/2,
                net=mean(r["lead"]["net"] for r in v), peer=mean(r["peer"]["net"] for r in v),
                inverse=mean(r["lead"]["opposite"] for r in v),
                first=Counter(r["lead"]["path"]["first"] for r in v),
                gave_back=sum(r["lead"]["path"]["best"] > 0 >= r["lead"]["net"] for r in v),
                never_positive=sum(r["lead"]["path"]["best"] <= 0 for r in v),
                positive=sum(r["lead"]["net"] > 0 for r in v))
    result["vol"] = dict(n=len(moves), larger=sum(r["high"]["abs2"] > r["low"]["abs2"] for r in moves))
    if moves:
        for label in ("high", "low"):
            result["vol"][label] = dict(median=median(r[label]["abs2"] for r in moves)/2,
                mean=mean(r[label]["abs2"] for r in moves)/2, net=mean(r[label]["net"] for r in moves),
                inside=sum(r[label]["within"] for r in moves))
    return result


def run():
    data = read("quote_twins_recent_frozen")
    outcome = read("quote_pairs_recent_review")
    if any(tuple(obj["period"]) != PERIOD for obj in (data, outcome)):
        return None
    days = sessions()
    marks = outcome["marks"]
    cases, sizes, later = defaultdict(list), defaultdict(list), defaultdict(list)
    examples, checks = {}, defaultdict(list)
    for p in data["pairs"]:
        a, b = p["a"], p["b"]
        year = a["day"][:4]
        # Check the later date alone, without selecting the winner of a race
        # against its historical peer or requiring a usable endpoint for that peer.
        if marks[b["stamp"]]["reason"] == "ok":
            day = days[b["day"]]
            h, side = first_break(day, b)
            if h < 15:
                path = excursion(day, b, h, side)
                for k in ("all", year):
                    later[k].append(path)
                    checks[k].append((b, h, side))
        if any(marks[r["stamp"]]["reason"] != "ok" for r in (a, b)):
            continue
        row = separation(p, days)
        if row is None:
            return None
        move = ranges(p, days, marks)
        if [a["stamp"], b["stamp"]] == data["examples"].get(year):
            examples[year] = row
        for k in ("all", year):
            cases[k].append(row)
            if move is not None:
                sizes[k].append(move)
    report = {k: summary(v, sizes[k]) for k, v in cases.items()}
    for k, paths in later.items():
        report[k]["later_only"] = attribution(paths)
        report[k]["check"] = horizon_check(checks[k], days)
    return write("quote_separation_recent", dict(period=PERIOD, stats=report, examples=examples,
                                                cases=cases["all"], moves=sizes["all"]))


if __name__ == "__main__":
    print(run())
