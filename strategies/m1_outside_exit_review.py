"""Verify actual exit changes, account chronology and sensitivity to individual trades."""
from collections import Counter
import json
from types import SimpleNamespace

import numpy as np

from . import m1_outside_exit as study
from .m1_accounts import defensive, reset_if_due
from .m1_approach_review import rebuild
from .m1_bollinger_replay import CachedBook
from .m1_excursion_review import omit
from .m1_execution import costlier, order
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_layer_ascent import compare
from .m1_layer_departure import policy
from .m1_lot_size import SizeBook, summary
from .m1_market import parse_start, prefix
from .m1_outside_count import NAME as COUNT
from .m1_outside_exit import (CONTROLS, COSTS, GROUPS, MODES, NAME, PERIOD, SOURCE, OutsideRoutes,
                              crossings, signals)
from .m1_outside_profile import SOURCE as BREAKS, classify
from .m1_outside_profile_review import control, independent_band, raw_review
from .m1_profit_zone_review import effects, verify
from .m1_recent_quotes import sessions
from .m1_reentry_gate_review import timeout_highs
from .m1_shift_timing import checked


def omissions(name=NAME, routes=OutsideRoutes):
    source = read(BREAKS+"events")

    def recover(day, expected):
        events = source[day.date]["events"]
        if rebuild(day, events) is None:
            return None
        rows = classify(day, events)
        if rows is None or rows != expected:
            return None
        for r in rows.values():
            if r["state"] != "direct":
                outside = day.q.close[r["i"]:r["k"]-1]
                if independent_band(outside, r["width"]) != r["new"]:
                    return None
        return signals(rows)

    if not omit(name, MODES, recover, build_routes=routes()):
        return None
    previous, results = read(SOURCE+"omissions"), read(name+"omissions")
    if any(previous[m] != results[m] for m in CONTROLS[1:]):
        return None
    data, logs = read(name+"events"), read(name+"trades")
    if any(set(group) != set(checked(logs[m], data, m)) for m, group in results.items()):
        return None
    return write(name+"review", {m: dict(passes=Counter(t["passed"] for t in group.values()),
                                         lowest=min(t["net"] for t in group.values()),
                                         highest=max(t["net"] for t in group.values()))
                                 for m, group in results.items()})


def independent(day, trade, end, bounds, cost):
    """Vector check with already marked liquidation P&L, stopping before the first hole."""
    k, side = trade[:2]
    gaps = np.flatnonzero(np.diff(day.times[k:end+1]) != 1)
    stop = k+int(gaps[0]) if gaps.size else end
    prices = day.q.close[k:stop]+(day.q.spread[k:stop] if side < 0 else 0)
    lo, hi = bounds
    beyond = prices >= hi if side > 0 else prices < lo
    opposite = prices < lo if side > 0 else prices >= hi
    armed = np.flatnonzero(beyond & (trade[7][:stop-k] > 20*cost))
    times = dict(reached=None, back=None, lost=None)
    if armed.size:
        p = int(armed[0])+1
        times["reached"] = k+p
        for label, mask in (("back", ~beyond), ("lost", opposite)):
            hits = np.flatnonzero(mask[p:])
            if hits.size:
                times[label] = k+p+int(hits[0])+1
    return times


def verify_crossings(day, info):
    checked_at = 0
    for fee, observed in info["observed"].items():
        cost = int(fee)
        for stamp, data in observed.items():
            r = info["events"][stamp]
            k, side = r["k"], r["side"]
            if r["state"] not in GROUPS:
                return None
            bounds = r["new"]["lower"], r["new"]["upper"]
            trade = order(day, k, side)
            fixed = info["protection"][stamp]["decisions"].get("fixed_"+fee)
            end = fixed["at"] if fixed and fixed["boundary"]-cost >= r["width"] else trade[4]
            expected = independent(day, trade, end, bounds, cost)
            if dict(end=end, **expected) != data:
                return None
            for at in set(expected.values())-{None}:
                view = prefix(day, at)
                observed_now = crossings(view, k, at, side, trade[2], bounds, cost)
                if observed_now != {x: v if v and v <= at else None for x, v in expected.items()}:
                    return None
                checked_at += 1
    return checked_at


def validate(name=NAME, routes=OutsideRoutes):
    data, logs, books, stats = (read(name+k) for k in ("events", "trades", "books", "summary"))
    bases = read("base_recent_plans")
    start = parse_start(PERIOD[2])
    accounts = {(m, c): SizeBook(start, 20, c, log=True) for m in MODES for c in COSTS}
    builder = routes(COSTS)
    counts = Counter()
    for d, day in sessions().items():
        info = data[d]
        protected, observed = verify(day, info), verify_crossings(day, info)
        if protected is None or observed is None:
            return None
        counts.update(protected=protected, observed=observed)
        plan = builder(day, prepare(day, bases[d]), signals(info["events"]), MODES)
        if (plan is None or plan[0] != info["plans"] or builder.evidence() != info["protection"]
                or builder.records() != info["observed"]):
            return None
        now = parse_start(d)
        for (m, c), book in accounts.items():
            reset_if_due(book, now)
            guard = defensive(book, now) or book.finishing
            paths = plan[1][2 if guard else 0]
            seq = paths[m, c] if c and m != "base" else paths[m]
            if not book.step(day, now, tuple(costlier(t, c) for t in seq), {}):
                return None
    for (m, c), book in accounts.items():
        book.finish(parse_start(day.last), "pending")
        key = f"{m}-0-{c}"
        if (not c and book.log != logs[m]) or book.skipped:
            return None
        record = [*book.record(), book.peaks, book.daily]
        if (json.loads(json.dumps(record, default=int)) != books[key] or
                any(stats[key][k] != v for k, v in json.loads(json.dumps(summary(book), default=int)).items())):
            return None
    return write(name+"verified", counts)


def audit(name=NAME):
    data, logs, books, wins, stats = (read(name+k) for k in
        ("events", "trades", "books", "windows", "summary"))
    actual = {m: checked(logs[m], data, m) for m in MODES[1:]}
    if not all(actual.values()):
        return None
    days = sessions()
    prior = read(COUNT+"crossings")
    for m, group in prior.items():
        for stamp, old in group.items():
            d, t = stamp[:10], actual[m][stamp]
            day, r = days[d], data[d]["events"][stamp]
            bounds = r["new"]["lower"], r["new"]["upper"]
            end = day.q.stamps.index(t["exit"])
            times = crossings(day, r["k"], end-1, t["side"], t["price"], bounds, 0)
            if old != dict(settled=t["pnl"], **{k: day.q.stamps[v-1] if v else None
                                               for k, v in times.items()}):
                return None
    peaks, results = {}, {}
    for m in MODES:
        key = m+"-0-0"
        peaks[m] = timeout_highs(books[key][0], logs[m])
        if peaks[m] is None or len(peaks[m]) != stats[key]["positive_timeouts"]:
            return None
        if m == "base":
            continue
        comp, rule = control(m), m.rsplit("_", 1)[1]
        orders, triggers = actual[m], {}
        for stamp, trade in orders.items():
            d = stamp[:10]
            candidate = data[d]["observed"]["0"].get(stamp, {}).get(rule)
            if candidate and days[d].q.stamps[candidate] == trade["exit"]:
                triggers[stamp] = trade["exit"]
        delta = stats[key]["net"]-stats[comp+"-0-0"]["net"]
        diff = effects(actual[comp], orders, triggers, delta)
        if diff is None:
            return None
        results[m] = dict(actual=len(orders), eligible=sum(len(d["plans"][m]["eligible"]) for d in data.values()),
                          control=comp, delta=delta, triggers=triggers, effects=diff,
                          vs_previous=compare(books, wins, comp, m), vs_base=compare(books, wins, "base", m))
    write(name+"highs", peaks)
    return write(name+"audit", results)


def restore_one(builder=None, name=NAME):
    """Undo one exit instruction and let all later orders, days and accounts evolve."""
    data, bases, books, audit_rows, logs = (read(k) for k in
        (name+"events", "base_recent_plans", name+"books", name+"audit", name+"trades"))
    modes = [m for m in MODES if m not in CONTROLS]
    start = parse_start(PERIOD[2])
    live = {m: checked(logs[m], data, m) for m in modes}
    accounts = {m: {k: CachedBook(start, 20) for k in (None, *audit_rows[m]["triggers"])} for m in modes}
    results = {m: {} for m in modes}
    if builder is None:
        builder = OutsideRoutes()
    for d, day in sessions().items():
        now, base = parse_start(d), prepare(day, bases[d])
        paths = signals(data[d]["events"])
        normal = builder(day, base, paths, ("base", *modes))
        if normal is None:
            return None
        for m in modes:
            caches = {True: {}, False: {}}
            for stamp, book in accounts[m].items():
                reset_if_due(book, now)
                guard = defensive(book, now) or book.finishing
                index = 2 if guard else 0
                if stamp is None or stamp[:10] != d:
                    if not book.step(day, now, normal[1][index][m], caches[guard]):
                        return None
                    continue
                tag = policy(m)
                k = data[d]["events"][stamp]["k"]
                side, width, bounds = paths[tag][k]
                if bounds is None:
                    return None
                one = {**paths[tag], k: (side, width, None)}
                trial = builder(day, base, {tag: one}, ("base", m))
                if trial is None:
                    return None
                book.log = []
                if not book.step(day, now, trial[1][index][m], {}):
                    return None
                fill = next((t for t in book.log if t["entry"] == stamp), None)
                early = live[m][stamp]
                if (not fill or fill["exit"] < early["exit"] or
                        any(fill[t] != early[t] for t in ("price", "side", "stop", "ounces"))
                        or fill["balance"]-fill["pnl"] != early["balance"]-early["pnl"]):
                    return None
                results[m][stamp] = dict(fill=fill, early=early, day=book.daily[d], orders=book.log,
                                         changed=(early["exit"], early["fill"]) != (fill["exit"], fill["fill"]))
                book.log = None
    for m, group in accounts.items():
        for stamp, book in group.items():
            book.finish(parse_start(day.last), "pending")
            if stamp is None:
                full = [*book.record(), book.peaks, book.daily]
                if json.loads(json.dumps(full, default=int)) != books[m+"-0-0"]:
                    return None
                continue
            if book.skipped or sum(book.daily.values()) != sum(t[3] for t in book.accounts):
                return None
            results[m][stamp].update(summary(book), passes=[t[:4] for t in book.accounts
                                                           if t[2] == "target_reached"])
    return write(name+"restored", results)


def summarize(name=NAME):
    audits, restored, stats = (read(name+k) for k in ("audit", "restored", "summary"))
    report = {}
    for m, group in restored.items():
        if set(group) != set(audits[m]["triggers"]):
            return None
        changed = {k: t for k, t in group.items() if t["changed"]}
        if not set(audits[m]["effects"]["earlier"]).issubset(changed):
            return None
        baseline = stats[m+"-0-0"]
        if any(t["passed"] != len(t["passes"]) or (not t["changed"] and
               (t["passed"], t["net"]) != (baseline["passed"], baseline["net"])) for t in group.values()):
            return None
        report[m] = dict(trials=len(group), changed=len(changed),
                         passed=Counter(t["passed"] for t in changed.values()),
                         profitable=sum(t["early"]["pnl"] > 0 for t in changed.values()),
                         better=sum(t["early"]["pnl"] > t["fill"]["pnl"] for t in changed.values()),
                         same=sum(t["early"]["pnl"] == t["fill"]["pnl"] for t in changed.values()),
                         net_better=sum(t["net"] < baseline["net"] for t in changed.values()))
    return write(name+"sensitivity", report)


def progress():
    """Coverage at the first return, with no change to the entry or exit schedule."""
    events, logs = read(NAME+"events"), read(NAME+"trades")
    days = sessions()
    result = {}
    for m, group in read(COUNT+"crossings").items():
        actual = checked(logs[m], events, m)
        sample = {}
        for stamp, old in group.items():
            if not old["back"]:
                continue
            q = days[stamp[:10]].q
            d = actual[stamp]["side"]
            r = events[stamp[:10]]["events"][stamp]
            start, end = q.stamps.index(old["reached"]), q.stamps.index(old["back"])
            price = d*(q.close+(q.spread if d < 0 else 0))
            extreme = int(price[r["i"]:r["k"]-1].max())
            best = int(price[start:end].max())
            sample[stamp] = dict(advanced=bool(best > price[start]), cleared=best > extreme,
                                 armed=old["reached"], back=old["back"])
        result[m] = sample
    return write(NAME+"progress", result)


def run():
    for name, routes in ((NAME, OutsideRoutes), (study.QUEUE, study.ReservedRoutes)):
        if (not validate(name, routes) or not audit(name) or not omissions(name, routes)
                or not restore_one(routes(), name) or not raw_review(SimpleNamespace(NAME=name))
                or not summarize(name)):
            return None
    return progress()


if __name__ == "__main__":
    print(run())
