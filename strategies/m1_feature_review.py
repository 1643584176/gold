"""Reconstruct the actual frozen signal priority, then remove one filter at a time."""
import csv
import json
from collections import Counter, deque
from datetime import date, timedelta

import numpy as np

from .m1_accounts import defensive, limited, reset_if_due
from .m1_baseline import adjust, generate
from .m1_ea_layers import build, single
from .m1_ea_scenarios import context, references, signals as ea_signals
from .m1_ea_sizing import Book, COSTS, NAME
from .m1_execution import rebuild, stop_distance
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import summary
from .m1_market import DATA, get_day, parse_start, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_recover31 import paired
from .m1_setup import History, choices, entries, observation, replace, signals
from .m1_window_ceiling import rolling, opportunity


FILTERS = ("all", "no_calendar", "no_morning", "no_direction", "no_crest",
           "no_center", "no_three", "no_pivot", "no_adjust")
SIZES = ("base100", "base200")
AURA = ("all", "no_London", "no_break", "no_swing", "no_wick")
OUT = "recent_feature_review_"


def higher_bars(days):
    """Cross-check UTC high/low/close references against actual stored minute bars."""
    counts = {}
    for tf, n in (("H1", 13), ("D1", 10)):
        path = DATA/"market"/f"XAUUSD_{tf}_2016_2026.csv"
        with path.open(encoding="utf-8", newline="") as f:
            series = {r["time_utc"][:n]: [round(float(r[k])*100) for k in ("open","high","low","close")]
                      for r in csv.DictReader(f) if r["time_utc"][:10] in days and int(r["tick_volume"]) > 1}
        gaps = []
        count = 0
        for day in days.values():
            q = day.q
            cuts = day.times.searchsorted(np.arange(25)*60) if tf == "H1" else [0, len(day.times)]
            for i, j in zip(cuts, cuts[1:]):
                if i >= j:
                    continue
                key = q.stamps[i][:n]
                if key not in series:
                    gaps.append(key)
                    continue
                if series[key] != [q.op[i], max(q.high[i:j]), min(q.low[i:j]), q.close[j-1]]:
                    return None
                count += 1
        if count != len(series):
            return None
        counts[tf] = dict(matched=count, omitted=gaps)
    return counts


def gates(day, history, counters):
    """Manually derive the two direction overrides and both prior-pivot gates."""
    q, t = day.q, day.times
    ref = observation(day, history)
    k, side, source, _, action = ref
    view = prefix(day, k)
    if observation(view, history) != ref:
        return None
    month = date.fromisoformat(day.date).replace(day=1)
    prev = history.months.get((month-timedelta(days=1)).replace(day=1))
    current = history.months.get(month)
    calendar = bool(side > 0 and source not in ("range", "sparse")
                    and prev and prev[1] < prev[0] and current and current[1] < current[0]
                    and history.daily[-1][2] < history.daily[-3][1])
    morning = 0
    a, b = t[:k].searchsorted([360, 540])
    if t[k] >= 720 and t[k]-t[k-1] == 1 and b-a == 180:
        morning = int(np.sign(2*q.close[k-1]-max(q.high[a:b])-min(q.low[a:b])))
    normal = morning or (-1 if calendar else side)
    if normal != (side if action == "follow" else -side):
        return None
    crest = entries(view, 12, 1, detail=True).get("above_crest")
    if crest is not None and entries(prefix(day, crest), 12, 1, detail=True).get("above_crest") != crest:
        return None
    pivot = choices(view).get("break")
    center = three = False
    if pivot and pivot.side == 1 and pivot.k < k:
        if choices(prefix(day, pivot.k)).get("break") != pivot:
            return None
        j = pivot.pivots[0]
        bottom, top = min(q.low[:j+1]), max(q.high[:j+1])
        width = max(1, top-bottom)
        center = bool(width <= 3*(q.close[j]-bottom) <= 2*width)
        three = bool(2*(history.daily[-1][2]-history.daily[-3][1]) >= stop_distance(q.close[pivot.k-1]))
    counters.update(dict(calendar=int(calendar), morning=int(bool(morning)),
                         calendar_overruled=int(calendar and morning > 0),
                         morning_flips=int(bool(morning) and morning != (-1 if calendar else side)),
                         crest=int(crest is not None), center=int(center), three=int(three),
                         both=int(center and three)))
    result = {}
    for name in FILTERS:
        d = -1 if calendar and name not in ("no_calendar", "no_direction") else side
        if morning and name not in ("no_morning", "no_direction"):
            d = morning
        at = k
        if crest is not None and name != "no_crest":
            at, d = crest, 1
        if name != "no_pivot" and ((center and name != "no_center") or (three and name != "no_three")):
            if pivot.k < at:
                at, d = pivot.k, 1
        result[name] = (at, d)
    return result


def check_votes(day):
    """Rebuild four 30-bar votes and five-bar breaks independently of rolling views."""
    q, t = day.q, day.times
    p, short, control = signals(day)
    k = np.arange(120, day.cutoff)
    anchors = np.array([q.op[k-120]]+[q.close[k-j-1] for j in (90, 60, 30, 0)])
    move = anchors[-1]-anchors[0]
    confirmed = (t[k]-t[k-120] == 120) & (2*abs(move) >= np.minimum(8000, (anchors[-1]+199)//200))
    votes = sum((b-a)*np.sign(move) > 0 for a, b in zip(anchors, anchors[1:]))
    if not (np.array_equal(p[k], np.sign(move)*confirmed*(votes >= 3))
            and np.array_equal(control[k], np.sign(move)*confirmed*(votes == 2))):
        return False
    k = np.arange(6, day.cutoff)
    last = q.close[k-1]
    above = np.logical_and.reduce([last > q.high[k-j] for j in range(2, 7)])
    below = np.logical_and.reduce([last < q.low[k-j] for j in range(2, 7)])
    return np.array_equal(short[k], (above.astype(int)-below)*(t[k]-t[k-6] == 6))


def trend_without(options, exclude):
    """Retain the next eligible module when the priority winner has been removed."""
    result = {}
    for k, candidates in options.items():
        for choice in candidates:
            if choice[0] != exclude:
                result[k] = choice
                break
    return result


def replay():
    days, source = sessions(), read("base_recent_plans")
    idx = read("quote_index")["days"]
    warm = [get_day(d, idx) for d in read("base_recent_scope")["warmup"]]
    regenerated = generate([*warm, *days.values()], start=PERIOD[2])
    if json.loads(json.dumps(regenerated, default=int)) != source:
        return None
    bars = higher_bars({day.date:day for day in [*warm, *days.values()]})
    if not bars:
        return None
    history, counters = History(), Counter()
    for day in warm:
        history.close(date.fromisoformat(day.date), day.q.op[0], day.q.close[-1])
    prior = {name:deque(maxlen=20) for name in FILTERS}
    start = parse_start(PERIOD[2])
    modes = [(f, size) for f in FILTERS for size in SIZES]
    modes += [(f, "trend200") for f in AURA]
    refs = references()
    accounts = {(m, i, c):Book(start+timedelta(days=i), m[1], c, log=i == c == 0)
                for m in modes for i in range(14) for c in COSTS}
    changed, guard = {}, {}

    def plan(day, base, _, choices):
        raw = rebuild(day, source[day.date]["base"])
        early = raw[0] if day.times[raw[0][0]] < 360 else None
        decisions = gates(day, history, counters)
        if not decisions or not check_votes(day) or decisions["all"] != raw[int(early is not None)][:2]:
            print("Feature mismatch", day.date, decisions, flush=True)
            return None
        cache, plans = {}, {}
        for f, slot in decisions.items():
            if slot not in cache:
                trades = replace(day, early, *slot)
                if not trades:
                    return None
                cache[slot] = tuple(t for t in trades if t is not None)
            trades = cache[slot]
            if f != "no_adjust":
                row = adjust(day, trades, prior[f])
                if not row:
                    print("Adjustment mismatch", day.date, f)
                    return None
                trades = prepare(day, row)
            if not trades:
                return None
            if [t[:6] for t in trades] != [t[:6] for t in base]:
                if f == "all":
                    print("Reconstruction mismatch", day.date)
                    return None
                changed.setdefault(f, []).append(day.date)
            full = tuple(single(t, "base") for t in trades)
            reduced = (single(limited(day, trades)[0], "base"),)
            for size in SIZES:
                plans[f, size] = full
                guard[f, size] = reduced
        options, ctx = {}, context(day, refs)
        original = ea_signals(day, ctx, trend_choices=options)["trend"]
        counters["simultaneous"] += sum(len(v) > 1 for v in options.values())
        counters["opposing"] += sum(len({t[1] for t in v}) > 1 for v in options.values())
        for f in AURA:
            chosen = trend_without(options, f.removeprefix("no_"))
            if chosen != original:
                if f == "all":
                    return None
                changed.setdefault(f, []).append(day.date)
            plans[f, "trend200"], guard[f, "trend200"] = build(day, chosen, "trend", ctx[0])
        history.close(date.fromisoformat(day.date), day.q.op[0], day.q.close[-1])
        now = parse_start(day.date)
        for (m, _, _), b in accounts.items():
            if now.date() < b.start.date():
                continue
            reset_if_due(b, now)
            seq = guard[m] if b.finishing or defensive(b, now) else plans[m]
            if not b.step(day, now, seq, {}):
                return None
        return plans

    windows = rolling(((days[d], row) for d, row in source.items()), modes=modes, planner=plan,
                      book_factory=lambda now, m: Book(now, m[1]), regular_plan=lambda *args: guard)
    if not windows:
        return None
    last = parse_start(days[max(days)].last)
    controls = read(NAME+"base_books")
    controls.update(read(NAME+"trend_books"))
    results, ledgers, logs = {}, {}, {}
    for ((f, size), i, c), book in accounts.items():
        book.finish(last, "pending")
        key = f"{f}-{size}-{i}-{c}"
        ledger = [*book.record(), book.peaks, book.daily]
        reference = controls[f"{size}-{i}-{c}"]
        if f == "all" and json.loads(json.dumps(ledger, default=int)) != reference:
            print("Control mismatch", key)
            return None
        if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            return None
        ledgers[key] = ledger
        row = results[key] = dict(summary(book), **paired(reference[-1], book.daily),
            vs_fixed=paired(controls[f"fixed-{i}-{c}"][-1], book.daily),
            violations=sum(a[2].startswith("failed_") and a[2] != "failed_timeout" for a in book.accounts))
        if i == c == 0:
            if sum(t["pnl"] for t in book.log) != row["net"]:
                return None
            logs[key] = book.log
            row["windows"] = opportunity(windows[f, size])[:3]
            print(key, len(changed.get(f, [])), row["passed"], row["ended"], row["net"], flush=True)
    write(OUT+"logs", logs)
    write(OUT+"books", ledgers)
    return write(OUT+"results", dict(bars=bars, counts=counters, changed=changed, stats=results))


if __name__ == "__main__":
    print(replay())
