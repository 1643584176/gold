"""Rebuild breaks, inspect matched returns, and audit actual continuous account paths."""
from collections import Counter, defaultdict
import json

from .m1_accounts import Trace, defensive, reset_if_due
from .m1_approach_review import rebuild
from .m1_bollinger_replay import CachedBook
from .m1_day_profit_review import verify as verify_fill
from .m1_excursion_review import omit
from .m1_execution import costlier
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_layer_ascent import compare
from .m1_layer_departure import policy
from .m1_lot_size import SizeBook, summary
from .m1_market import get_day, parse_start
from . import m1_outside_profile as profile
from .m1_outside_profile import CONTROLS, COSTS, GROUPS, NAME, PERIOD
from .m1_profit_zone import Density, Routes
from .m1_profit_zone_review import effects, verify
from .m1_recent_quotes import sessions
from .m1_reentry_gate_review import timeout_highs
from .m1_shift_timing import checked


def independent_band(prices, width):
    """Incrementally reconstruct all tied endpoints without sorting at the return."""
    d = Density(width)
    edge = None
    for p in prices:
        edge = d.add(int(p))
    if edge is not None:
        return dict(lower=edge, upper=d.right+width, width=width, count=d.count)
    return None


def omissions(study=profile):
    source = read(study.SOURCE+"events")

    def recover(day, expected):
        events = source[day.date]["events"]
        if rebuild(day, events) is None:
            return None
        rows = study.classify(day, events)
        if rows is None or rows != expected:
            return None
        for row in rows.values():
            if row["state"] == "direct":
                continue
            outside = day.q.close[row["i"]:row["k"]-1]
            if independent_band(outside, row["width"]) != row["new"]:
                return None
            if "history" in row:
                i = row["i"]
                old = independent_band(day.q.close[i-row["history"]:i], row["width"])
                if old is None or old["count"] != row["before"]:
                    return None
                if "size" in row:
                    n, end = row["size"], row["k"]-1
                    if (independent_band(day.q.close[i-n:i], row["width"]) != row["prior"]
                            or independent_band(day.q.close[end-n:end], row["width"]) != row["outside"]):
                        return None
        return study.signals(rows)

    if not omit(study.NAME, study.MODES, recover, build_routes=Routes()):
        return None
    previous = read(study.SOURCE+"omissions")
    outcomes = read(study.NAME+"omissions")
    if any(previous[m] != outcomes[m] for m in CONTROLS[1:]):
        return None
    return write(study.NAME+"review", {m: dict(passes=Counter(t["passed"] for t in v.values()),
                                         lowest=min(t["net"] for t in v.values()),
                                         highest=max(t["net"] for t in v.values()))
                                 for m, v in outcomes.items()})


def race(day, row):
    """Descriptive only. Count which close moves one basic width from the return first."""
    for j in range(row["k"], day.cutoff-1):
        if day.times[j+1]-day.times[j] != 1:
            return "gap"
        move = row["side"]*(int(day.q.close[j])-row["price"])
        if abs(move) >= row["width"]:
            return "follow" if move > 0 else "reverse"
    return "cutoff"


def matched(rows, results, *, exact=False, labels=GROUPS):
    """Give each side of a shared cell the mass of the smaller group, without resampling."""
    cells = defaultdict(lambda: defaultdict(Counter))
    for stamp, r in rows.items():
        state = r["state"]
        if state not in labels:
            continue
        bins = 8 if exact else 4
        duration = r["duration"] if exact else int(r["duration"]).bit_length()
        key = (stamp[:4], r["side"], duration, bins*r["excess"]//r["width"],
               bins*r["depth"]//r["span"])
        if "history" in r:
            age = r["history"] if exact else int(r["history"]).bit_length()
            key += (age,)
        cells[key][state][results[stamp]] += 1
    totals = {}
    for (year, *_), groups in cells.items():
        if len(groups) != len(labels):
            continue
        weight = min(sum(g.values()) for g in groups.values())
        for tag in ("all", year):
            item = totals.setdefault(tag, dict(cells=0, weight=0, counts=Counter(),
                                               outcomes={g: Counter() for g in labels}))
            item["cells"] += 1
            item["weight"] += weight
            for state, counts in groups.items():
                item["counts"][state] += sum(counts.values())
                for outcome, n in counts.items():
                    item["outcomes"][state][outcome] += weight*n/sum(counts.values())
    return totals


def validate(study=profile):
    data, logs, books, stats = (read(study.NAME+k) for k in ("events", "trades", "books", "summary"))
    bases = read("base_recent_plans")
    start = parse_start(PERIOD[2])
    accounts = {(m, c): SizeBook(start, 20, c, log=True) for m in study.MODES for c in COSTS}
    builder = Routes(COSTS)
    decisions = 0
    rows, results = {}, {}
    for d, day in sessions().items():
        info = data[d]
        tested = verify(day, info)
        if tested is None:
            return None
        decisions += tested
        rows.update(info["events"])
        for stamp, row in info["events"].items():
            if row["state"] in study.GROUPS:
                results[stamp] = race(day, row)
        plan = builder(day, prepare(day, bases[d]), study.signals(info["events"]), study.MODES)
        if (plan is None or plan[0] != info["plans"] or builder.evidence() != info["protection"]):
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
    raw = {g: Counter(v for k, v in results.items() if rows[k]["state"] == g) for g in study.GROUPS}
    return write(study.NAME+"paths", dict(triggers=decisions, raw=raw, races=results,
                                     matched=matched(rows, results, labels=study.GROUPS),
                                     exact=matched(rows, results, labels=study.GROUPS, exact=True)))


def control(m):
    return "solo_weave_apart" if m.startswith("solo_") else "weave_apart"


def observed_marks(day, trade, row):
    """Trace available liquidation closes while actually held. No hypothetical fills."""
    q, side = day.q, trade["side"]
    k, end = row["k"], q.stamps.index(trade["exit"])
    first = peak = at = None
    for j in range(k, end):
        if day.times[j+1]-day.times[j] != 1:
            continue
        close = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
        mark = side*(close-trade["price"])-30
        if peak is None or mark > peak:
            peak, at = mark, q.stamps[j]
        if first is None and mark >= row["width"]:
            first = q.stamps[j]
    return dict(first=first, best_at=at, best=None if peak is None else peak*trade["ounces"],
                pnl=trade["pnl"], state=row["state"])


def audit(study=profile):
    data, logs, books, wins, stats = (read(study.NAME+k) for k in
        ("events", "trades", "books", "windows", "summary"))
    actual = {m: checked(logs[m], data, m) for m in study.MODES[1:]}
    if not all(actual.values()):
        return None
    results, peaks = {}, {}
    rows = {k: r for day in data.values() for k, r in day["events"].items()}
    for m in study.MODES:
        key = m+"-0-0"
        peaks[m] = timeout_highs(books[key][0], logs[m])
        if peaks[m] is None or len(peaks[m]) != stats[key]["positive_timeouts"]:
            return None
        if m == "base":
            continue
        orders, comp = actual[m], control(m)
        skipped = study.RULES[policy(m)]
        diff = stats[key]["net"]-stats[comp+"-0-0"]["net"]
        change = effects(actual[comp], orders, {}, diff)
        if change is None or any(rows[k]["state"] == skipped for k in orders):
            return None
        direct = {k: v for k, v in change["lost"].items() if rows[k]["state"] == skipped}
        results[m] = dict(actual=len(orders), eligible=sum(len(d["plans"][m]["eligible"]) for d in data.values()),
                          control=comp, delta=diff, direct=direct, effects=change,
                          by_state=Counter(rows[k]["state"] for k in orders),
                          vs_previous=compare(books, wins, comp, m), vs_base=compare(books, wins, "base", m))
    originals = {r["opens"]["weave"]: r for t in read(study.SOURCE+"events").values()
                 for r in t["events"].values() if "weave" in r}
    if rows.keys() != originals.keys():
        return None
    days = sessions()
    marks = {m: {k: observed_marks(days[k[:10]], t, rows[k]) for k, t in actual[m].items()
                 if rows[k]["state"] in study.GROUPS} for m in CONTROLS[1:]}
    write(study.NAME+"marks", marks)
    if study is profile:
        write(study.NAME+"support", support(rows, originals, actual))
    write(study.NAME+"highs", peaks)
    return write(study.NAME+"audit", results)


def support(rows, originals, actual):
    """Coverage for the next question. Do not use these counts to select an order."""
    result = {k: {g: Counter() for g in GROUPS} for k in ("signals", *CONTROLS[1:])}
    for stamp, r in rows.items():
        group = r["state"]
        if group not in GROUPS:
            continue
        before = originals[stamp]["band"]["count"]
        after = r["new"]["count"]
        key = "more" if after > before else "less" if after < before else "equal"
        result["signals"][group][key] += 1
        for m in CONTROLS[1:]:
            if stamp in actual[m]:
                result[m][group][key] += 1
    return result


def restore_one(study=profile):
    """Reinstate each filtered, formerly filled signal on its own. It can still be occupied."""
    data, bases, books, audit_rows = (read(k) for k in
        (study.NAME+"events", "base_recent_plans", study.NAME+"books", study.NAME+"audit"))
    modes = [m for m in study.MODES if m not in CONTROLS]
    start = parse_start(PERIOD[2])
    accounts = {m: {k: CachedBook(start, 20) for k in (None, *audit_rows[m]["direct"])} for m in modes}
    results = {m: {} for m in modes}
    builder = Routes()
    for d, day in sessions().items():
        now, base = parse_start(d), prepare(day, bases[d])
        paths = study.signals(data[d]["events"])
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
                if k in paths[tag] or k not in paths["weave_apart"]:
                    return None
                one = {**paths[tag], k: paths["weave_apart"][k]}
                trial = builder(day, base, {tag: one}, ("base", m))
                if trial is None:
                    return None
                book.log = []
                if not book.step(day, now, trial[1][index][m], {}):
                    return None
                active = m.startswith("solo_") or (not guard and stamp in trial[0][m]["added"])
                fill = next((t for t in book.log if t["entry"] == stamp and active), None)
                results[m][stamp] = dict(fill=fill, day=book.daily[d], orders=book.log)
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
            account = next((t for t in book.accounts if t[0] <= stamp <= t[1]), None)
            passes = [t[:4] for t in book.accounts if t[2] == "target_reached"]
            results[m][stamp].update(summary(book), account=account, passes=passes)
    return write(study.NAME+"restored", results)


def raw_review(study=profile):
    """Reprice main accounts and check Prague equity minute by minute using the CSV."""
    logs, books, stats = (read(study.NAME+k) for k in ("trades", "books", "summary"))
    idx = read("quote_index")["days"]
    dates, traces = defaultdict(list), defaultdict(list)
    for m, fills in logs.items():
        pos = 0
        for account, count in zip(*books[m+"-0-0"][:2], strict=True):
            trace = Trace(account)
            traces[m].append((trace, count))
            for t in fills[pos:pos+account[7]]:
                dates[t["entry"][:10]].append((m, trace, t))
            pos += account[7]
        if pos != len(fills):
            return None
    for date, entries in sorted(dates.items()):
        day = get_day(date, idx)
        loc = {v: j for j, v in enumerate(day.q.stamps)}
        for m, trace, t in entries:
            if (not verify_fill(day, t, loc, trace.balance, None, m)
                    or not trace.add(day, loc, t)):
                return None
    totals = {}
    for m, group in traces.items():
        accounts = []
        for trace, count in group:
            row = trace.result()
            if row is None or len(row["days"]) != count:
                return None
            accounts.append(row)
        totals[m] = dict(daily=max(t["daily"] for t in accounts), gaps=sum(len(t["gaps"]) for t in accounts),
                         drawdown=max(t["dd"] for t in accounts), minimum=min(t["minimum"] for t in accounts))
        if any(stats[m+"-0-0"][k] != v for k, v in totals[m].items()):
            return None
        totals[m]["trades"] = len(logs[m])
    return write(study.NAME+"raw", totals)


def run():
    if not validate() or not audit() or not omissions() or not restore_one() or not raw_review():
        return None
    return NAME


if __name__ == "__main__":
    print(run())
