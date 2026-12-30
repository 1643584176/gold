"""Historical attribution only. Swap frozen daily plans, then replay all account rules."""
import json
from itertools import product
from typing import NamedTuple

from .m1_accounts import DAILY, TARGET, PathBook, defensive, limited, reset_if_due
from .m1_deep_entry import MODES, planner
from .m1_execution import cut, net
from .m1_idle_swing import prepare, sessions
from .m1_market import ROOT, parse_start, save
from .m1_recover31 import Audit


class State(NamedTuple):
    start: str
    opening: int
    days: int
    policy: str
    pnl: int
    fills: int
    result: str
    target: str


def choice(kind, change, date):
    if kind == "restore":
        return "base" if date == change else "deep"
    if kind == "inject":
        return "deep" if date == change else "base"
    if kind == "prefix":
        return "deep" if date <= change else "base"
    return kind


def step(book, day, now, mode, plans, cache):
    reset_if_due(book, now)
    start, opening = book.start.isoformat(), book.risk.balance
    days, trades = len(book.opened), book.risk.trades
    policy = "guard" if defensive(book, now) else "micro" if book.finishing else "normal"
    seq = plans[{"guard": "guard", "micro": "base", "normal": mode}[policy]]
    key = tuple(id(t) for t in seq)
    passed, early = len(book.accounts), len(book.early)
    if not book.step(day, now, seq, cache.setdefault(key, {})):
        return None
    result, stamp, count = "", "", book.risk.trades
    if len(book.accounts) > passed:
        result, stamp, count = "pass", book.accounts[-1][1], book.accounts[-1][7]
    elif len(book.early) > early:
        result, stamp = "early", book.early[-1][1]
    return State(start, opening, days, policy, book.daily.get(day.date, 0),
                 count-trades, result, stamp)


def difference(before, after, date=None):
    """Compare in chronological order. Cash includes the unfinished account."""
    records = {}
    first_state = first_start = first_policy = first_cash = None
    direct = total = passes = guards = micros = 0
    for d, a in before.items():
        b = after[d]
        if a == b and d != date:
            continue
        if a != b and not first_state:
            first_state = d
        if a.start != b.start and not first_start:
            first_start = d
        if a.policy != b.policy and not first_policy:
            first_policy = d
        delta = b.pnl-a.pnl
        total += delta
        if d == date:
            direct = delta
        elif delta and not first_cash:
            first_cash = d
        passes += (b.result == "pass")-(a.result == "pass")
        guards += (b.policy == "guard")-(a.policy == "guard")
        micros += (b.policy == "micro")-(a.policy == "micro")
        if (delta or d in (date, first_state, first_start) or a.policy != b.policy
                or a.target != b.target or a.result != b.result or a.fills != b.fills):
            records[d] = [a._asdict(), b._asdict()]
    return dict(first_state=first_state, first_start=first_start, first_policy=first_policy,
                first_other_cash=first_cash, direct=direct, later=total-direct, net=total,
                passes=passes, guards=guards, micros=micros, records=records)


def read(filename):
    return json.loads((ROOT/filename).read_text(encoding="utf-8"))


def ledger(book):
    return json.loads(json.dumps([*book.record(), book.peaks, book.daily], default=int))


def target_check(day, plan, balance):
    """Only inspect eligible closes up to the first target signal, before next-open slippage."""
    best = None
    for trade in plan:
        k, marks = trade[0], trade[7]
        for i, mark in enumerate(marks, k):
            value = balance+int(mark)
            if best is None or value > best["balance"]:
                best = dict(close=day.q.stamps[i], balance=value, remaining=TARGET-value)
            if value >= TARGET:
                best.update(exit=day.q.stamps[i+1], settled=balance+net(cut(trade, i+1)))
                return best
        balance += net(trade)
    return best


def combinations(out, variants, events, prior):
    """Recheck interacting days without the shared cache, under both backgrounds."""
    dates = [d for d, r in out["restore"].items() if r["passes"]]
    if not 1 <= len(dates) <= 4:
        print("Skip exhaustive subsets for", len(dates), "days")
        return {}
    audits = {(mode, mask): Audit("2020-01-01") for mode in MODES
              for mask in product((0, 1), repeat=len(dates))}
    marks = {key: {} for key in audits}
    last = None
    for day, row in sessions():
        last, base = day.last, prepare(day, row)
        event = events.get(day.date, {})
        plans = variants(day, base, {}, MODES) if event else dict.fromkeys(MODES, base)
        if not plans:
            return None
        for (mode, mask), audit in audits.items():
            use = MODES[mask[dates.index(day.date)]] if day.date in dates else mode
            check = None
            if day.date in dates:
                book, now = audit.book, parse_start(day.date)
                reset_if_due(book, now)
                if not book.finishing and not defensive(book, now):
                    opening = book.risk.balance
                    check = target_check(day, plans[use], opening)
                    marks[mode, mask][day.date] = check
            if not audit.step(day, base, plans[use], event.get("entry")):
                return None
            if check and "settled" in check and check["settled"] != opening+book.daily[day.date]:
                return None
    if not last:
        return None
    results = []
    for (mode, mask), audit in audits.items():
        book = audit.book
        book.finish(parse_start(last), "pending")
        reference = prior[mode+"-0-0"]
        changed = [d for d, bit in zip(dates, mask) if MODES[bit] != mode]
        if not changed and ledger(book) != reference:
            return None
        if len(changed) == 1:
            diff = out["inject" if mode == "base" else "restore"][changed[0]]
            cash = {d: b["pnl"]-a["pnl"] for d, (a, b) in diff["records"].items()}
            if book.daily != {d: v+cash.get(d, 0) for d, v in reference[-1].items()}:
                return None
        if audit.worst > DAILY or sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            return None
        results.append(dict(background=mode, mask=mask, net=sum(book.daily.values()),
                            target_checks=marks[mode, mask],
                            passes=[a[1] for a in book.accounts if a[2] == "target_reached"],
                            early=book.early, micro=len(book.micro), gaps=audit.gaps,
                            daily=audit.worst, crossings=audit.crossings,
                            fills={d: audit.fills.get(d) for d in dates}))
    return dict(dates=dates, results=results)


def main():
    frozen = read("deep_entry.json")
    events, prior = frozen["events"], read(frozen["accounts"])
    dates = sorted(d for d, e in events.items() if "entry" in e)
    variants = planner({r["date"]: r["original"] for r in read("retrace_scale.json")["calendar"]})
    kinds = ("inject", "restore", "prefix")
    keys = [("base", None), ("deep", None), *((k, d) for k in kinds for d in dates)]
    books = {k: PathBook(parse_start("2020-01-01")) for k in keys}
    traces = {k: {} for k in keys}
    last = None
    for day, row in sessions():
        now, last, info, cache = parse_start(day.date), day.last, {}, {}
        base = prepare(day, row)
        plans = base and variants(day, base, info, MODES)
        if not plans:
            print("Invalid plan", day.date)
            return
        if info:
            info["pnl"] = {m: sum(map(net, plans[m])) for m in MODES}
            info["count"] = {m: len(plans[m]) for m in MODES}
        if info != events.get(day.date, {}):
            print("Changed event", day.date)
            return
        plans["guard"] = limited(day, base)
        for key, book in books.items():
            if book.start.date() > now.date():
                print("Unexpected session order", day.date, key)
                return
            state = step(book, day, now, choice(*key, day.date), plans, cache)
            if state is None:
                print("Execution mismatch", day.date, key)
                return
            traces[key][day.date] = state
    if not last or not dates or not events.keys() <= traces["base", None].keys():
        print("Missing sessions or interventions")
        return
    for key, book in books.items():
        book.finish(parse_start(last), "pending")
        if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            print("Cash mismatch", key)
            return
    for key, mode in [(("base", None), "base"), (("deep", None), "deep"),
                      (("prefix", dates[-1]), "deep")]:
        if ledger(books[key]) != prior[mode+"-0-0"]:
            print("Frozen book mismatch", key)
            return
    base, deep = traces["base", None], traces["deep", None]
    out = dict(overall=difference(base, deep), sessions=len(base), books=len(books))
    previous = base
    for kind in kinds:
        out[kind] = {}
        for d in dates:
            parent = {"inject": base, "restore": deep, "prefix": previous}[kind]
            trace = traces[kind, d]
            diff = difference(parent, trace, d)
            if diff["first_state"] and diff["first_state"] < d:
                print("Pre-intervention mismatch", kind, d)
                return
            out[kind][d] = diff
            if kind == "prefix":
                previous = trace
    for field in ("net", "passes", "guards", "micros"):
        if sum(x[field] for x in out["prefix"].values()) != out["overall"][field]:
            print("Prefix mismatch", field)
            return
    out["subsets"] = combinations(out, variants, events, prior)
    if out["subsets"] is None:
        print("Subset audit failed")
        return
    print(save("deep_path", out))


if __name__ == "__main__":
    main()
