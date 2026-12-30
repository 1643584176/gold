"""Hindsight-only reachability of the target using a single first-turn exit per day."""
from copy import deepcopy
from datetime import timedelta
from functools import lru_cache

from .m1_account_risk import INITIAL
from .m1_accounts import PathBook, defensive, limited
from .m1_execution import cut
from .m1_hold_value import read
from .m1_idle_swing import SOURCE, prepare
from .m1_market import get_day, parse_start, quote_index, save
from .m1_recover31 import Audit
from .m1_window_ceiling import disjoint


def suffix(bounds):
    """Before a first target check the best complete day bounds all later checks."""
    out = [0]*(len(bounds)+1)
    for n in range(len(bounds)-1, -1, -1):
        out[n] = max(bounds[n]["peak"], bounds[n]["best"]+out[n+1])
    return out


def dates_for(start, days):
    t = parse_start(start)
    last = (t+timedelta(days=13)).date().isoformat()
    # A newly created account after a pass cannot trade again the same day.
    return [date for date in days if start[:10] <= date <= last and
            (date != start[:10] or start[11:16] == "00:00")]


def outcome(start, dates, bounds, market, *, all_days=False):
    """Explore possible decisions by date. Prune only before an unreachable first target."""
    live = [(PathBook(parse_start(start)), [])]
    count = 0
    endpoints, miss = [], None
    for i, date in enumerate(dates):
        now = parse_start(date)
        next_live, wins = [], []
        for book, path in live:
            if not book.finishing and book.risk.balance-INITIAL+bounds[i] < 1000000:
                if miss is None or len(path) < len(miss):
                    miss = path
                continue
            day, base, choices = market(date)
            if book.finishing:
                choices = [(None, base)]
            elif defensive(book, now):
                choices = [(None, limited(day, base))]
            for signal, orders in choices:
                count += 1
                nxt = deepcopy(book)
                if not nxt.step(day, now, orders, {}):
                    print("Invalid path", start, date, signal)
                    return None
                decisions = path+[signal] if signal else path
                if nxt.accounts:
                    wins.append((nxt.accounts[0], decisions))
                else:
                    next_live.append((nxt, decisions))
        if wins:
            best, choices = min(wins, key=lambda x: (len(x[1]), x[0][1]))
            if not all_days:
                return dict(steps=count, pass_record=best, chosen=choices)
            endpoints.append((best[1], choices))
        live = next_live
        if not live:
            break
    if all_days:
        for book, path in live:
            if miss is None or len(path) < len(miss):
                miss = path
        return dict(steps=count, wins=endpoints, miss=miss)
    return dict(steps=count, pass_record=None, chosen=[])


def market_inputs():
    data = read("hold_value")
    days, plans, index = data["days"], read(SOURCE.stem), quote_index()
    cuts = {}
    for r in data["rows"]:
        if r.get("kind") == "changed":
            cuts.setdefault(r["entry"][:10], []).append(r)

    @lru_cache(maxsize=64)
    def market(date):
        day = get_day(date, index)
        base = prepare(day, plans[date])
        choices = [(None, base)]
        for event in cuts.get(date, []):
            n, k = event["index"], event["k"]
            choices.append((event["bar"], (*base[:n], cut(base[n], k))))
        return day, base, choices

    return days, plans, market


def study():
    days, plans, market = market_inputs()
    ref = read(read("hold_exit")["accounts"][:-5])["base-0-0"][0]
    rolling = read("hold_exit_windows")["base"]
    checked = {}
    for group, records in (("timeouts", [r for r in ref if r[2] == "failed_timeout"]),
                           ("windows", rolling)):
        results = {}
        for row in records:
            start = row[0]
            if start not in checked:
                dates = dates_for(start, plans)
                limits = suffix([days[d] for d in dates])
                res = outcome(start, dates, limits, market)
                if res is None:
                    return None
                checked[start] = dict(res, ceiling=limits[0])
            if row[2] == "target_reached" and not checked[start]["pass_record"]:
                print("Lost a known winning path", start)
                return None
            results[start] = checked[start]
        wins = [r["pass_record"] for r in results.values() if r["pass_record"]]
        print(group, len(records), sum(r["ceiling"] >= 1000000 for r in results.values()),
              len(wins), len(disjoint(wins)), sum(r["steps"] for r in results.values()))
        if group == "timeouts":
            missed = results
    return dict(timeouts=missed, windows=results, disjoint=disjoint(wins))


def verify_timeouts(timeouts):
    """Enumerate all paths without upper-bound pruning on the remaining close calls."""
    _, plans, market = market_inputs()
    checks = {}
    for start, row in timeouts.items():
        if row["ceiling"] < 1000000:
            continue
        dates = dates_for(start, plans)
        res = outcome(start, dates, [float("inf")]*len(dates), market, all_days=True)
        if res is None or bool(res["wins"]) != bool(row["pass_record"]):
            return None
        checks[start] = res
    return checks


def chain(first, days, plans, market):
    """Day-level states suffice because a pass blocks the remainder of its quote day."""
    last, graph = max(plans), {}

    @lru_cache(maxsize=None)
    def solve(date, after_pass):
        if date > last:
            return (), ()
        # Any non-midnight start excludes the rest of the day. Verify exact minutes below.
        start = date+("T00:01:00+00:00" if after_pass else "T00:00:00+00:00")
        dates = dates_for(start, plans)
        result = outcome(start, dates, suffix([days[d] for d in dates]), market, all_days=True)
        if result is None:
            return None
        graph[start] = result
        options = []
        if result["miss"] is not None:
            following = (parse_start(date)+timedelta(days=14)).date().isoformat()
            later = solve(following, False)
            if later is None:
                return None
            options.append((later[0], tuple(result["miss"])+later[1]))
        for stamp, signals in result["wins"]:
            new = parse_start(stamp)+timedelta(minutes=1)
            later = solve(new.date().isoformat(), new.date().isoformat() == stamp[:10])
            if later is None:
                return None
            options.append(((stamp,)+later[0], tuple(signals)+later[1]))
        return max(options, key=lambda pair: (len(pair[0]), -len(pair[1])))

    path = solve(first, False)
    if path is None:
        return None
    return dict(graph=graph, wins=path[0], signals=path[1])


def verify_chain(first, result, plans, market):
    """Replay the single hindsight witness at its real timestamps, including defense and micro days."""
    audit = Audit(first)
    decisions = {stamp[:10]: stamp for stamp in result["signals"]}
    for date in plans:
        day, base, choices = market(date)
        seq = dict(choices).get(decisions.get(date))
        if not seq or not audit.step(day, base, seq, None):
            return None
    audit.book.finish(parse_start(day.last), "pending")
    actual = [a[1] for a in audit.book.accounts if a[2] == "target_reached"]
    if actual != list(result["wins"]) or audit.worst > 500000:
        return None
    return dict(accounts=audit.book.accounts, daily=audit.worst, gaps=audit.gaps,
                crossings=audit.crossings, micro=audit.book.micro)


def chronological():
    days, plans, market = market_inputs()
    first = "2020-01-01"
    result = chain(first, days, plans, market)
    if not result:
        return None
    print("Best possible with hindsight", result["wins"], result["signals"], flush=True)
    check = verify_chain(first, result, plans, market)
    if check:
        return dict(result, check=check)
    print("Unverified path")


if __name__ == "__main__":
    result = study()
    if result:
        checks = verify_timeouts(result["timeouts"])
        if checks is None:
            print("Unpruned path mismatch")
        else:
            print(save("hold_reachable", result))
            print(save("hold_no_pruning", checks))
            history = chronological()
            if history:
                print(save("hold_chain", history))
