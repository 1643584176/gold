"""First-target capacity of completed, hindsight-selected price legs. No strategy."""
from collections import defaultdict
from itertools import combinations

from .m1_accounts import limited
from .m1_execution import order, cut, net, valid
from .m1_hold_reachable import dates_for, outcome, suffix
from .m1_hold_value import read, potential
from .m1_idle_swing import SOURCE, prepare
from .m1_market import get_day, quote_index, save


def budget(required, optional):
    """Nonoverlapping fills. A missed optional trade costs nothing in this optimistic test."""
    cash = peak = 0
    items = [(t, False) for t in required]+[(t, True) for t in optional]
    end = -1
    for trade, skip in sorted(items, key=lambda item: item[0][0]):
        if trade[0] <= end:
            return None
        end = trade[4]
        amount = net(trade)
        peak = max(peak, cash+int(trade[7].max(initial=0)), cash+amount)
        cash += max(amount, 0) if skip else amount
    return dict(best=cash, peak=peak)


def check_uncovered(result, plans, index):
    """Test all subsets of nonconflicting winners, only where the loose bound permits it."""
    available, cache = defaultdict(list), {}
    for r in result["legs"]:
        if r["group"] == "free" and r["reason"] == "target":
            available[r["entry"][:10]].append(r)

    def market(date):
        if date not in cache:
            day = get_day(date, index)
            base = prepare(day, plans[date])
            stamps = {s: j for j, s in enumerate(day.q.stamps)}
            free = [cut(order(day, stamps[r["entry"]], r["side"]), stamps[r["exit"]])
                    for r in available[date]]
            choices = []
            for size in range(len(free)+1):
                for subset in combinations(free, size):
                    sequence = tuple(sorted((*base, *subset), key=lambda t: t[0]))
                    signals = [day.q.stamps[t[0]] for t in subset]
                    choices.append((signals or None, sequence))
            cache[date] = day, base, choices
        return cache[date]

    checks = {}
    for r in result["timeout"]:
        if r["plus"] >= 1000000:
            start = r["start"]
            dates = dates_for(start, plans)
            bounds = suffix([result["days"][date]["plus"] for date in dates])
            checks[start] = outcome(start, dates, bounds, market)
    return checks


def study():
    plans, index, groups = read(SOURCE.stem), quote_index(), defaultdict(list)
    for r in read("swing_coverage")["rows"]:
        if r["end"] == "target":
            groups[r["entry"][:10]].append(r)
    days, outcomes = {}, []
    for date, ref in plans.items():
        if date not in groups:
            continue
        day = get_day(date, index)
        base = prepare(day, ref)
        pos = {s: i for i, s in enumerate(day.q.stamps)}
        free, all_legs = [], []
        for r in groups[date]:
            k, z = pos[r["entry"]], pos[r["exit"]]
            tr = order(day, k, r["side"])
            if not valid(tr):
                outcomes.append(dict(r, reason="invalid", net=0))
                continue
            reason = "stop" if tr[4] < z else "target"
            if reason == "target":
                tr = cut(tr, z)
            outcomes.append(dict(r, reason=reason, net=net(tr)))
            all_legs.append(tr)
            if r["group"] == "free":
                free.append(tr)
        plus, alone = budget(base, free), budget((), all_legs)
        if not plus or not alone:
            print("Overlapping price legs", date)
            return None
        guard = potential(limited(day, base))
        days[date] = dict(alone=alone, plus=dict(best=max(plus["best"], guard[0]),
                                                peak=max(plus["peak"], guard[1])))
    for date, daily in read("hold_value")["days"].items():
        if date < "2020" or date in days:
            continue
        gain, peak = map(max, zip(daily["normal"], daily["guard"]))
        days[date] = dict(alone=dict(best=0, peak=0), plus=dict(best=gain, peak=peak))
    result = dict(legs=outcomes, days=days)
    original = read(read("hold_exit")["accounts"][:-5])["base-0-0"][0]
    for name, accounts in (("timeout", [t for t in original if t[2] == "failed_timeout"]),
                           ("rolling", read("hold_exit_windows")["base"])):
        totals = []
        for acct in accounts:
            first = acct[0]
            available = dates_for(first, plans)
            values = {k: suffix([days[d][k] for d in available])[0] for k in ("alone", "plus")}
            totals.append(dict(start=first, status=acct[2], **values))
        result[name] = totals
    result["checks"] = check_uncovered(result, plans, index)
    return result


if __name__ == "__main__":
    data = study()
    if data:
        print(save("hold_space", data))
