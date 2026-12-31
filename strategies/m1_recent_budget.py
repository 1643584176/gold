"""Fixed timeout dates, same number of trades available per day or per account."""
from collections import Counter

from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import TARGET, capacity
from .m1_recent import PERIOD
from .m1_vbt_levels import signatures


def allocation(curves, budget, minimum=4):
    """Maximize net under an account-wide trade cap with distinct opening dates.

    Each positive allowance buys the best nonempty path using at most that many
    trades. A zero-profit day does not create a fictitious qualifying session.
    """
    # (used allowance, qualifying sessions capped at minimum) -> (net, allocation).
    dp = {(0, 0): (0, ())}
    for curve in curves:
        fresh = {}
        for (used, days), (bank, history) in dp.items():
            for n in range(min(len(curve), budget-used+1)):
                if n and curve[n] <= 0:
                    continue
                key = (used+n, min(minimum, days+int(n > 0)))
                value = bank+curve[n]
                if key not in fresh or value > fresh[key][0]:
                    fresh[key] = value, history+(n,)
        dp = fresh
    attainable = {n: v for (n, count), v in dp.items() if count == minimum}
    if not attainable:
        return None
    best = max(attainable, key=lambda n: (attainable[n][0], -n))
    least = min((n for n, (p, _) in attainable.items() if p >= TARGET), default=None)
    return dict(best=attainable[best][0], steps=attainable[best][1], minimum=least,
                witness=attainable[least][1] if least is not None else None)


def run():
    study, cap, idx = read("recent_replacement"), read("recent_capacity"), read("quote_index")
    if (idx["files"] != signatures(FILES) or tuple(study["period"]) != PERIOD
            or tuple(cap["period"]) != PERIOD):
        return None
    results, daily, tally = [], {}, Counter()
    for a in study["accounts"]:
        dates = a["dates"]
        limits = [len(study["days"][d]["trades"]) for d in dates]
        budget = sum(limits)
        ceiling = max(budget, 3*len(dates))
        fixed = 0
        for d, n in zip(dates, limits, strict=True):
            day = get_day(d, idx["days"])
            k = day.cutoff
            row = capacity(day.q.op[1:k+1], day.q.spread[:k], limits=range(1, ceiling+1))
            if (row["unlimited"] != cap["days"][d]["open_0"] or not n
                    or row[str(n)] != cap["days"][d][str(n)] or row["1"] <= 0):
                return None
            daily[d] = [0]+[row[str(i)] for i in range(1, ceiling+1)]
            fixed += row[str(n)]
        free = allocation([daily[d] for d in dates], budget)
        if (not free or free["best"] < fixed or sum(free["steps"]) > budget
                or sum(daily[d][n] for d, n in zip(dates, free["steps"], strict=True)) != free["best"]):
            return None
        group = ("fixed" if fixed >= TARGET else
                 "reallocated" if free["best"] >= TARGET else "short")
        # Check how many trades even ideal timing would need in the remaining cases.
        extended = allocation([daily[d] for d in dates], ceiling) if group == "short" else free
        if not extended or extended["minimum"] is None:
            print("Increase search range", a["start"])
            return None
        tally[group] += 1
        results.append(dict(start=a["start"], dates=dates, budget=budget, limits=limits,
                            fixed=fixed, reallocated=free, group=group,
                            required=extended["minimum"], witness=extended["witness"],
                            one_change=a["limits"]["all"]["best"]))
    print(tally)
    return write("recent_budget", dict(period=PERIOD, accounts=results, curves=daily))


if __name__ == "__main__":
    print(run())
