"""Hindsight only: preserve the daily side order, then allow a bounded number of flips."""
from collections import Counter
from time import perf_counter

import numpy as np

from .m1_fixed_clock import read, write
from .m1_recent_replacement import pick
from .m1_pass_capacity import TARGET
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def advance(bank, entry, exit_price, separate, start=0):
    """One fill after a prior settled balance. Strictly later exit even for a flip."""
    cash = np.r_[0, bank[:-1]] if separate else bank
    value = np.maximum.accumulate(cash[start:-1]-entry[start:-1])+exit_price[start+1:]
    out = np.zeros_like(bank)
    out[start+1:] = value
    return np.maximum.accumulate(out)


def optimize(buy, sell, sides, separate, starts=None):
    """A row per original slot. Column b permits at most b sign changes so far."""
    legs = {1: (buy, sell), -1: (-sell, -buy)}
    rows = [[np.zeros_like(buy)]]
    for pos, side in enumerate(sides):
        start = starts[pos] if starts is not None else 0
        prev, current = rows[-1], []
        for limit in range(len(prev)+1):
            carry = prev[min(limit, len(prev)-1)]
            value = np.maximum(carry, advance(carry, *legs[side], separate, start))
            if limit:
                value = np.maximum(value, advance(prev[limit-1], *legs[-side], separate, start))
            current.append(value)
        rows.append(current)
    return rows


def trace(rows, buy, sell, sides, limit, separate, starts=None):
    """Recover an optimal sequence of (original slot, side, entry, exit, cents)."""
    end, path = len(buy)-1, []
    for n in range(len(sides)-1, -1, -1):
        if end < 1:
            break
        best = rows[n+1][limit][end]
        if best == rows[n][min(n, limit)][end]:
            limit = min(n, limit)
            continue
        j = int(rows[n+1][limit].searchsorted(best))
        start = starts[n] if starts is not None else 0
        for flip in range(min(limit, 1)+1):
            cost = min(n, limit-flip)
            previous = rows[n][cost]
            sign = sides[n] if not flip else -sides[n]
            entry, out = (buy, sell) if sign > 0 else (-sell, -buy)
            cash = np.r_[0, previous[:-1]] if separate else previous
            i = start+int(np.argmax(cash[start:j]-entry[start:j]))
            if cash[i]+out[j]-entry[i] == best:
                path.append((n, sign, i+1, j+1, int(out[j]-entry[i])*20))
                limit, end = cost, i-int(separate)
                break
        else:
            return None
    return path[::-1]


def analyze(day, sides, separate, starts=None):
    k, q = day.cutoff, day.q
    buy = q.op[1:k+1]+q.spread[:k]+20
    sell = q.op[1:k+1]-20
    rows = optimize(buy, sell, sides, separate, starts)
    result = []
    for budget, value in enumerate(rows[-1]):
        path = trace(rows, buy, sell, sides, budget, separate, starts)
        best = int(value[-1])*20
        if (path is None or sum(p[4] for p in path) != best
                or sum(sides[p[0]] != p[1] for p in path) > budget
                or (starts is not None and any(i <= starts[n] for n, _, i, _, _ in path))
                or any(a[3]+int(separate) > b[2] for a, b in zip(path, path[1:]))):
            return None
        trades = [dict(slot=n, side=side, entry=q.stamps[i], exit=q.stamps[j], pnl=pnl,
                       gap=bool(day.times[j]-day.times[i-1] != j-i+1))
                  for n, side, i, j, pnl in path]
        result.append(dict(net=best, trades=trades))
    return result


def combine(curves, target=TARGET):
    """Maximum across all days for each account-wide allowance, not a daily reset."""
    dp = [(0, [])]
    for curve in curves:
        new = [(-1, []) for _ in range(len(dp)+len(curve)-1)]
        for used, (net, plan) in enumerate(dp):
            for n, extra in enumerate(curve):
                if net+extra > new[used+n][0]:
                    new[used+n] = net+extra, plan+[n]
        dp = new
    need = next((n for n, (p, _) in enumerate(dp) if p >= target), None)
    return dict(same=dp[0][0], one=dp[min(1, len(dp)-1)][0], any=dp[-1][0],
                needed=need, plan=dp[need][1] if need is not None else None,
                curve=[p for p, _ in dp])


def inside(day, trades):
    """Both endpoints must fall within the corresponding original trade's lifetime."""
    loc = {stamp: i for i, stamp in enumerate(day.q.stamps)}
    amounts, paths = [], []
    for n, tr in enumerate(trades):
        i, j = loc[tr["entry"]], loc[tr["exit"]]
        pair = [pick(day, i, j, s) for s in (tr["side"], -tr["side"])]
        amounts.append([max(0, x["net"]) if x else 0 for x in pair])
        paths.append(pair)
    dp = [(0, [])]
    for same, reverse in amounts:
        opts = [(net+same, path+[0]) for net, path in dp]
        opts.append(opts[-1])
        for k, (net, path) in enumerate(dp):
            if net+reverse > opts[k+1][0]:
                opts[k+1] = net+reverse, path+[1]
        dp = opts
    return [dict(net=net, trades=[dict(slot=i, side=x["side"], entry=x["entry"], exit=x["exit"],
                                       pnl=x["net"], gap=x["gap"])
                                  for i, b in enumerate(choices)
                                  if (x := paths[i][b]) and x["net"] > 0])
            for net, choices in dp]


def run():
    t = perf_counter()
    days = sessions()
    budget, study = read("recent_budget"), read("recent_replacement")
    if not days or any(tuple(x["period"]) != PERIOD for x in (budget, study)):
        return None
    live = [tr for tr in read("base_recent_trades") if tr["entry"][:10] in study["days"]]
    if live != [tr for d in sorted(study["days"]) for tr in study["days"][d]["trades"]]:
        return None
    t1 = perf_counter()
    details, accounts = {}, []
    for a, source in zip(budget["accounts"], study["accounts"], strict=True):
        if a["start"] != source["start"] or a["dates"] != source["dates"]:
            return None
        row = dict(start=a["start"], dates=a["dates"], actual=source["net"])
        for d, count in zip(a["dates"], a["limits"], strict=True):
            ts = study["days"][d]["trades"]
            sides = [tr["side"] for tr in ts]
            if d in details or count != len(ts) or not all(tr["ounces"] == 20 for tr in ts):
                return None
            options = {label: analyze(days[d], sides, separate)
                       for label, separate in (("shared", False), ("next", True))}
            starts = [days[d].q.stamps.index(tr["entry"])-1 for tr in ts]
            options["released"] = analyze(days[d], sides, True, starts)
            options["inside"] = inside(days[d], ts)
            if (not all(options.values()) or options["shared"][-1]["net"] != budget["curves"][d][count]
                    or any(not x["net"] >= y["net"] >= z["net"] >= w["net"] for x, y, z, w in
                           zip(*options.values(), strict=True))):
                print("Day mismatch", d)
                return None
            details[d] = dict(sides=sides, **options)
        for label in ("shared", "next", "released", "inside"):
            curves = [[r["net"] for r in details[d][label]] for d in a["dates"]]
            # On these dates even the restricted no-flip optimum trades on >=4 days.
            if sum(v[0] > 0 for v in curves) < 4:
                return None
            row[label] = combine(curves)
        if row["shared"]["any"] != a["fixed"]:
            return None
        accounts.append(row)
    for label in ("shared", "next", "released", "inside"):
        print(label, Counter(a[label]["needed"] for a in accounts))
    t2 = perf_counter()
    output = write("recent_sequence", dict(period=PERIOD, accounts=accounts, days=details))
    print("seconds for input, optimization and output", t1-t, t2-t1, perf_counter()-t2)
    return output


if __name__ == "__main__":
    print(run())
