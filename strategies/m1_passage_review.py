"""Reconcile default ledgers, annual P&L, execution friction and hindsight bounds."""
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import INITIAL, TARGET, local
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_passage_replay import BATCHES, MODES, study
from .m1_ten_hurdle import bounds
from .m1_vbt_levels import signatures
from .m1_vbt_passage import INPUT
from .m1_window_ceiling import disjoint


def collect(rows, counts, logs, days, name):
    if any(t["exit"] >= u["entry"] for t, u in zip(logs, logs[1:])):
        return None
    k, result = 0, []
    for a, n in zip(rows, counts, strict=True):
        group = logs[k:k+a[7]]
        k += a[7]
        if (sum(t["pnl"] for t in group) != a[3] or len({local(t["entry"]) for t in group}) != n
                or a[2] == "target_reached" and (n < 4 or a[3] < TARGET-INITIAL)):
            return None
        rec = dict(start=a[0], end=a[1], status=a[2], net=a[3], trades=len(group),
                   positive=sum(max(t["pnl"], 0) for t in group), fixed=0, full=0)
        result.append(rec)
        balance = INITIAL
        for t in group:
            if (not a[0] <= t["entry"] <= t["exit"] <= a[1] or
                    (t["side"]*(t["fill"]-t["price"])-20)*t["ounces"] != t["pnl"]
                    or balance+t["pnl"] != t["balance"]):
                return None
            days[t["entry"][:10]][name].append((rec, balance, t))
            balance += t["pnl"]
    return result if k == len(logs) else None


def inspect(day, loc, fills, checks):
    """Compare actual marks with quotes. Add back costs only on the identical fills."""
    q = day.q
    opening = {}
    rec = fills[0][0]
    limits = bounds(day, [t for _, _, t in fills])
    if limits is None:
        return False
    rec["fixed"] += limits[0]
    rec["full"] += limits[1]
    for owner, balance, t in fills:
        i, j = loc[t["entry"]], loc[t["exit"]]
        side, oz = t["side"], t["ounces"]
        if (owner is not rec or not 0 < i <= j <= day.cutoff
                or t["price"] != q.op[i]+(q.spread[i-1] if side > 0 else 0)+side*10):
            return False
        prices = q.low[i:j+1] if side > 0 else q.high[i:j+1]+q.spread[i-1:j]
        out = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)
        stop = t["stop"]
        if stop is not None and np.any(side*(prices[:-1]-stop) <= 0):
            return False
        if t["fill"] != out-side*10 and (
                stop is None or t["fill"] != stop-side*10 or side*(prices[-1]-stop) > 0
                or side*(out-stop) <= 0):
            return False
        eq = balance+(side*(prices-t["price"])-10)*oz
        eq[-1] = min(t["balance"], balance+(side*(out-t["price"])-10)*oz)
        checks["friction"] += (40+int(q.spread[i-1 if side > 0 else j-1]))*oz
        checks["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
        checks["minimum"] = min(checks["minimum"], int(eq.min()))
        date = local(t["entry"])
        op = opening.setdefault(date, balance)
        if date != local(t["exit"]):
            split = next(n for n in range(i+1, j+1) if local(q.stamps[n]) != date)-i
            checks["daily"] = max(checks["daily"], op-int(eq[:split].min()))
            eq = eq[split:]
            op = opening.setdefault(local(t["exit"]), balance)
        checks["daily"] = max(checks["daily"], op-int(eq.min()))
    return True


def review():
    idx, grid = read("quote_index"), read(INPUT)
    if not signatures(FILES) == idx["files"] == grid["files"]:
        return None
    days = defaultdict(lambda: defaultdict(list))
    report, accounts, wins = {}, {}, []
    for batch in BATCHES:
        label = study(*batch)
        prefix = label+"_ten_0_"
        books, stats, trades, windows, checks, actual = (
            read(prefix+k) for k in ("books", "summary", "trades", "windows", "checks", "actual"))
        for mode in MODES:
            name = "base" if mode == "base" else label+"_"+mode
            if name in report:
                continue
            k = mode+"-0-0"
            rows, counts, _, _, _, daily = books[k]
            logs = trades[mode]
            records = collect(rows, counts, logs, days, name)
            if records is None or sum(daily.values()) != stats[k]["net"]:
                print("Ledger mismatch", name)
                return None
            accounts[name] = records
            annual, passes = Counter(), Counter()
            for d, value in daily.items():
                annual[d[:4]] += value
            for a in rows:
                if a[2] == "target_reached":
                    passes[a[0][:4]] += 1
            wins.extend(w for w in windows[mode] if w[2] == "target_reached")
            report[name] = dict(stats=stats[k], fills=len(logs), actual=actual.get(mode),
                                annual=annual, passes=passes, windows=checks["windows"][mode],
                                stress=[stats[f"{mode}-0-{c}"]["net"] for c in (0, 20, 40)],
                                sensitivity=checks["sensitivity"][mode],
                                audit=dict(gaps=0, daily=0, minimum=INITIAL, friction=0))
    if len(report) != 1+len(grid["params"]) or list(sorted(days)) != list(grid["days"]):
        return None
    for d, groups in sorted(days.items()):
        day = get_day(d, idx["days"])
        loc = {stamp: i for i, stamp in enumerate(day.q.stamps)}
        for name, fills in groups.items():
            if not inspect(day, loc, fills, report[name]["audit"]):
                print("Quote mismatch", name, d)
                return None
    for name, rec in report.items():
        if any(rec["stats"][k] != rec["audit"][k] for k in ("gaps", "daily", "minimum")):
            print("Audit mismatch", name, rec["audit"])
            return None
        ended = [a for a in accounts[name] if a["status"] != "pending"]
        if len(ended) != rec["stats"]["ended"] or any(
                not a["net"] <= a["positive"] <= a["fixed"] <= a["full"] for a in ended):
            return None
        rec["reach"] = {k: sum(a[k] >= TARGET-INITIAL for a in ended)
                        for k in ("full", "fixed", "positive", "net")}
    return write("passage_ten_comparison", dict(results=report, accounts=accounts,
                                               joint=disjoint(wins)))


if __name__ == "__main__":
    print(review())
