"""Rebuild the original breaks from quotes, then test actual entries one at a time."""
from .m1_account_risk import INITIAL
from .m1_bollinger_replay import COSTS
from .m1_excursion_review import omit
from .m1_execution import costlier, order
from .m1_fixed_clock import read, write
from .m1_lot_size import fill
from .m1_prior_excursion import NAME as PRIOR, scan
from .m1_prior_review import summarize
from .m1_recent_quotes import sessions
from .m1_zone_approach import CONTROLS, MODES, NAME, collect, describe, orders


def rebuild(day, events):
    rows = scan(day, verify=True)
    if rows is None:
        return None
    original = {day.q.stamps[row["first"]]: row for row in rows}
    regenerated = collect(day, original)
    if regenerated != events:
        return None
    return orders(regenerated)


def split_pairs(pairs, attempts):
    """At identical opens the two ledgers can reach the account target at different times."""
    unchanged, later = {}, {}
    for stamp, diff in pairs["matched"].items():
        if attempts[stamp]["open"] == stamp:
            unchanged[stamp] = diff["delta"]
        else:
            later[stamp] = diff
    return dict(identical=len(unchanged), different_exit={k: v for k, v in unchanged.items() if v},
                delayed=len(later), entry=sum(v["entry"] for v in later.values()),
                exit=sum(v["exit"] for v in later.values()), missed=sum(pairs["missed"].values()),
                new=sum(pairs["new"].values()))


def cost_peak(day, books, mode, trades):
    """Check the path to the most favorable close for the last entry of an account day."""
    if not trades or any(t["ounces"] != 20 for t in trades):
        return None
    results = {}
    for cost in COSTS:
        accounts, *_, daily = books[f"{mode}-0-{cost}"]
        account = next((t for t in accounts if t[0] <= trades[-1]["entry"] <= t[1]), None)
        if not account or account[1][:10] != day.date:
            return None
        prior = sum(v for k, v in daily.items() if account[0][:10] <= k < day.date)
        carry = prior
        for t in trades:
            trade = costlier(order(day, day.q.stamps.index(t["entry"]), t["side"]), cost)
            result = fill(trade, 20, INITIAL+carry, INITIAL+prior)
            if result is None:
                return None
            end, price, pnl, hit = result
            if cost == 0 and (day.q.stamps[end], price, pnl) != (t["exit"], t["fill"], t["pnl"]):
                return None
            if t is not trades[-1]:
                if hit or day.q.stamps[end] != t["exit"]:
                    return None
                carry += pnl
        marks = trade[7][:end-trade[0]]
        if not len(marks) or carry+pnl != account[3]:
            return None
        i = int(marks.argmax())
        peak = carry+int(marks[i])
        if hit and account[1] != day.q.stamps[end]:
            return None
        if account[3] != prior+daily[day.date]:
            return None
        results[cost] = dict(start=account[0], before=carry, peak=peak, at=day.q.stamps[trade[0]+i],
                             closed=account[3], status=account[2])
    return results


def reconcile():
    pairs, audit, books, logs = (read(NAME+k) for k in ("pairs", "audit", "books", "trades"))
    report = {}
    for m, changes in pairs.items():
        row = split_pairs(changes, audit[m]["attempts"])
        if m.startswith("solo_"):
            first = m.rsplit("_", 2)[0]+"_first_hold"
            delta = sum(books[m+"-0-0"][-1].values())-sum(books[first+"-0-0"][-1].values())
            if delta != sum(row["different_exit"].values())+row["entry"]+row["exit"]-row["missed"]+row["new"]:
                return None
        report[m] = row
    mode = "solo_weave_hold"
    date = "2026-02-02"
    trades = [t for t in logs[mode] if t["entry"][:10] == date]
    peak = cost_peak(sessions()[date], books, mode, trades)
    if not peak:
        return None
    return write(NAME+"attribution", dict(effects=report, peak=peak))


def run():
    profile = describe(read(NAME+"events"))
    write(NAME+"profile", profile)
    if not omit(NAME, MODES, rebuild):
        return None
    previous = read(PRIOR+"omissions")
    current = read(NAME+"omissions")
    if any(previous[m] != current[m] for m in CONTROLS[1:]):
        return None
    if summarize(NAME, MODES, switches=True):
        return reconcile()
    return None


if __name__ == "__main__":
    print(run())
