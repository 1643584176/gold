"""Test the first net +1R close across regular legs on the corrected UTC clock."""
from collections import Counter, defaultdict, deque
from math import log

import numpy as np

from .m1_clock_audit import read
from .m1_clock_replay import PERIODS, replay
from .m1_accounts import TARGET
from .m1_account_risk import INITIAL
from .m1_execution import cut, net
from .m1_idle_swing import prepare
from .m1_market import prefix
from .m1_recover31 import paired
from .m1_setup import span
from .m1_utc_market import capped, utc_day, write


def locate(day, trades):
    first = int(day.times[trades[0][0]] < 360)
    _, side, entry, stop = trades[first][:4]
    risk = (side*(entry-stop)+30)*20
    settled = 0
    for n in range(first, len(trades)):
        tr = trades[n]
        hits = np.flatnonzero(tr[7] >= risk-settled)
        if hits.size:
            return n, tr[0]+int(hits[0])+1, risk, settled
        settled += net(tr)
    return None


def take(day, trades):
    hit = locate(day, trades)
    if hit is None:
        return trades
    n, j = hit[:2]
    # An opening gap uses that opening, never the triggering close or an invented stop.
    return (*trades[:n], cut(trades[n], j))


def path_features(view, trade, settled, risk):
    """Reprice the active leg using the truncated bid/ask path, excluding the exit bar."""
    k, d, entry, stop = trade[:4]
    q = view.q
    end = len(q.close)
    extreme = q.low[k:] if d > 0 else q.high[k:]+q.spread[k-1:end-1]
    if np.any(d*(extreme-stop) <= 0):
        return None
    marks = q.close[k:] if d > 0 else q.close[k:]+q.spread[k:]
    cash = settled+20*(d*(marks-entry)-30)
    if not len(cash) or cash[-1] < risk or np.any(cash[:-1] >= risk):
        return None
    path = np.r_[settled, cash]
    distance = int(np.abs(np.diff(path)).sum())
    return [float(cash[-1]-settled)/distance,
            float((np.maximum.accumulate(path)-path).max())/risk,
            log(1+int(view.times[end-1]-view.times[k])), float(-settled)/risk]


def diagnose(day, trades, history, expected):
    hit = locate(day, trades)
    if hit is None:
        return {} if expected is None else None
    n, j, risk, settled = hit
    first = int(day.times[trades[0][0]] < 360)
    if expected != dict(leg=n-first+1, bar=day.q.stamps[j-1]):
        return None
    features = path_features(prefix(day, j), trades[n], settled, risk)
    if not features or len(history) < 20:
        return None
    alternative = take(day, trades)
    original = sum(map(net, trades[first:]))
    immediate = sum(map(net, alternative[first:]))
    return dict(leg=n-first+1, risk=risk, bar=day.q.stamps[j-1], exit=day.q.stamps[j],
                wait=int(day.times[j]-day.times[j-1]), hold=original, take=immediate,
                delta=original-immediate, x=[log(int(day.q.close[trades[first][0]-1])/100000),
                                           log(sum(history)/20000), *features])


def forecast(rows):
    """Expanding annual fits in dollars. Keep the project's fixed ridge penalty."""
    years = np.array([int(d[:4]) for d in rows])
    target = np.array([r["delta"]/100 for r in rows.values()])
    x = np.array([[1., *r["x"]] for r in rows.values()])
    forecasts = {}
    for year in range(2020, 2027):
        train, test = years < year, years == year
        estimates = {}
        for label, width in (("mean", 1), ("scale", 3), ("path", 7)):
            design = x[train, :width]
            penalty = np.eye(width)*20
            penalty[0, 0] = 0
            beta = np.linalg.solve(design.T@design+penalty, design.T@target[train])
            predicted = x[test, :width]@beta
            estimates[label] = dict(rmse=float(np.mean((predicted-target[test])**2)**.5),
                                    coefficients=beta.tolist(), predictions=predicted.tolist())
        forecasts[year] = dict(n=int(test.sum()), train=int(train.sum()), models=estimates)
    return forecasts


def reconcile(period, rows):
    """Separate target and defensive days from the ungated paper comparison."""
    logs = defaultdict(lambda: defaultdict(list))
    for mode in ("utc", "take"):
        for t in read(mode+"_"+period+"_trades"):
            logs[t["entry"][:10]][mode].append(t)
    counts, residual = Counter(), Counter()
    for date, fills in logs.items():
        if not fills["utc"] or not fills["take"]:
            return None
        guarded = {mode: seq[0]["balance"]-seq[0]["pnl"] <= INITIAL-200_000
                   for mode, seq in fills.items()}
        touched_target = any(t["balance"] >= TARGET for seq in fills.values() for t in seq)
        row = rows.get(date)
        if row:
            if guarded["take"]:
                counts["defensive"] += 1
            elif any(t["exit"] == row["exit"] for t in fills["take"]):
                counts["executed"] += 1
            elif touched_target:
                counts["earlier_target"] += 1
            else:
                print("Missing exit", date)
                return None
        delta = sum(t["pnl"] for t in fills["take"])-sum(t["pnl"] for t in fills["utc"])
        difference = delta+(row["delta"] if row else 0)
        if difference:
            reason = "target" if touched_target else "guard" if any(guarded.values()) else "other"
            counts[reason+"_days"] += 1
            residual[reason] += difference
    return dict(counts=counts, residual=residual)


def run():
    index, expected = read("index"), read("audit")["plans"]
    observations, comparisons = {}, {}
    for period, warmup, start, end in PERIODS:
        plans = read("utc_"+period+"_plans")
        history, days = deque(maxlen=20), {}
        for date in index:
            if not warmup <= date < end:
                continue
            day = capped(utc_day(date, index))
            if not day.cutoff:
                continue
            if date >= start:
                days[date] = day
                row = diagnose(day, prepare(day, plans[date]), history, expected[date]["touch"])
                if row is None:
                    print("Unconfirmed touch", date)
                    return
                if row:
                    observations[date] = row
            history.append(span(day))
        daily = replay(days, plans, start, "take_"+period, exit_plan=take)
        if not daily:
            return
        baseline = read("utc_"+period+"_books")["base-0-0"][-1]
        comparisons[period] = paired(baseline, daily)
        audit = reconcile(period, observations)
        if not audit or audit["residual"]["other"]:
            return
        comparisons[period]["audit"] = audit
        del days
    return write("one_r", dict(rows=observations, comparison=comparisons,
                               forecast=forecast(observations)))


if __name__ == "__main__":
    print(run())
