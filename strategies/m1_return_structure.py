"""Estimate the remaining value of a large move using only past years and closed bars."""
from collections import deque
from itertools import groupby
from math import log, tanh

import numpy as np

from .m1_clock_replay import PERIODS, replay
from .m1_directional import changes, threshold
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_market import FILES, prefix
from .m1_return_path import inspect, measure, replace
from .m1_setup import span


LEVELS = ("floor", "breakout")
MODES = ("volatility", "structure")


def levels(view, peak, bar, side, unit):
    """Mirror shorts. Freeze the last completed high-low pair at the profitable peak."""
    first = peak
    while first > 0 and view.times[first] == view.times[first-1]+1:
        first -= 1
    closes = [side*p for p in view.q.close[first:bar+1].tolist()]
    top = peak-first
    swings = list(changes(closes[:top+1], unit))
    points = dict.fromkeys(LEVELS)
    if len(swings) < 2 or swings[-1][2] != 1:
        return points
    high, low = swings[-2:]

    def describe(pivot, confirmed, crossed):
        value = closes[pivot]
        hit = next((j for j in range(top+1, len(closes)) if closes[j] < value), None)
        return dict(price=side*value, pivot=first+pivot, confirmed=first+confirmed,
                    crossed=first+crossed, clearance=closes[crossed]-value,
                    first_loss=None if hit is None else first+hit,
                    loss=0 if hit is None else value-closes[hit], margin=closes[-1]-value)

    points["floor"] = describe(*low[:2], low[1])
    if closes[top] > closes[high[0]]:
        crossed = next(i for i in range(low[0]+1, top+1) if closes[i] > closes[high[0]])
        points["breakout"] = describe(*high[:2], crossed)
    return points


def features(view, entry, peak, bar, side, unit, previous):
    # Today's range ends before the entry, yesterday's at its actual cutoff.
    prior = int(view.q.high[:entry].max()-view.q.low[:entry].min())
    vol = [log(unit/100), tanh(previous/(8*unit)-1), tanh(prior/(8*unit))]
    points = levels(view, peak, bar, side, unit)
    extra = []
    for name in LEVELS:
        p = points[name]
        extra.extend([1, tanh(p["clearance"]/unit), tanh(p["loss"]/unit),
                      tanh(p["margin"]/unit), int(p["margin"] < 0),
                      int(p["first_loss"] is not None and p["margin"] >= 0)]
                     if p else [0]*6)
    return dict(levels=points, volatility=vol, structure=vol+extra)


def extract(days, ref, period):
    plans, scale = read(ref+"_plans"), read(ref+"_scale")
    previous = read("distance_"+period+"_events")["rows"]
    rows, history = {}, deque(maxlen=20)
    for date, day in days.items():
        if date in plans:
            unit = threshold(history)
            trades = prepare(day, plans[date])
            if len(history) != 20 or unit != scale[date]["unit"] or not trades:
                return None
            event = inspect(day, trades, unit)
            saved = previous.get(date, {})
            if event is None or event != {k: v for k, v in saved.items() if k != "actual"}:
                return None
            if event:
                i = trades[event["leg"]][0]
                peak, bar, side = event["peak"], event["bar"], event["side"]
                args = i, peak, bar, side, unit, history[-1]
                observed = features(prefix(day, bar+1), *args)
                if observed != features(day, *args):
                    return None
                # Keep outcomes separate. They never enter features or the current fit.
                delta = event["hold"]-event["bank"]
                rows[date] = dict(date=date, **event, **observed, delta=delta,
                                  value=delta/(20*unit), forecast={})
        history.append(span(day))
    if rows.keys() == previous.keys() and plans.keys() <= days.keys():
        return rows
    return None


def forecast(rows):
    """Expanding calendar-year folds. Predict in units, report P&L in cents."""
    history = []
    for year, group in groupby(rows, key=lambda r: r["date"][:4]):
        test = list(group)
        if history:
            y = np.array([r["value"] for r in history])
            for mode in ("mean", *MODES):
                def matrix(sample):
                    return np.array([[1., *r.get(mode, [])] for r in sample])
                x = matrix(history)
                penalty = np.eye(x.shape[1])*20
                penalty[0, 0] = 0
                beta = np.linalg.solve(x.T@x+penalty, x.T@y)
                for row, prediction in zip(test, matrix(test)@beta, strict=True):
                    row["forecast"][mode] = float(prediction)*20*row["unit"]
        for row in test:
            row["training"] = len(history)
        history.extend(test)


def errors(rows):
    keys = ("mean", *MODES)
    def score(group):
        return dict(n=len(group), hold=sum(r["delta"] for r in group),
                    rmse={k: float(np.mean([(r["forecast"][k]-r["delta"])**2
                                            for r in group])**0.5) for k in keys})
    result = {y: score(list(g)) for y, g in groupby(rows, lambda r: r["date"][:4])}
    result["all"] = score(rows)
    # Paired months preserve the common price paths and clustering of high-volatility days.
    months = [list(g) for _, g in groupby(rows, lambda r: r["date"][:7])]
    sums = np.array([[len(g), *(sum((r["forecast"][k]-r["delta"])**2 for r in g)
                                for k in MODES)] for g in months])
    idx = np.random.default_rng(20261229).integers(len(sums), size=(5000, len(sums)))
    n, vol, structural = sums[idx].sum(axis=1).T
    result["paired_rmse_change"] = np.quantile(np.sqrt(structural/n)-np.sqrt(vol/n),
                                               [.025, .975]).tolist()
    return result


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        print("Rebuild fixed UTC+0 baseline and return events")
        return
    prior = []
    for period, warmup, start, end in PERIODS:
        days = load(index["days"], warmup, end)
        ref = "base_"+period
        plans = read(ref+"_plans")
        rows = extract(days, ref, period)
        if not rows or plans.keys() != {d for d in days if d >= start}:
            print("Event or prefix mismatch", period)
            return
        prior.extend(rows.values())
        forecast(prior)
        write("return_structure_"+period, rows)
        if period == "main":
            write("return_forecasts", errors(list(rows.values())))
        for mode in MODES:
            name = "return_"+mode+"_"+period
            exits = {d: r.copy() for d, r in rows.items() if r["forecast"].get(mode, 0) < 0}

            def alternative(day, seq):
                return replace(day, seq, exits.get(day.date), "distance")

            if not replay(days, plans, start, name, exit_plan=alternative, writer=write):
                return
            if not measure(name, ref, exits, "distance"):
                return
        del days
    return True


if __name__ == "__main__":
    print(run())
