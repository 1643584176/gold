"""First recovery of the initial loss. Forecast remaining value; bound hindsight exits."""
from collections import Counter
from itertools import groupby
from math import asinh, log

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_execution import cut, net
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_market import FILES, parse_start, prefix
from .m1_retry_scores import errors, fit_predict
from .m1_return_ceiling import ceiling


def signal(day, i, side, entry, stop, wall, loss, unit):
    """First eligible close; stops precede marks. No exit-minute information."""
    q = day.q
    touched = gap = None
    for j in range(i, min(day.cutoff, len(q.close))):
        if gap is None and day.times[j] != day.times[j-1]+1:
            gap = j
        spread = int(q.spread[j-1])
        adverse = int(q.low[j] if side == 1 else q.high[j]+spread)
        if side*(adverse-stop) <= 0:
            return None
        far = int(q.high[j]+spread if side == 1 else q.low[j])
        if touched is None and side*(far-wall) >= 0:
            touched = j
        price = int(q.close[j])
        mark = price+(int(q.spread[j]) if side < 0 else 0)
        pnl = 20*(side*(mark-entry)-30)
        if pnl < loss:
            continue
        other = price+(int(q.spread[j]) if side > 0 else 0)
        margin = side*(other-wall)
        status = ("gap" if gap is not None and (touched is None or gap <= touched) else
                  "open" if touched is None else "same" if touched == j else "earlier")
        crossed = status in ("same", "earlier")
        basic = [1., log(unit/100), asinh(pnl/(20*unit)), asinh((pnl-loss)/(20*unit)),
                 asinh(side*(mark-stop)/unit)]
        x = [int(status == "gap"), int(crossed), int(status == "same"),
             int(crossed and margin >= 0), asinh(margin/unit)]
        return dict(bar=j, signal=q.stamps[j], status=status, margin=margin,
                    marked=pnl, basic=basic, full=basic+x)
    return None


def inspect(day, base, row):
    n = int(day.times[base[0][0]] < 360)+1
    retry = base[n]
    i, side, price, stop, end = retry[:5]
    if (day.q.stamps[i] != row["retry"] or stop != row["stop"] or net(retry) != row["second"]
            or sum(net(t) for t in base[n:]) != row["rest"]):
        return None
    args = i, side, price, stop, row["wall"], row["loss"], row["unit"]
    info = signal(day, *args)
    if not info:
        return ({}, base) if not row["marked_cover"] else None
    k = info["bar"]+1
    if (k > end or info["signal"] != row["marked_cover"] or
            info != signal(prefix(day, k), *args)):
        return None
    flat = cut(retry, k)
    bank = net(flat)
    # Leaving voluntarily suppresses any later retry dependent on a stopped order.
    choice = (*base[:n], flat)
    if k == end and bank == net(retry) and len(base) == n+1:
        choice = base
    info.update(date=day.date, next_open=day.q.stamps[k], bank=bank, loss=row["loss"],
                next_gap=bool(day.times[k]-day.times[k-1] != 1), same_open=k == end,
                identical=choice is base, cover=row["second_cover"], final_cover=row["cover"],
                second=row["second"]-bank, rest=row["rest"]-bank)
    return info, choice


def forecast(rows):
    fits = {}
    for year, group in groupby(rows, key=lambda r: r["date"][:4]):
        test = list(group)
        if year < "2020":
            continue
        past = [r for r in rows if r["date"][:4] < year]
        fits[year] = dict(n=len(past), through=past[-1]["date"])
        for r in test:
            r["predictions"] = {}
        for task in ("cover", "second", "rest"):
            y = np.array([r[task] if task == "cover" else r[task]/100 for r in past], dtype=float)
            fits[year][task] = dict(history=float(y.mean()))
            for r in test:
                r["predictions"][task] = dict(history=float(y.mean()))
            for key, model in (("basic", "distance"), ("full", "path")):
                fitted = fit_predict(task, np.array([r[key] for r in past]), y,
                                     np.array([r[key] for r in test]))
                if fitted is None:
                    return None
                beta, p = fitted
                fits[year][task][model] = beta.tolist()
                for r, prediction in zip(test, p.tolist(), strict=True):
                    r["predictions"][task][model] = prediction
    return fits


def describe(rows):
    return dict(n=len(rows), kept=sum(r["cover"] for r in rows),
                final_kept=sum(r["final_cover"] for r in rows),
                next_kept=sum(r["bank"] >= r["loss"] for r in rows),
                second=sum(r["second"] for r in rows), rest=sum(r["rest"] for r in rows),
                same_open=sum(r["same_open"] for r in rows),
                identical=sum(r["identical"] for r in rows), next_gap=sum(r["next_gap"] for r in rows),
                states=Counter(r["status"] for r in rows))


def report(rows, resample=True):
    return dict(describe(rows), errors={t: errors(rows, t, resample)
                                        for t in ("cover", "second", "rest")})


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    history, results = [], {}
    for period, _, start, end in PERIODS:
        plans = read("base_"+period+"_plans")
        sample = {r["date"]: r for r in read("retry_path_"+period) if r["group"] == "open"}
        records, rows = [], []
        for d, day in load(index["days"], start, end).items():
            base = prepare(day, plans[d])
            if not base:
                return None
            alt = base
            if d in sample:
                event = inspect(day, base, sample[d])
                if not event:
                    print("Recovery mismatch", d)
                    return None
                row, alt = event
                if row:
                    rows.append(row)
            records.append((day, parse_start(d), base, alt))
        if [r["date"] for r in rows] != [d for d, r in sample.items() if r["marked_cover"]]:
            return None
        history.extend(rows)
        results[period] = describe(rows)
        print(period, results[period], flush=True)
        cap = ceiling(records, parse_start(start))
        if not cap:
            return None
        print(period, cap["windows"], [a["passed"] for a in cap["offsets"]], flush=True)
        write("retry_hold_ceiling_"+period, cap)
        del records
    results["fits"] = forecast(history)
    if not results["fits"]:
        return None
    results["years"] = {y: report(list(g), False) for y, g in groupby(rows, lambda r: r["date"][:4])}
    for key, sample in (("all", rows), ("through_2024", [r for r in rows if r["date"] < "2025"])):
        top = sorted(sample, key=lambda r: -r["rest"])[:5]
        results[key] = report(sample)
        results[key+"_trimmed"] = report([r for r in sample if r not in top])
    results["by_state"] = {s: describe([r for r in rows if r["status"] == s])
                           for s in ("open", "same", "earlier", "gap")}
    write("retry_hold_events", history)
    return write("retry_hold_scores", results)


if __name__ == "__main__":
    print(run())
