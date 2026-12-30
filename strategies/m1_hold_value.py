"""Conditional value of keeping a regular order at its first one-unit drawdown."""
import json
from collections import deque
from math import log, tanh

import numpy as np

from .m1_directional import threshold
from .m1_execution import cut, net
from .m1_idle_swing import SOURCE, prepare
from .m1_market import ROOT, get_day, quote_index, save
from .m1_post_stop import earlier
from .m1_range_memory import profile
from .m1_setup import span
from .m1_swing_context import completed
from .m1_swing_duration import evaluate


BASIC = ("floating", "remaining")
PACE = BASIC+("advance", "retreat")
FULL = PACE+("vol", "h1", "h4")
MODELS = {"mean": (), "position": BASIC, "pace": PACE, "full": FULL}
PAIRS = {"position": ("mean", "position"), "speed": ("position", "pace"),
         "context": ("pace", "full"), "joint": ("position", "full"),
         "total": ("mean", "full")}


def read(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))


def first_turn(closes, times, opening, side, unit):
    """Only live, closed minutes are supplied. The initial Bid precedes the first close."""
    best, at = side*int(opening), -1
    for n, price in enumerate(closes):
        if n and times[n]-times[n-1] != 1:
            return "gap", n, at
        level = side*int(price)
        if level > best:
            best, at = level, n
        if best-level >= unit:
            return "turn", n, at
    return "none", len(closes), at


def decide(day, trade, unit, averages, vol):
    q = day.q
    i, side, entry, stop, end = trade[:5]
    reason, n, at = first_turn(q.close[i:end], day.times[i:end], q.op[i], side, unit)
    if reason != "turn":
        return dict(entry=q.stamps[i], status=reason)
    b, k = i+n, i+n+1
    if first_turn(q.close[i:k], day.times[i:k], q.op[i], side, unit) != (reason, n, at):
        return None
    close = int(q.close[b])
    mark = close+(int(q.spread[b]) if side < 0 else 0)
    floating = (side*(mark-entry)-10)*20-400
    if int(trade[7][n]) != floating:
        return None
    best = int(q.close[i+at]) if at >= 0 else int(q.op[i])
    h1, h4 = (int(np.sign(side*(20*close-int(a[b])))) if a[b] else 0 for a in averages)
    f = dict(floating=tanh(floating/(20*unit)), remaining=tanh(side*(mark-stop)/unit),
             advance=tanh(side*(best-int(q.op[i]))/(max(1, at+1)*unit)),
             retreat=tanh(side*(best-close)/((n-at)*unit)), vol=vol, h1=h1, h4=h4)
    return dict(entry=q.stamps[i], status="turn", side=side, bar=q.stamps[b], k=k,
                unit=unit, peak=best, features=f, predictions={}, floating=floating)


def extension(trade, k):
    """An open stop or a scheduled open exit is already binding. Intrabar stops come later."""
    if k == trade[4] and trade[5] == int(trade[6][k]):
        return "open_stop" if trade[1]*(trade[5]-trade[3]) <= 0 else "same_open"
    return "changed"


def potential(sequence):
    """Final balance change and highest target check, before account-level interventions."""
    total = peak = 0
    for t in sequence:
        peak = max(peak, total+int(t[7].max(initial=0)))
        total += net(t)
        peak = max(peak, total)
    return total, peak


def observe(day, base, unit, averages, vol):
    off = int(day.times[base[0][0]] < 360)
    rows = []
    # Allow either standard execution or the defensive first regular order in hindsight.
    normal = potential(base)
    guard = potential((base[off],))
    paths = [normal, guard]
    for ix in range(off, len(base)):
        tr = base[ix]
        event = decide(day, tr, unit, averages, vol)
        if event is None:
            return None
        rows.append(event)
        event.update(index=ix, leg=ix-off+1, original=day.q.stamps[tr[4]])
        if event["status"] != "turn":
            continue
        k = event["k"]
        kind = extension(tr, k)
        one = day_net = 0
        if kind == "changed":
            short = cut(tr, k)
            one = net(tr)-net(short)
            day_net = one+sum(map(net, base[ix+1:]))
            shortened = potential((*base[:ix], short))
            if normal[0]-shortened[0] != day_net:
                return None
            paths.append(shortened)
        event.update(kind=kind, gap_exit=bool(day.times[k]-day.times[k-1] != 1),
                     exit=day.q.stamps[k], labels=dict(order=one/100, day=day_net/100))
    return rows, dict(normal=normal, guard=guard, best=max(v[0] for v in paths),
                      peak=max(v[1] for v in paths))


def collect():
    cache = "swing_competing_early_plans"
    if not (ROOT/(cache+".json")).exists():
        early = {day.date: row for day, row in earlier()}
        if not early:
            return None
        save(cache, early)
    plans = {**read(cache), **read(SOURCE.stem)}
    index, past, history = quote_index(), {60: [], 240: []}, deque(maxlen=21)
    rows, days = [], {}
    last = max(plans)
    for date in sorted(index):
        if not "2016-10-01" <= date <= last:
            continue
        day = get_day(date, index)
        averages = []
        for width in past:
            levels, past[width] = completed(day.times, day.q.close, width, past[width])
            averages.append(levels)
        if not 0 < day.cutoff < len(day.times):
            continue
        if date in plans:
            base = prepare(day, plans[date])
            if not base or len(history) != 21:
                print("Missing plan or warm-up", date)
                return None
            prior = profile(date, history)
            vol = tanh(log(prior["previous"]/prior["previous_ref"]))
            unit = threshold([h["width"] for h in list(history)[-20:]])
            result = observe(day, base, unit, averages, vol)
            if result is None:
                print("Drawdown mismatch", date)
                return None
            events, days[date] = result
            rows.extend(events)
        history.append(dict(width=span(day), gap=bool(np.any(np.diff(day.times[:day.cutoff+1]) != 1))))
    if days.keys() != plans.keys():
        return None
    return dict(rows=rows, days=days)


def forecast(rows):
    """Expanding annual ridge regressions in dollars. Never penalize the intercept."""
    years = np.array([int(r["bar"][:4]) for r in rows])
    values = np.array([[r["labels"]["order"], r["labels"]["day"]] for r in rows])
    fits = {}
    for r in rows:
        r["predictions"] = {"order": {}, "day": {}}
    for year in sorted(set(years.tolist()))[1:]:
        train, test = years < year, np.flatnonzero(years == year)
        fits[year] = {"train": int(train.sum())}
        for name, keys in MODELS.items():
            x = np.array([[1., *(r["features"][key] for key in keys)] for r in rows])
            penalty = np.eye(x.shape[1])*20
            penalty[0, 0] = 0
            beta = np.linalg.solve(x[train].T@x[train]+penalty, x[train].T@values[train])
            fits[year][name] = beta.tolist()
            for i, (one, day) in zip(test, x[test]@beta):
                rows[i]["predictions"]["order"][name] = float(one)
                rows[i]["predictions"]["day"][name] = float(day)
    return fits


def ceiling(days, account, relaxed=True):
    """Upper bound before the first target check. Ignore risk and minimum-day conditions."""
    first, last = account[:2]
    best = peak = 0
    for date, daily in days.items():
        if date < first[:10] or (date == first[:10] and first[11:16] != "00:00"):
            continue
        if date > last[:10]:
            break
        # Before the first target, every day ends on one of these paths.
        if relaxed:
            gain, check = daily["best"], daily["peak"]
        else:
            gain, check = map(max, zip(daily["normal"], daily["guard"]))
        peak = max(peak, best+check)
        best += gain
    return peak


def diagnose(days, book):
    out = []
    for account, peak in zip(book[0], book[4], strict=True):
        if account[2] != "failed_timeout":
            continue
        out.append(dict(start=account[0], end=account[1], pnl=account[3], actual_peak=peak,
                        guard_or_plan=ceiling(days, account, False), possible=ceiling(days, account)))
    return out


def study(data):
    rows = [r for r in data["rows"] if r["status"] == "turn"]
    fits = forecast(rows)
    current = [r for r in rows if r["bar"] >= "2020"]
    months = sorted({d[:7] for d in data["days"] if d >= "2020"})
    scores = {label: evaluate(current, label, months, models=MODELS, pairs=PAIRS)
              for label in ("order", "day")}
    return dict(data, fits=fits, features=MODELS, scores=scores)


def main():
    data = collect()
    if not data:
        print("Observation failed")
        return
    save("hold_observations", data)
    print(save("hold_value", study(data)))


if __name__ == "__main__":
    main()
