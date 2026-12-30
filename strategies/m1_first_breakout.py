"""Paired first breakouts of a rolling hour. Money and prices are integer cents."""
import json
from collections import defaultdict
from typing import NamedTuple

from .m1_execution import cut, net, order, valid
from .m1_idle_swing import SOURCE, prepare
from .m1_market import get_day, prefix, quote_index, save


class Breakout(NamedTuple):
    bar: int
    side: int
    boundary: int
    prior: int
    recent: int


def first(day):
    q, t = day.q, day.times
    for i in range(120, day.cutoff-1):
        if t[i]-t[i-120] != 120:
            continue
        high = int(q.high[i-60:i].max())
        low = int(q.low[i-60:i].min())
        if low <= q.close[i] <= high:
            continue
        prior = int(q.high[i-120:i-60].max()-q.low[i-120:i-60].min())
        side = 1 if q.close[i] > high else -1
        return Breakout(i, side, high if side > 0 else low, prior, high-low)


def holds(day, event):
    i = event.bar+1
    return (i+1 < day.cutoff and day.times[i]-day.times[i-1] == 1
            and event.side*(int(day.q.close[i])-event.boundary) > 0)


def fill(day, event, wait=False):
    if wait and not holds(day, event):
        return None
    k = event.bar+1+int(wait)
    trade = order(day, k, event.side)
    return trade if valid(trade) else None


def record(day, trade, base):
    if trade is None:
        return None
    q = day.q
    k, d, _, _, j = trade[:5]
    opposite = order(day, k, -d)
    # Hold stop triggers and fills fixed when adding back spread, slippage and commission.
    spread = int(q.spread[k-1 if d > 0 else j-1])
    result = dict(entry=q.stamps[k], exit=q.stamps[j], stop=j < day.cutoff,
                  net=int(net(trade)), gross=int(net(trade))+20*(spread+20)+400,
                  opposite=int(net(opposite)) if valid(opposite) else None,
                  missing=int(day.times[j]-day.times[k-1]-(j-k+1)))
    if base:
        result["busy"] = any(a[0] <= k <= a[4] for a in base)
        result["overlap"] = any(k <= a[4] and a[0] <= j for a in base)
        # Diagnostic only. Liquidating at the first baseline open does not
        # guarantee a second fill in the same minute for a combined account.
        start = base[0][0]
        if k < start:
            result["before"] = int(net(cut(trade, start) if start <= j else trade))
    return result


def stats(rows, mode):
    trades = [r[mode] for r in rows if r[mode]]
    amounts = [t["net"] for t in trades]
    total = sum(amounts)
    result = dict(events=len(rows), trades=len(trades), wins=sum(x > 0 for x in amounts),
                  stops=sum(t["stop"] for t in trades), gross=sum(t["gross"] for t in trades),
                  net=total, extra4=total-400*len(trades), extra8=total-800*len(trades),
                  ex_top5=sum(sorted(amounts)[:-5]),
                  continuous=sum(t["net"] for t in trades if not t["missing"]),
                  gaps=sum(t["missing"] > 0 for t in trades))
    # Same timestamps, identical stop policy. Both controls skip a failed hold.
    for side, name in ((1, "long"), (-1, "short")):
        result[name] = sum(r[mode]["net"] if r["side"] == side else (r[mode]["opposite"] or 0)
                           for r in rows if r[mode])
    if mode == "wait":
        result["skip_effect"] = -sum(r["direct"]["net"] for r in rows if r["direct"] and not r["wait"])
        result["delay_effect"] = total-sum(r["direct"]["net"] for r in rows if r["direct"] and r["wait"])
    if rows and rows[0]["base_net"] is not None:
        before = [t["before"] for t in trades if "before" in t]
        new = [r[mode] for r in rows if r["base_net"] <= 0 and r[mode] and r[mode]["net"] > 0]
        result.update(busy=sum(t["busy"] for t in trades), overlap=sum(t["overlap"] for t in trades),
                      new_wins=len(new), separate_wins=sum(not t["overlap"] for t in new),
                      before_n=len(before), before_net=sum(before),
                      before_ex_top5=sum(sorted(before)[:-5]))
    return result


def summarize(days):
    groups = defaultdict(list)
    for date, row in days.items():
        if row is None:
            continue
        for period in (date[:4], "early" if date < "2020" else "reference"):
            for shape in ("all", "narrow" if row["recent"] < row["prior"] else "wide"):
                for side in ("both", "up" if row["side"] == 1 else "down"):
                    groups[f"{period}/{shape}/{side}"].append(row)
    return {key: {mode: stats(rows, mode) for mode in ("direct", "wait")}
            for key, rows in sorted(groups.items())}


def run():
    offsets = quote_index()
    baseline = json.loads(SOURCE.read_text(encoding="utf-8"))
    days = {}
    for date in sorted(offsets):
        if not "2017" <= date < "2026-12-24":
            continue
        day = get_day(date, offsets)
        base = prepare(day, baseline[date]) if date in baseline else None
        if day.cutoff == len(day.times) or (date >= "2020" and not base):
            print("Missing liquidation or baseline", date)
            return
        event = first(day)
        if event is None:
            days[date] = None
            continue
        k = event.bar+1
        if (first(prefix(day, k)) != event or
                (k+1 < day.cutoff and holds(prefix(day, k+1), event) != holds(day, event))):
            print("Prefix mismatch", date)
            return
        days[date] = dict(**event._asdict(), signal_bar=day.q.stamps[event.bar],
                          held=bool(holds(day, event)),
                          direct=record(day, fill(day, event), base),
                          wait=record(day, fill(day, event, True), base),
                          base_net=sum(map(net, base)) if base else None)
        if date == "2019-12-31":
            print("2017-2019", summarize(days)["early/all/both"], flush=True)
    print(save("first_breakout", dict(days=days, stats=summarize(days))))


if __name__ == "__main__":
    run()
