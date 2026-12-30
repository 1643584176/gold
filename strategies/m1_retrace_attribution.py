"""Frozen-account P&L after the first aligned large-leg retracement. Cents."""
import json
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from .m1_accounts import INITIAL, TARGET
from .m1_execution import cut, net
from .m1_idle_swing import SOURCE, prepare
from .m1_market import ROOT, get_day, quote_index, save
from .m1_post_stop import stopped
from .m1_swing_retrace import resolve, setups


def accounts(fills, book):
    """Assign by actual booked trade count, including the small completion orders."""
    indexed = {}
    daily = Counter()
    offset = 0
    for start, last, status, profit, *_, count in book[0]:
        balance = INITIAL
        for f in fills[offset:offset+count]:
            key = f["entry"]
            if key in indexed or not start <= key <= f["exit"] <= last:
                return None
            indexed[key] = dict(**f, account=start, status=status, account_net=profit, balance=balance)
            daily[key[:10]] += f["pnl"]
            balance += f["pnl"]
        if balance != INITIAL+profit:
            return None
        offset += count
    if offset == len(fills) and dict(daily) == book[-1]:
        return indexed


def first_events(checkpoints, events):
    by_bar = {e["bar"]: e for e in events}
    selected = {}
    for item in checkpoints:
        state, entry = item["states"]["reversal"]
        if state == "aligned":
            event = by_bar[item["times"]["reversal"]]
            if entry not in selected or event["bar"] < selected[entry]["bar"]:
                selected[entry] = event
    return selected


def exit_trade(day, trade, balance):
    hits = np.flatnonzero(trade[7] >= TARGET-balance)
    if len(hits):
        return cut(trade, trade[0]+int(hits[0])+1), "target_signal"
    if trade[4] == day.cutoff:
        return trade, "cutoff"
    if day.times[trade[0]] < 360 and trade[4] == day.times.searchsorted(345):
        return trade, "morning"
    return trade, "stop" if stopped(day, trade) else "scheduled"


def close_mark(q, b, side, entry):
    quote = int(q.close[b])+(int(q.spread[b]) if side < 0 else 0)
    return (side*(quote-entry)-10)*20-400


def recovery(close, b, exit_index, side, peak):
    """First return, even if the other boundary won earlier. Exit-bar close is too late."""
    hits = np.flatnonzero(side*(close[b+1:]-peak) >= 0)
    if not len(hits):
        return None, None
    at = b+1+int(hits[0])
    return ("held" if at < exit_index else "after"), at


def boundary_mark(q, b, exit_index, event, entry):
    """Revalue only if the original order survived the first equidistant close."""
    if event["end"] not in ("extend", "recover"):
        return None
    i = b+event["elapsed"]
    if i >= exit_index:
        return None
    return close_mark(q, i, event["side"], entry)


def attribute(day, trade, fill, event):
    q, t = day.q, day.times
    actual, reason = exit_trade(day, trade, fill["balance"])
    k, side, entry, _, j = actual[:5]
    b = q.stamps.index(event["bar"])
    if (not k <= b < j or fill["ounces"] != 20 or side != fill["side"] or
            side != event["side"] or fill["exit"] != q.stamps[j] or net(actual) != fill["pnl"]):
        return None
    marked = close_mark(q, b, side, entry)
    if marked != actual[7][b-k]:
        return None
    a = b-event["b"]
    if a < 0 or t[b]-t[a] != b-a:
        return None
    prefix = list(setups(q.op[a:b+1], q.close[a:b+1], t[a:b+1], event["unit"]))
    if not prefix or any(event[key] != v for key, v in prefix[-1].items()):
        return None
    gaps = np.flatnonzero(np.diff(t[b:day.cutoff]) != 1)
    z = b+1+int(gaps[0]) if len(gaps) else day.cutoff
    limit = "gap" if len(gaps) else "cutoff"
    outcome = resolve(q.op[a:z], q.close[a:z], event, limit)
    if any(event[key] != v for key, v in outcome.items()):
        return None
    returned, at = recovery(q.close[:z], b, j, side, event["peak"])
    path = event["end"]
    if path == "recover":
        path = "recover_"+returned
    second = boundary_mark(q, b, j, event, entry)
    if second is not None and second != actual[7][b+event["elapsed"]-k]:
        return None
    delta = fill["pnl"]-marked
    return dict(**fill, bar=event["bar"], year=event["bar"][:4], reason=reason, path=path,
                recovery=returned or limit, returned_at=q.stamps[at] if at is not None else None,
                boundary_bar=q.stamps[b+event["elapsed"]] if second is not None else None,
                boundary_mark=second, after_boundary=fill["pnl"]-second if second is not None else None,
                remaining_gap=bool(t[j]-t[b] != j-b), mark=marked, delta=delta,
                mark_sign="gain" if marked > 0 else "loss" if marked < 0 else "flat",
                profile=event["group"], entry_price=entry, exit_price=actual[5]-10*side,
                trigger_met=reason == "target_signal" and fill["balance"]+fill["pnl"] >= TARGET)


def describe(rows):
    changes = [r["delta"] for r in rows]
    daily = Counter()
    for r in rows:
        daily[r["bar"][:10]] += r["delta"]
    best = daily.most_common(5)
    return dict(n=len(rows), days=len(daily), accounts=len({r["account"] for r in rows}),
                marked=sum(r["mark"] for r in rows), closed=sum(r["pnl"] for r in rows),
                delta=sum(changes), mean=mean(changes) if changes else None,
                median=median(changes) if changes else None, improved=sum(v > 0 for v in changes),
                worsened=sum(v < 0 for v in changes), gains=sum(max(v, 0) for v in changes),
                erosion=sum(min(v, 0) for v in changes), top_days=best,
                ex_top5=sum(changes)-sum(v for _, v in best),
                lost_profit=sum(r["mark"] > 0 and r["pnl"] < 0 for r in rows))


def summary(rows):
    out = dict(all=describe(rows), continuous=describe([r for r in rows if not r["remaining_gap"]]))
    for key in ("year", "status", "reason", "path", "recovery", "mark_sign", "profile"):
        out[key] = {v: describe([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    out["after_boundary"] = {}
    for path in ("extend", "recover_held"):
        active = [dict(r, mark=r["boundary_mark"], delta=r["after_boundary"])
                  for r in rows if r["path"] == path and r["boundary_mark"] is not None]
        out["after_boundary"][path] = describe(active)
        out["after_boundary"][path]["by_year"] = {
            year: describe([r for r in active if r["year"] == year]) for year in out["year"]}
    out["profit_to_loss"] = describe([r for r in rows if r["mark"] > 0 > r["pnl"]])
    out["extended_then_recovered"] = describe([r for r in rows if r["path"] == "extend"
                                              and r["recovery"] == "held"])
    out["timeout_loss"] = describe([r for r in rows if r["status"] == "failed_timeout"
                                    and r["account_net"] < 0])
    out["timeout_nonnegative"] = describe([r for r in rows if r["status"] == "failed_timeout"
                                           and r["account_net"] >= 0])
    return out


def main():
    positions = json.loads((ROOT/"retrace_positions.json").read_text(encoding="utf-8"))
    events = json.loads((ROOT/"retrace_profile.json").read_text(encoding="utf-8"))["rows"]
    baseline = json.loads(SOURCE.read_text(encoding="utf-8"))
    reference = json.loads((ROOT/"spread_recovery.json").read_text(encoding="utf-8"))
    book = json.loads((ROOT/reference["accounts"]).read_text(encoding="utf-8"))["base-0-0"]
    indexed = accounts(positions["fills"], book)
    if not indexed:
        print("Account reconciliation failed")
        return
    days = defaultdict(list)
    for name, group in positions["rows"].items():
        for entry, event in first_events(group, events[name]).items():
            days[entry[:10]].append((name, entry, event))
    index = quote_index()
    rows = {name: [] for name in events}
    for date, items in sorted(days.items()):
        day = get_day(date, index)
        base = prepare(day, baseline[date])
        trades = {day.q.stamps[t[0]]: t for t in base or () if t is not None}
        for name, entry, event in sorted(items, key=lambda item: item[1]):
            row = (attribute(day, trades[entry], indexed[entry], event)
                   if entry in trades and entry in indexed else None)
            if row is None:
                print("Event or execution mismatch", name, entry)
                return
            rows[name].append(row)
    report = {key: summary(group) for key, group in rows.items()}
    print(save("retrace_attribution", dict(report=report, rows=rows)))
    for key, result in report.items():
        print(key, result["all"])


if __name__ == "__main__":
    main()
