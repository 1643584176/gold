"""Audit each realised settlement and isolate common entries in the day-share test."""
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np

from .m1_accounts import TARGET, Trace
from .m1_day_profit import MODES, share
from .m1_fixed_clock import read, write
from .m1_market import get_day, parse_start


def verify(day, t, loc, opening, goal, mode):
    """Reprice using bid/ask quotes through the exit open, before later extremes."""
    q, s = day.q, t["side"]
    k, j = loc[t["entry"]], loc[t["exit"]]
    entry = int(q.op[k])+(int(q.spread[k-1]) if s > 0 else 0)+s*10
    price = int(q.op[j])+(int(q.spread[j-1]) if s < 0 else 0)
    if entry != t["price"]:
        return False
    if t["stop"] is not None:
        adverse = q.low[k:j+1] if s > 0 else q.high[k:j+1]+q.spread[k-1:j]
        if np.any(s*(adverse[:-1]-t["stop"]) <= 0):
            return False
    if price-s*10 != t["fill"]:
        if (t["stop"] is None or t["fill"] != t["stop"]-s*10 or
                s*(adverse[-1]-t["stop"]) > 0 or s*(price-t["stop"]) <= 0):
            return False
    info = t.get("profit_rule")
    if not info:
        return True
    if info["goal"] != goal or info["remaining"] != TARGET-opening or t["ounces"] != 20:
        return False
    if "settled" in info:
        return t["balance"]-opening >= goal
    done = t["balance"]-t["pnl"]-opening
    if done != info["before"] or q.stamps[j-1] != info["decision"]:
        return False
    reached = False
    for i in range(k, j):
        mark = int(q.close[i])+(int(q.spread[i]) if s < 0 else 0)
        value = done+(s*(mark-entry)-30)*20
        if not reached and value >= goal:
            if q.stamps[i] != info["trigger"]:
                return False
            reached = True
        if reached and (mode == "bank" or value <= 0):
            return i == j-1 and price-s*10 == t["fill"]
    return False


def review(period):
    name = f"day_profit_{period}_0"
    idx = read("quote_index")["days"]
    logs, books, stats = [read(name+"_"+key) for key in ("trades", "books", "summary")]
    dates = defaultdict(list)
    for m in MODES:
        pos = 0
        key = m+"-0-0"
        if any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:])):
            return None
        for account, count in zip(*books[key][:2], strict=True):
            trace = Trace(account)
            for t in logs[m][pos:pos+account[7]]:
                dates[t["entry"][:10]].append((m, t, trace, count))
            pos += account[7]
        if pos != len(logs[m]):
            return None
    totals, traces = defaultdict(Counter), {}
    for d, entries in sorted(dates.items()):
        day = get_day(d, idx)
        loc = {v: i for i, v in enumerate(day.q.stamps)}
        opened = {}
        for m, t, trace, count in entries:
            start = parse_start(trace.account[0])
            due = start.replace(hour=0, minute=0)+timedelta(days=14)
            opening = opened.setdefault(m, trace.balance)
            goal = share(parse_start(d), due, opening)
            if not verify(day, t, loc, opening, goal, m) or not trace.add(day, loc, t):
                print("Mismatch", m, t)
                return None
            traces[m, trace.account[0]] = trace, count
    for (m, _), (trace, days) in traces.items():
        info = trace.result()
        if info is None or len(info["days"]) != days:
            return None
        v = totals[m]
        v["daily"] = max(v["daily"], info["daily"])
        v["gaps"] += len(info["gaps"])
        v["trades"] += info["trades"]
    original = {t["entry"]: t for t in logs["base"]}
    summary = {}
    for m in MODES:
        key = m+"-0-0"
        if any(totals[m][k] != stats[key][k] for k in ("daily", "gaps")):
            return None
        changed, data = [], Counter()
        for t in logs[m]:
            if "profit_rule" not in t:
                continue
            prior = original.get(t["entry"])
            data["interventions"] += 1
            if (not prior or any(prior[k] != t[k] for k in ("price", "side", "ounces"))
                    or prior["exit"] <= t["exit"]):
                continue
            diff = t["pnl"]-prior["pnl"]
            group = "saved" if diff > 0 else "missed" if diff < 0 else "equal"
            data[group] += 1
            data[group+"_pnl"] += diff
            data["banked"] += t["pnl"]
            data["original"] += prior["pnl"]
            changed.append(dict(entry=t["entry"], start=t["price"], new=t["exit"],
                                new_pnl=t["pnl"], old=prior["exit"], old_pnl=prior["pnl"], diff=diff))
        data["other_delta"] = stats[key]["delta"]-(data["banked"]-data["original"])
        summary[m] = dict(audit=totals[m], effects=data, changed=sorted(changed, key=lambda r: r["diff"]))
    write(name+"_review", summary)
    return period


if __name__ == "__main__":
    print([review(period) for period in ("early", "main")])
