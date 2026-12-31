"""Opportunity ceilings, independent passages and same-level pairs. No strategy optimization."""
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .m1_chain_replay import allowed
from .m1_entry_replay import starts
from .m1_fixed_clock import read, write
from .m1_pass_capacity import unlimited
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_ten_capacity_audit import evaluate


def best(buy, sell, flags):
    """Backward check, including one-sided entry permissions. Reversal at an open is free in time."""
    cash = 0
    ask = bid = -10**12
    for a, b, mark in zip(reversed(buy), reversed(sell), reversed(flags), strict=True):
        if mark in (1, 2):
            cash = max(cash, bid-a)
        if mark in (-1, 2):
            cash = max(cash, ask+b)
        ask, bid = max(ask, cash-a), max(bid, cash+b)
    return cash


def capacity(days, signals):
    data = {}
    for d, day in days.items():
        n = day.cutoff
        sell = day.q.op[1:n+1]-20
        buy = sell+day.q.spread[:n]+40
        a, b = buy.tolist(), sell.tolist()
        day_caps = {}
        for key in ("together", "direct", "advance", "repeat", "neutral"):
            flags = [0]*n
            for r in signals[d]:
                if key in ("together", "direct") or allowed(key, r):
                    flags[r["next_index"]-1] = r["side"] if key == "direct" else 2
            amount = unlimited(buy, sell, flags)
            if amount != best(a, b, flags):
                return None
            day_caps[key] = 20*amount
        if max(day_caps.values()) != day_caps["together"]:
            return None
        data[d] = day_caps
    minutes = starts(days, signals, data)
    limits = {key: evaluate(data, PERIOD[2], key) for key in next(iter(data.values()))}
    if not all(limits.values()) or not minutes:
        return None
    for key, ledger in read("level_chain_recent_0_books").items():
        mode = key.split("-")[0]
        kind = dict(all="direct", reverse="together").get(mode, mode)
        if mode != "base" and any(p > data[d][kind] for d, p in ledger[-1].items()):
            return None
    return dict(days=data, limits=limits, minutes=minutes)


def separate(rows):
    """Do not let a new outcome start during an unresolved observation."""
    taken = []
    until = ""
    for r in rows:
        if r["signal"] > until:
            taken.append(r)
            until = r["net_at"]
    return taken


def comparison(rows, draws=5000):
    """Resample calendar weeks jointly for the difference of pooled directional shares."""
    by_week = defaultdict(lambda: [0]*4)
    for row in rows:
        if row["kind"] not in ("advance", "repeat") or row["net"] not in ("same", "against"):
            continue
        d = date.fromisoformat(row["signal"][:10])
        week = d-timedelta(days=d.weekday())
        key = 2*int(row["kind"] == "repeat")+int(row["net"] == "against")
        by_week[week][key] += 1
    if not by_week:
        return None
    matrix = np.array(list(by_week.values()))
    rng = np.random.default_rng(20261230)
    samples = rng.integers(0, len(matrix), size=(draws, len(matrix)))
    counts = matrix[samples].sum(axis=1)
    mask = (counts[:, :2].sum(axis=1) > 0) & (counts[:, 2:].sum(axis=1) > 0)
    if not mask.any():
        return None
    a, b, c, d = counts[mask].T
    delta = 100*(a/(a+b)-c/(c+d))
    total = matrix.sum(axis=0)
    p, q, x, y = total
    return dict(weeks=len(matrix), counts=total.tolist(), delta=float(100*(p/(p+q)-x/(x+y))),
                band=np.percentile(delta, [2.5, 97.5]).tolist())


def run():
    signals = read("level_chain_recent_signals")
    book = read("level_chain_recent_observations")
    if any(tuple(r["period"]) != PERIOD for r in (signals, book)):
        return None
    rows = book["events"]
    direct = {r["signal"]: r for r in rows if r["kind"] == "advance"}
    pairs = []
    for b in rows:
        if b["kind"] != "repeat" or b["prior_at"] not in direct:
            continue
        a = direct[b["prior_at"]]
        if a["level"] != b["level"] or a["side"] != b["side"]:
            return None
        if (a["net_at"] < b["signal"] and a["net"] in ("same", "against")
                and b["net"] in ("same", "against")):
            pairs.append(dict(first=a["signal"], repeat=b["signal"], level=b["level"],
                              outcomes=[a["net"], b["net"]]))
    print("Pairs", Counter(tuple(a["outcomes"]) for a in pairs))
    groups = {}
    for label, records in (("all", rows), ("neutral", [r for r in rows if not r["major"]])):
        clean = separate(records)
        groups[label] = dict(all=comparison(records), separate=comparison(clean),
                             separate_count=len(clean), separate_signals=[r["signal"] for r in clean])
        print(label, len(clean), groups[label]["all"], groups[label]["separate"], flush=True)
    caps = capacity(sessions(), signals["days"])
    if not caps:
        return None
    for m, v in caps["limits"].items():
        print(m, v["bound"]["offsets"][0])
    print("Minute starts", caps["minutes"])
    return write("level_chain_recent_audit", dict(period=PERIOD, groups=groups, pairs=pairs, capacity=caps))


if __name__ == "__main__":
    print(run())
