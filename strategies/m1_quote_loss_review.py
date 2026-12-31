"""Reveal the 45 minutes after matched losses. No exits or orders are generated."""
from collections import Counter
from statistics import mean, median

import numpy as np

from .m1_fixed_clock import read, write
from .m1_quote_loss_pairs import FROZEN, LIMITS
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def reveal(day, row):
    k, s, entry = row["k"], row["side"], row["price"]
    q = day.q
    if (day.date != row["day"] or k+60 > day.cutoff or k+60 >= len(q.op)
            or day.times[k+60]-day.times[k] != 60 or q.stamps[k+15] != row["check"]
            or entry != int(q.op[k])+(int(q.spread[k-1]) if s == 1 else 0)):
        return None
    ask = q.spread[k:k+60] if s < 0 else 0
    net = s*(q.op[k+1:k+61]+ask-entry)-40
    close = s*(q.close[k:k+60]+ask-entry)-40
    # As in m1_execution.order, intrabar Ask uses the previous closed spread.
    adverse = q.low[k+15:k+60] if s > 0 else q.high[k+15:k+60]+q.spread[k+14:k+59]
    if net[:15].tolist() != row["path"] or int(net[14]) != row["now"]:
        return None
    return dict(net=net[15:].tolist(), close=close[15:].tolist(),
                extreme=(s*(adverse-entry)-40).tolist())


def follow(path, now, offset=0):
    """Nonrecoveries stay in the adverse-move and endpoint denominators."""
    prices = [v+offset for v in path["net"]]
    start = now+offset
    first = next((i for i, v in enumerate(prices, 1) if v > 0), None)
    confirmed = next((i for i, (v, c) in enumerate(zip(prices, path["close"], strict=True), 1)
                      if c+offset > 0 and v > 0), None)
    worst = min([start]+prices[:first])
    intrabar = min([worst]+[v+offset for v in path["extreme"][:first]])
    return dict(first=first, recovered=first is not None, confirmed=confirmed is not None,
                adverse=start-worst, recovers_first=first is not None and worst > 2*start,
                intrabar=start-intrabar, before_double=first is not None and intrabar > 2*start,
                finish=prices[-1], green=prices[-1] > 0, change=prices[-1]-start)


def stats(rows):
    times = [v["first"] for v in rows if v["recovered"]]
    return dict(n=len(rows), recovered=len(times), minutes=median(times) if times else None,
                confirmed=sum(v["confirmed"] for v in rows), green=sum(v["green"] for v in rows),
                first=sum(v["recovers_first"] for v in rows),
                adverse=median(v["adverse"] for v in rows),
                adverse_mean=mean(v["adverse"] for v in rows),
                adverse90=float(np.percentile([v["adverse"] for v in rows], 90)),
                intrabar=median(v["intrabar"] for v in rows),
                intrabar90=float(np.percentile([v["intrabar"] for v in rows], 90)),
                before_double=sum(v["before_double"] for v in rows),
                change=mean(v["change"] for v in rows), finish=mean(v["finish"] for v in rows))


def compare(pairs, rows, paths, align=False):
    if not pairs:
        return dict(n=0)
    left, right = [], []
    for p in pairs:
        a, b = p["never"], p["gave_back"]
        equal = min(rows[a]["now"], rows[b]["now"])
        for key, group in ((a, left), (b, right)):
            now = rows[key]["now"]
            group.append(follow(paths[key], now, equal-now if align else 0))
    both = list(zip(left, right, strict=True))
    diff = [b["change"]-a["change"] for a, b in both]
    return dict(n=len(both), never=stats(left), gave_back=stats(right),
                recoveries=Counter(f'{int(a["recovered"])}{int(b["recovered"])}' for a, b in both),
                green=Counter(f'{int(a["green"])}{int(b["green"])}' for a, b in both),
                adverse=median(b["adverse"]-a["adverse"] for a, b in both),
                adverse_smaller=sum(b["adverse"] < a["adverse"] for a, b in both),
                adverse_larger=sum(b["adverse"] > a["adverse"] for a, b in both),
                change=mean(diff), median_change=median(diff))


def run():
    data = read(FROZEN)
    if tuple(data["period"]) != PERIOD or data["limits"] != LIMITS:
        return None
    rows, pairs, days = data["available"], data["pairs"], sessions()
    paths = {}
    for p in pairs:
        for label in ("never", "gave_back"):
            key = p[label]
            row = rows[key]
            if key in paths or row["group"] != label:
                return None
            path = reveal(days[row["day"]], row)
            if path is None:
                return None
            paths[key] = path
    results = {}
    for year in ("", "2025", "2026"):
        subset = [p for p in pairs if p["never"].startswith(year)]
        tight = [p for p in subset if abs(rows[p["never"]]["now"]-rows[p["gave_back"]]["now"])
                 <= LIMITS["tight"]]
        results[year or "all"] = dict(main=compare(subset, rows, paths),
            tight=compare(tight, rows, paths), equal_start=compare(subset, rows, paths, True))
    return write("quote_loss_review_recent", dict(period=PERIOD, results=results, paths=paths))


if __name__ == "__main__":
    print(run())
