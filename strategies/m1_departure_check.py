"""Previous day's departure from the exact intraday pivot. Paired diagnostics only."""
from collections import Counter, defaultdict, deque
from statistics import mean, median

import numpy as np

from .m1_execution import net, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_ten_year import PERIOD
from .m1_vbt_levels import signatures
from .m1_vbt_passage import INPUT, triggers


def departure(prior, price, step):
    """Strict crossings, signed distance in the direction of the most recent one."""
    n = prior.cutoff
    p = prior.q.close[:n]
    adjacent = np.diff(prior.times[:n]) == 1
    through = ((p[:-1] < price) & (p[1:] > price)) | ((p[:-1] > price) & (p[1:] < price))
    hits = np.flatnonzero(through & adjacent)+1
    if not hits.size:
        touched = np.any((prior.q.low[:n] <= price) & (prior.q.high[:n] >= price))
        label = "gap_only" if through.any() else "touch" if touched else "absent"
        return dict(count=0, group=label)
    k = int(hits[-1])
    sign = 1 if p[k] > price else -1
    signed = sign*(p[k:]-price)
    far, end = int(signed.max()), int(signed[-1])
    if not adjacent[k:].all():
        label = "gap_after"
    elif np.any(signed <= 0):
        label = "touch_after"
    elif far < step:
        label = "near"
    elif end < step:
        label = "gave_back"
    else:
        label = "away"
    return dict(count=len(hits), group=label, last=prior.q.stamps[k],
                sign=sign, far=far, end=end)


def outcome(tr):
    gains = np.flatnonzero(tr[7] > 0)
    return dict(net=net(tr), first=int(gains[0]) if gains.size else None,
                peak=int(tr[7].max(initial=0)))


def pairs(events, first=False):
    """Pair in chronological order without replacement, never using P&L to match."""
    pools = defaultdict(lambda: {"near": deque(), "away": deque()})
    matched = []
    for i, row in enumerate(events):
        if (row["group"] not in ("near", "away") or "trend" not in row
                or (first and not row["first"])):
            continue
        key = (row["stamp"][:4], row["side"], row["count"] >= 2,
               row["sign"], int(row["stamp"][11:13])//4)
        pool = pools[key]
        near = row["group"] == "near"
        other = pool["away" if near else "near"]
        if other and events[other[0]]["stamp"][:10] != row["stamp"][:10]:
            j = other.popleft()
            matched.append((i, j) if near else (j, i))
        else:
            pool[row["group"]].append(i)
    by_year = defaultdict(list)
    for i, j in matched:
        def advantage(e):
            return (e["fade"]["net"]-e["trend"]["net"])/(20*e["step"])
        by_year[events[i]["stamp"][:4]].append(advantage(events[i])-advantage(events[j]))
    yearly = {y: dict(n=len(v), mean=mean(v), median=median(v)) for y, v in sorted(by_year.items())}
    return dict(matches=matched, years=yearly)


def run():
    idx, grid = read("quote_index"), read(INPUT)
    if not signatures(FILES) == idx["files"] == grid["files"]:
        return None
    events, prior = [], None
    for d in sorted(idx["days"]):
        if not PERIOD[1] <= d < PERIOD[3]:
            continue
        day = get_day(d, idx["days"])
        if not day.cutoff:
            continue
        if d >= PERIOD[2]:
            group = grid["days"][d]["8"]
            step = group["step"]
            items = [row for row in group["items"] if row[1] == 1]
            for pos, event in enumerate(items):
                k, _, side, pivot, _, _, price, count, _ = event
                view = prefix(day, k)
                if (list(triggers(view, step))[-1:] != [tuple(event[:6])]
                        or view.q.close[pivot] != price or day.times[k] != day.times[k-1]+1):
                    return None
                rec = departure(prior, price, step)
                if rec["count"] != count:
                    return None
                rec.update(stamp=day.q.stamps[k], price=price, step=step, side=side, first=pos == 0)
                trend, fade = order(day, k, side), order(day, k, -side)
                if valid(trend) and valid(fade):
                    rec.update(trend=outcome(trend), fade=outcome(fade))
                events.append(rec)
        prior = day
    if len(events) != grid["counts"]["8_return"]:
        return None
    counts = Counter(e["group"] for e in events)
    print(len(events), counts, "paired sides", sum("trend" in e for e in events))
    return write("ten_departure_check", dict(counts=counts, events=events,
                                             all=pairs(events), first=pairs(events, True)))


if __name__ == "__main__":
    print(run())
