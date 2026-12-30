"""Regenerate the 2020-2026 reference orders from M1 quotes and past sessions."""
from collections import deque
from datetime import date

import numpy as np

from .m1_market import get_day, prefix, quote_index, save
from .m1_execution import anchored, annotated, diagnostic, net, order, stop_distance, valid
from .m1_setup import (History, Timing, active, baseline, buy_dip, extend, observation,
                       original, replace, span)


STEM = "joint_excursion_path_dip_check_2020-01-01_2026-12-24_14"


def alternative(day, base, offset, leg, k, d):
    """Keep earlier trades. Rebuild only the orders following the new decision."""
    if leg == 0:
        return replace(day, base[0] if offset else None, k, d)
    tr = order(day, k, d)
    if not valid(tr):
        return None
    if leg == 1:
        main = extend(day, (base[offset], tr), "third")
        return base[:offset]+main if main else None
    return base[:offset+leg]+(tr,)


def context(day, k, d, width=120, bars=5):
    q, t = day.q, day.times
    start = k-bars-width
    if bars < 1 or width < 1 or start < 0 or t[k]-t[start] != k-start:
        return None
    high = d*(q.high if d > 0 else q.low)[start:k]
    low = d*(q.low if d > 0 else q.high)[start:k]
    edge = int(high[:-bars].max())
    floor = int(low[:-bars].min())
    opening = d*int(q.op[k-bars])
    last = d*int(q.close[k-1])
    r = stop_distance(q.close[k-1])
    if 4*(last-opening) < r:
        return None
    # A wide range alone does not mean that the impulse started far from its low.
    if last > edge and edge-floor < r:
        group = "fresh"
    elif opening-floor >= r or last > edge:
        group = "extended"
    else:
        group = "inside"
    return dict(group=group, risk=r, edge=edge, floor=floor, opening=opening,
                last=last, above=last > edge, failed=int(high[-bars:].max()) > edge >= last)


def leg_context(day, k, d):
    """Find the shortest completed directional move covering a quarter stop."""
    q = day.q
    if not k:
        return None
    last = d*int(q.close[k-1])
    r = stop_distance(q.close[k-1])
    starts = np.flatnonzero(4*(last-d*q.op[:k]) >= r)
    if not starts.size:
        return None
    start = int(starts[-1])
    feature = context(day, k, d, bars=k-start)
    if not feature:
        return None
    travel = int(np.abs(np.diff(d*q.close[start:k], prepend=feature["opening"])).sum())
    feature.update(minutes=k-start, efficient=2*(last-feature["opening"]) >= travel)
    return feature


def quote_after_push(day, k, d, eighths, delay=0):
    """Wait for a move of the same size either way, or the first hour, then enter."""
    q, t = day.q, day.times
    j = np.arange(k, day.cutoff-1)
    risk = stop_distance(q.close[k-1])
    move = d*(q.close[j]-int(q.close[k-1]))
    hits = np.flatnonzero(((8*np.abs(move) >= eighths*risk) | (t[j+1]-t[k] >= 60)) &
                          (t[j+1]-t[j] == 1))
    if not hits.size:
        return None
    return int(j[hits[0]])+1+delay


def delayed(day, base, eighths, delay=0):
    """Keep the stop fixed. If already invalidated, start a fresh regular trade."""
    off = int(day.times[base[0][0]] < 360)
    first = base[off]
    k, d, _, stop, end = first[:5]
    i = quote_after_push(day, k, d, eighths, delay)
    if i is None or i >= day.cutoff:
        return None
    if quote_after_push(prefix(day, i), k, d, eighths, delay) != i:
        return None
    if i <= end:
        entry = anchored(day, i, d, stop)
        if entry is not None:
            if entry[4] != end:
                return None
            return (*base[:off], entry, *base[off+1:])
    fresh = alternative(day, base, off, 0, i, d)
    return tuple(t for t in fresh if t is not None) if fresh else None


def opportunities(day, k, d):
    """Observe a quarter-risk dip, an eighth-risk breakout or a recovery from a dip.

    All orders use the open after the signal. If no trigger came within one hour,
    the plan uses the first available consecutive quote at or after the deadline.
    """
    q, t = day.q, day.times
    j = np.arange(k, day.cutoff-1)
    if not j.size:
        return {}
    start = int(q.close[k-1])
    r = stop_distance(start)
    move = d*(q.close[j]-start)
    worst = np.minimum.accumulate(move)
    dip = 4*move <= -r
    run = 8*move >= r
    turn = (4*worst <= -r) & (8*(move-worst) >= r)
    due = t[j+1]-t[k] >= 60
    fresh = t[j+1]-t[j] == 1
    slots = {}
    for name, event in (("dip", dip), ("break", run), ("race", dip | run),
                        ("recover", turn | run)):
        hits = np.flatnonzero((event | due) & fresh)
        if hits.size:
            n = int(hits[0])
            reason = ("timeout" if not event[n] else "dip" if dip[n] and name in ("dip", "race")
                      else "break" if run[n] else "recover")
            slots[name] = int(j[n])+1, reason
    return slots


def enter(day, base, leg, i, *, fixed=True):
    """Keep unaffected orders. Rebuild downstream signals if a new stop is needed."""
    off = int(day.times[base[0][0]] < 360)
    at = off+leg
    k, d, _, stop, end = base[at][:5]
    if not k < i < day.cutoff:
        return None
    if fixed and i <= end:
        tr = anchored(day, i, d, stop)
        if tr is not None:
            if tr[4] != end:
                return None
            return (*base[:at], tr, *base[at+1:])
    fresh = alternative(day, base, off, leg, i, d)
    if not fresh:
        return None
    return tuple(tr for tr in fresh if tr is not None)


def combine(row, second, *, early=None):
    """Only splice when both plans refer to the same original main stop."""
    main = row["fast4"]
    base = row["base"]
    # The decision clock can differ from the UTC timestamps saved in the ledger.
    cut_at = 1+int(base[0][0][11:16] < "06:00" if early is None else early)
    if (main[cut_at-1][1] != base[cut_at-1][1] or
            [t[:5] for t in main[cut_at:]] != base[cut_at:] or
            [t[:5] for t in second[:cut_at]] != base[:cut_at]):
        return None
    return main[:cut_at]+second[cut_at:]


def adjust(day, trades, history):
    """Decide with prior paper results, append today's observation afterwards."""
    base = [list(t) for t in diagnostic(day, trades)]
    row = {"base": base}
    off = int(day.times[trades[0][0]] < 360)
    k, side = trades[off][:2]
    if day.times[k] < 900:
        feature = leg_context(prefix(day, k), k, side)
        if feature and feature["group"] == "extended" and feature["efficient"]:
            seq = delayed(day, trades, 4)
            if not seq:
                return None
            row["fast4"] = [list(t) for t in annotated(day, seq)]
            row["both"] = row["fast4"]
    if len(trades) > off+1 and day.times[trades[off+1][0]] < 900:
        k, side = trades[off+1][:2]
        event = opportunities(day, k, side).get("race")
        if not event or opportunities(prefix(day, event[0]), k, side).get("race") != event:
            return None
        seq = enter(day, trades, 1, event[0])
        if not seq:
            return None
        if day.date >= "2023-01-01" and len(history) == 20 and sum(history) > max(0, max(history)):
            second = [list(t) for t in annotated(day, seq)]
            row["both"] = combine(row, second, early=off) if "fast4" in row else second
            if not row["both"]:
                return None
        history.append(sum(map(net, seq))-sum(map(net, trades)))
    row.pop("fast4", None)
    return row


def quotes():
    idx = quote_index()
    for stamp in sorted(idx):
        if "2019-10-01" <= stamp < "2026-12-24":
            yield get_day(stamp, idx)


def generate(days=None, *, start="2020-01-01"):
    """Warm up calendar context only. All other histories begin at start."""
    history, timing = History(), Timing(12, 1, True)
    ranges, results = deque(maxlen=20), deque(maxlen=20)
    prior, rows = deque(maxlen=3), {}
    for day in quotes() if days is None else days:
        if day.cutoff == len(day.times):
            if day.date >= start:
                print("Missing liquidation", day.date)
                return None
            continue
        if day.date >= start:
            ref = observation(day, history)
            if not ref or observation(prefix(day, ref[0]), history) != ref:
                print("Signal mismatch", day.date)
                return None
            k, d, _, _, action = ref
            pair = original(day, k, d if action == "follow" else -d, True)
            trades = baseline(day, pair, timing, {day.date: tuple(prior)})
            if trades and active(ranges):
                trades = buy_dip(day, trades, 6)
            if not trades:
                print("Missing plan", day.date)
                return None
            row = adjust(day, tuple(t for t in trades if t is not None), results)
            if not row:
                print("Invalid adjustment", day.date)
                return None
            rows[day.date] = row
            ranges.append(span(day))
        prices = int(day.q.op[0]), int(day.q.close[-1])
        history.close(date.fromisoformat(day.date), *prices)
        prior.append(prices)
    return rows


if __name__ == "__main__":
    paths = generate()
    if paths:
        print(save(STEM, paths))
