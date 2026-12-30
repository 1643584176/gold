"""Attribute the two clock changes and reprice eligible, still-live morning ideas."""
from collections import deque
from datetime import timedelta

import numpy as np

from .m1_baseline import generate
from .m1_clock_audit import read
from .m1_clock_replay import PERIODS, replay
from .m1_execution import anchored, annotated, cut, net, order, stop_distance, valid
from .m1_ftmo_breaks import CALENDAR
from .m1_idle_swing import prepare
from .m1_market import get_day, parse_start, prefix, quote_index
from .m1_platform_clock import decision_day, eligible, shift
from .m1_recover31 import paired
from .m1_setup import active, displacement, impulse, permitted, span
from .m1_utc_market import build_index, utc_day, utc_stamp, write


def isolate():
    """Legacy-only diagnostic. Suppress pre-midnight signals, keep all other old rules."""
    index = quote_index()
    source = read("legacy_main_plans")
    days = {d: get_day(d, index) for d in source}
    filtered = {d: {key: [t for t in seq if utc_stamp(t[0])[:10] == d]
                    for key, seq in row.items()} for d, row in source.items()}
    if any(not seq for row in filtered.values() for seq in row.values()):
        return None
    write("no_premarket_plans", filtered)
    return replay(days, filtered, "2020-01-01", "no_premarket")


def paper_entry(view, prior, enabled, dip_enabled):
    """Regenerate only pre-boundary decisions from completed bars and prior sessions."""
    slot = impulse(view, prior) if enabled and prior is not None else None
    if dip_enabled:
        dip = displacement(view, 6, units=10)
        if dip and dip[1] == -1 and (not slot or dip[0] < slot[0]):
            slot = dip[0], 1
    return slot


def live_stop(view, slot):
    """No data from the opening minute or later. Do not assume a stop survived a hole."""
    i, side = slot
    q = view.q
    if i >= len(q.op) or view.times[-1]-view.times[i] != len(q.op)-i:
        return None, "gap"
    level = int(q.close[i-1])-side*stop_distance(q.close[i-1])
    if side < 0:
        level += int(q.spread[i-1])
    extreme = q.low[i:] if side > 0 else q.high[i:]+q.spread[i-1:-1]
    if np.any(side*(extreme-level) <= 0):
        return None, "stopped"
    return level, "live"


def morning_trade(day, pos, side, stop, mode):
    """Price at the first permitted opening, retaining the original invalidation test."""
    if (pos <= 0 or pos >= day.cutoff or day.times[pos] >= 345 or
            day.times[pos]-day.times[pos-1] != 1 or
            CALENDAR.phase(day.q.stamps[pos]) != "open"):
        return None
    old = anchored(day, pos, side, stop)
    if old is None:
        return None
    trade = old if mode == "carry" else order(day, pos, side)
    if not valid(trade):
        return None
    end = min(day.cutoff, int(day.times.searchsorted(345)))
    return cut(trade, end) if trade[4] >= end else trade


def candidates(days, start, period, mode):
    source = read("platform_"+period+"_plans")
    blocked = read("platform_"+period+"_blocked")
    history, ranges = deque(maxlen=20), deque(maxlen=20)
    prior, events, plans = None, {}, {}
    for date, day in days.items():
        if date < start:
            continue
        base = prepare(day, source[date])
        if not base:
            return None
        boundary = shift(date)
        k = int(day.times.searchsorted(boundary))
        signal = paper_entry(prefix(day, k), prior, permitted(history, False),
                             active(ranges)) if k else None
        if signal and signal[0] >= k:
            signal = None
        expected = blocked.get(date)
        if bool(signal) != bool(expected) or (signal and (
                day.q.stamps[signal[0]] != expected[0] or signal[1] != expected[2])):
            print("Pre-market prefix mismatch", date, signal, expected)
            return None
        plans[date] = source[date]
        if signal:
            stop, state = live_stop(prefix(day, k), signal)
            event = events[date] = dict(signal=expected[0], side=signal[1], state=state,
                                        first=day.q.stamps[k], stop=stop)
            if stop is not None:
                trade = morning_trade(day, k, signal[1], stop, mode)
                if trade is None:
                    event["state"] = "unavailable"
                elif trade[4] >= base[0][0]:
                    print("Conflicting morning order", date)
                    return None
                else:
                    event.update(exit=day.q.stamps[trade[4]], pnl=net(trade), actual_stop=trade[3])
                    plans[date] = {"both": [list(t) for t in annotated(day, (trade, *base))]}
        # Update the frozen signal model only after today's decision. Its paper
        # history includes impulse trades even on days when the gate was off.
        slot = impulse(day, prior) if prior is not None else None
        if slot:
            tr = order(day, *slot)
            if valid(tr):
                end = min(day.cutoff, int(day.times.searchsorted(345)))
                history.append(net(cut(tr, end) if tr[4] >= end else tr))
        prior = int(day.q.close[-1])
        ranges.append(span(day))
    return plans, events


def run(mode):
    index = build_index()
    if not index or index != read("index"):
        return
    for period, warmup, start, end in PERIODS:
        days, prior = {}, None
        since = (parse_start(warmup)-timedelta(days=1)).date().isoformat()
        for d in index:
            if since <= d < end:
                day = utc_day(d, index)
                if day.cutoff and d >= warmup:
                    days[d] = decision_day(day, prior, "platform")
                prior = day
        if mode == "verify":
            rows = generate(days.values(), start=start)
            plans = {d: eligible(days[d], row) for d, row in rows.items()}
            if plans != read("platform_"+period+"_plans"):
                print("Reference mismatch", period)
                return
        else:
            result = candidates(days, start, period, mode)
            if not result:
                return
            plans, events = result
        name = mode+"_"+period
        daily = replay(days, plans, start, name)
        if not daily:
            return
        ref = "platform_"+period
        if mode == "verify":
            print("Matched", period, [read(name+s) == read(ref+s)
                                       for s in ("_books", "_windows", "_trades")], flush=True)
            continue
        baseline = read(ref+"_books")["base-0-0"][-1]
        actual = {t["entry"]: t for t in read(name+"_trades")}
        for event in events.values():
            if "exit" in event:
                event["fill"] = actual.get(event["first"])
        write(name+"_plans", plans)
        write(name+"_events", dict(events=events, comparison=paired(baseline, daily)))
    return True


if __name__ == "__main__":
    import sys
    for choice in sys.argv[1:] or ["isolate", "verify", "carry", "restart"]:
        if choice == "isolate":
            if not isolate():
                break
        elif choice not in ("verify", "carry", "restart") or not run(choice):
            break
