"""Check UTC regrouping, market closures, event alignment and the recalibrated plan."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from .m1_accounts import PRAGUE
from .m1_entry_payoff import first_touch
from .m1_execution import net
from .m1_ftmo_breaks import CALENDAR
from .m1_idle_swing import prepare
from .m1_macro_events import NY, SERVER, clock, releases, window
from .m1_market import parse_start
from .m1_swing_context import completed
from .m1_utc_market import COMMON, OUTPUT, capped, deadline, utc_day, utc_stamp, write


def read(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def components(fills):
    amounts, counts, regular = Counter(), Counter(), Counter()
    for t in fills:
        date = t["entry"][:10]
        if t["ounces"] == 1:
            leg = "micro"
        elif t["entry"][11:16] < "06:00":
            leg = "early"
        else:
            regular[date] += 1
            leg = str(regular[date])
        amounts[leg] += t["pnl"]
        counts[leg] += 1
    return dict(count=counts, pnl=amounts)


def check_buckets(day, width, past):
    """Independent running 20-close sum. A hole must not publish a bucket early."""
    values, after = completed(day.times, day.q.close, width, past)
    ends = {}
    for minute, price in zip(day.times.tolist(), day.q.close.tolist()):
        ends[(minute//width+1)*width] = price
    ref = past.copy()
    last = 0
    for end, close in ends.items():
        i = int(day.times.searchsorted(end-1))
        expected = sum(ref) if len(ref) == 20 else 0
        if np.any(values[last:i] != expected):
            return None
        ref = (ref+[close])[-20:]
        last = i
    if after != ref or np.any(values[last:] != (sum(ref) if len(ref) == 20 else 0)):
        return None
    return after


def coverage(day, parts):
    date, t = day.date, day.times
    limit = deadline(date)
    cutoff = int(t.searchsorted(limit))
    if cutoff != day.cutoff or np.any(np.diff(t) <= 0):
        return None
    # Confirm the local -> UTC mapping independently at the edges of every segment.
    k = 0
    for _, _, count, raw_date in parts:
        for j in (k, k+count-1):
            utc = parse_start(day.q.stamps[j])
            wall = utc.astimezone(SERVER)
            if (wall.date().isoformat() != raw_date or
                    utc_stamp(wall.replace(tzinfo=timezone.utc).isoformat()) != day.q.stamps[j]):
                return None
        k += count
    stamp = parse_start(date)+timedelta(hours=12)
    gap = np.flatnonzero(np.diff(t) > 1)
    local_midnight = (stamp.astimezone(PRAGUE)+timedelta(days=1)).replace(hour=0, minute=0)
    midnight = clock(local_midnight, timezone.utc)
    return dict(first=int(t[0]), last=int(t[-1]), minutes=len(t), parts=len(parts),
                gaps=[[int(t[j]), int(t[j+1])] for j in gap], hard=limit,
                planned=min(limit, COMMON), prague=midnight,
                offset=int(stamp.astimezone(SERVER).utcoffset().total_seconds()/3600),
                ny_dst=bool(stamp.astimezone(NY).dst()), weekday=stamp.weekday(),
                original=int(t[cutoff]) if cutoff < len(t) else None,
                common=int(t[capped(day).cutoff]) if capped(day).cutoff < len(t) else None)


def event_record(day, instant, series, fills, outcome):
    at = instant.astimezone(timezone.utc).isoformat()
    minute = clock(instant, timezone.utc)
    def amplitude(t):
        bar = window(day, t, 1)
        return bar["bps"] if bar else None
    # Reverse the raw-label reading for an exact comparison on the corrected view.
    raw_label = instant.astimezone(timezone.utc).replace(tzinfo=SERVER)
    wrong = clock(raw_label, timezone.utc)
    fixed3 = clock(raw_label+timedelta(hours=3), timezone.utc)
    position = [t for t in fills if t["entry"] < at <= t["exit"]]
    touch = outcome.get("touch")
    return dict(series=series, utc=at, bps=amplitude(minute), raw=amplitude(wrong),
                fixed3=amplitude(fixed3),
                held=bool(position), exiting=bool(position and position[0]["exit"] == at),
                touched_before=bool(touch and touch["bar"] < at),
                regular_loss=outcome.get("net", 0) < 0)


def outcome(day, row):
    base = prepare(day, row)
    if not base:
        return None
    regular = base[int(day.times[base[0][0]] < 360):]
    _, side, price, stop = regular[0][:4]
    risk = (side*(price-stop)+30)*20
    return dict(risk=risk, net=sum(map(net, regular)),
                touch=first_touch(day.q.stamps, regular, risk))


def audit():
    index = read("index")
    plans, fills, events = {}, defaultdict(list), defaultdict(list)
    for period in ("early", "main"):
        plans.update(read("utc_"+period+"_plans"))
        for t in read("utc_"+period+"_trades"):
            fills[t["entry"][:10]].append(t)
    for series, stamp, _ in releases():
        events[stamp.astimezone(timezone.utc).date().isoformat()].append((series, stamp))
    # Federal Reserve March statements during US/European DST mismatch, all at 14:00 EDT.
    for date in ("2017-03-15", "2018-03-21", "2019-03-20"):
        events[date].append(("March", datetime.fromisoformat(date+"T14:00").replace(tzinfo=NY)))
    buckets, coverage_rows, observations, checks, holidays = {60: [], 240: []}, {}, {}, [], {}
    for date, parts in index.items():
        day = utc_day(date, index)
        record = coverage(day, parts) if day else None
        if record is None:
            print("Inconsistent UTC index or session", date)
            return None
        for width in buckets:
            buckets[width] = check_buckets(day, width, buckets[width])
            if buckets[width] is None:
                print("Bucket mismatch", date, width)
                return None
        coverage_rows[date] = record
        if date < "2017":
            continue
        if (day.cutoff > 0) != (date in plans):
            print("Unmatched trading date", date)
            return None
        if date in plans:
            observations[date] = outcome(capped(day), plans[date])
            if not observations[date]:
                return None
            for fill in fills[date]:
                if (fill["exit"] > day.q.stamps[capped(day).cutoff] or
                        CALENDAR.phase(fill["entry"]) != "open" or
                        CALENDAR.phase(fill["exit"]) == "closed"):
                    print("Trade outside session", date)
                    return None
        for series, instant in events.get(date, ()):
            checks.append(event_record(day, instant, series, fills[date], observations.get(date, {})))
        for _, close, end in CALENDAR.periods:
            if close.date().isoformat() == date and close.hour:
                minute = clock(close, timezone.utc)
                blocked = [s for s in day.q.stamps if close.isoformat() <= s < end.isoformat()]
                holidays[date] = dict(close=minute, blocked=len(blocked), last=blocked[-1] if blocked else None,
                                      flatten=record["common"], trades=fills[date])
    breakdown = {name: components(read(name+"_trades")) for name in ("utc_main", "raw_main")}
    missing = sorted(set(events)-set(index))
    return write("audit", dict(coverage=coverage_rows, plans=observations, events=checks,
                               missing=missing, holidays=holidays, breakdown=breakdown))


if __name__ == "__main__":
    print(audit())
