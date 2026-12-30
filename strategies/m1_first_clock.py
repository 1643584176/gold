"""Race two frozen regular signal streams without requiring later agreement."""
from collections import Counter
from datetime import timedelta

from .m1_clock_audit import read
from .m1_clock_replay import PERIODS, replay
from .m1_execution import annotated
from .m1_idle_swing import prepare
from .m1_market import parse_start
from .m1_platform_clock import decision_day
from .m1_recover31 import paired
from .m1_utc_market import build_index, capped, utc_day, write


def winner(first, other, now):
    """A tie goes to the platform. Later signals cannot change the decision."""
    if first is not None and first <= now and (other is None or first <= other):
        return "platform"
    if other is not None and other <= now:
        return "utc"
    return None


def select(day, platform, utc, alternative):
    base = prepare(day, platform)
    second = prepare(utc, alternative)
    if not base or not second:
        return None
    off = int(day.times[base[0][0]] < 360)
    alt = int(utc.times[second[0][0]] < 360)
    first = day.q.stamps[base[off][0]]
    other = utc.q.stamps[second[alt][0]]
    opening = min(first, other)
    which = winner(first, other, opening)
    if winner(first if first <= opening else None, other if other <= opening else None, opening) != which:
        return None
    if which == "platform":
        return platform, dict(source=which, opening=opening)
    # The selected stream owns all retries. Rebuild on the common quotes, verifying
    # entry, stop, exit and P&L. Keep the already executed platform morning leg.
    if off and day.q.stamps[base[0][4]] >= opening:
        return None
    entries = list(annotated(day, base[:off]))+list(annotated(utc, second[alt:]))
    row = {"both": [list(t) for t in entries]}
    actual = prepare(day, row)
    if not actual or any(t[4] > day.cutoff for t in actual):
        return None
    return row, dict(source=which, opening=opening)


def run():
    index = build_index()
    if not index or index != read("index"):
        return
    for period, _, start, end in PERIODS:
        reference = read("platform_"+period+"_plans")
        alternative = read("utc_"+period+"_plans")
        since = (parse_start(start)-timedelta(days=1)).date().isoformat()
        plans, days, events, previous = {}, {}, {}, None
        for date in index:
            if not since <= date < end:
                continue
            raw = utc_day(date, index)
            if date in reference:
                day = decision_day(raw, previous, "platform")
                result = select(day, reference[date], capped(raw), alternative[date])
                if not result:
                    print("Unmatched entry", date)
                    return
                days[date] = day
                plans[date], events[date] = result
            previous = raw
        if plans.keys() != reference.keys() or plans.keys() != alternative.keys():
            return
        name = "first_clock_"+period
        daily = replay(days, plans, start, name)
        if not daily:
            return
        trades = {t["entry"]: t for t in read(name+"_trades")}
        baseline = read("platform_"+period+"_books")["base-0-0"][-1]
        for d, event in events.items():
            event["fill"] = trades.get(event["opening"])
            event["delta"] = daily[d]-baseline[d]
        write(name+"_plans", plans)
        write(name+"_events", dict(events=events, comparison=paired(baseline, daily),
                                   signals=Counter(r["source"] for r in events.values())))
    return True


if __name__ == "__main__":
    print(run())
