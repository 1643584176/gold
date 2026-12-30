"""Keep MT5 decision hours while enforcing UTC execution and Prague risk boundaries."""
from collections import Counter
from datetime import timedelta

import numpy as np

from .m1_baseline import generate
from .m1_clock_audit import read
from .m1_clock_replay import PERIODS, replay
from .m1_ftmo_breaks import CALENDAR
from .m1_macro_events import SERVER
from .m1_market import CUTOFF_MINUTE, QuoteBlock, parse_start
from .m1_recover31 import paired
from .m1_utc_market import COMMON, build_index, capped, utc_day, write


MODES = ("hours", "platform", "platform_exit")


def shift(date):
    # No DST transition takes place within an eligible weekday in this sample.
    return int((parse_start(date)+timedelta(hours=12)).astimezone(SERVER).utcoffset()
               .total_seconds()//60)


def decision_day(day, previous, mode):
    """Keep real UTC stamps. Only the minute used by the setup is a wall-clock minute."""
    offset = shift(day.date)
    guarded = capped(day)
    if mode == "hours":
        return guarded._replace(times=day.times+offset)
    # Reconstruct the platform session from the actual UTC quote stream. The prior
    # evening can inform the opening price, but is never tradable in this UTC book.
    boundary = 1440-offset
    end = int(day.times.searchsorted(boundary))
    start = 0
    if previous and parse_start(previous.date)+timedelta(days=1) == parse_start(day.date):
        start = int(previous.times.searchsorted(boundary))
    else:
        previous = None
    if previous and start < len(previous.times):
        times = np.r_[previous.times[start:]-boundary, day.times[:end]+offset]
        q = QuoteBlock(previous.q.stamps[start:]+day.q.stamps[:end],
                       *(np.r_[a[start:], b[:end]] for a, b in zip(previous.q[1:], day.q[1:])))
    else:
        times = day.times[:end]+offset
        q = QuoteBlock(*(v[:end] for v in day.q))
    cutoff = len(times)-end+guarded.cutoff
    if mode == "platform_exit":
        usual = COMMON if parse_start(day.date).weekday() == 4 else CUTOFF_MINUTE
        cutoff = min(cutoff, int(times.searchsorted(usual)))
    return guarded._replace(q=q, times=times, cutoff=cutoff)


def eligible(day, row):
    """Suppress a pre-UTC opening signal outright. Never defer it until midnight."""
    out = {}
    for key, seq in row.items():
        keep = []
        for tr in seq:
            start, end = tr[:2]
            if start[:10] < day.date:
                if len(seq) < 2 or start != seq[0][0] or end >= seq[1][0]:
                    return None
                continue
            if (start[:10] != day.date or end[:10] != day.date or start > end
                    or end > day.q.stamps[day.cutoff] or CALENDAR.phase(start) != "open"
                    or CALENDAR.phase(end) == "closed"):
                return None
            keep.append(tr)
        if not keep:
            return None
        out[key] = keep
    return out


def orders(row):
    return row.get("both", row["base"])


def regular(date, row, offset):
    return [t for t in orders(row) if (parse_start(t[0])-parse_start(date)).total_seconds()
            >= (360-offset)*60]


def differences(left, right, *, left_platform=False):
    counts = Counter()
    for d in left:
        offset = shift(d)
        a = regular(d, left[d], offset if left_platform else 0)
        b = regular(d, right[d], offset)
        same = a[0][0] == b[0][0]
        aligned = a[0][2] == b[0][2]
        counts[("same_" if same else "changed_")+("aligned" if aligned else "opposed")] += 1
        if len(a) > 1 or len(b) > 1:
            counts["retry_either"] += 1
            if len(a) > 1 and len(b) > 1:
                counts["retry_both"] += 1
                if same and aligned and a[0][1] == b[0][1] and a[0][3] == b[0][3]:
                    counts["matched_first_stop"] += 1
    return counts


def experiment(index, mode, period, warmup, start, end):
    days, previous = {}, None
    since = (parse_start(warmup)-timedelta(days=1)).date().isoformat()
    for d in index:
        if not since <= d < end:
            continue
        day = utc_day(d, index)
        if day is None:
            return None
        if day.cutoff and d >= warmup:
            view = decision_day(day, previous, mode)
            if (view.cutoff >= len(view.times) or np.any(np.diff(view.times) <= 0)
                    or view.q.stamps[view.cutoff][:10] != d
                    or view.q.stamps[view.cutoff] > day.q.stamps[capped(day).cutoff]):
                print("Clock or cutoff mismatch", d)
                return None
            days[d] = view
        previous = day
    paper = generate(days.values(), start=start)
    frozen = read("utc_"+period+"_plans")
    if not paper or frozen.keys() != paper.keys():
        print("Plan mismatch", mode, period)
        return None
    plans, blocked = {}, {}
    for d, row in paper.items():
        plan = eligible(days[d], row)
        if not plan or not regular(d, plan, shift(d)):
            print("Invalid session", d)
            return None
        if len(orders(plan)) != len(orders(row)):
            blocked[d] = orders(row)[0][:3]
        plans[d] = plan
    name = mode+"_"+period
    write(name+"_plans", plans)
    write(name+"_blocked", blocked)
    print(name, len(plans), "sessions,", len(blocked), "paper-only openings", flush=True)
    daily = replay(days, plans, start, name)
    if not daily:
        return None
    baseline = read("utc_"+period+"_books")["base-0-0"][-1]
    if daily.keys() != baseline.keys():
        print("Unmatched ledger dates", name)
        return None
    return write(name+"_comparison", dict(orders=differences(frozen, plans),
                                           change=paired(baseline, daily)))


def run(mode):
    index = build_index()
    if mode not in MODES or not index or index != read("index"):
        print("Check mode or rebuild the matching UTC baseline first")
        return
    for args in PERIODS:
        if not experiment(index, mode, *args):
            return
    return True


if __name__ == "__main__":
    import sys
    for variant in sys.argv[1:] or MODES:
        if not run(variant):
            break
