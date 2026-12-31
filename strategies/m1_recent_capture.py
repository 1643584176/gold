"""Uniform scaling of daily perfect-hindsight profits. Not a trading strategy."""
from datetime import date, timedelta

from .m1_fixed_clock import read, write
from .m1_pass_capacity import TARGET, calendar
from .m1_recent import PERIOD
from .m1_ten_capacity_audit import independent_score


def threshold(profits):
    """Smallest bps of each daily net ceiling still allowing 99 wins per 100 ended.

    With a uniform cap b/10000, each 14-day sum must reach ceil(target*10000/b)
    in unscaled cents. No rounding per day. The best score is wins - 99*timeouts.
    """
    def possible(bps):
        required = (TARGET*10000+bps-1)//bps
        return independent_score(profits, 99, 1, target=required) >= 0

    if not possible(10000):
        return None
    lo, hi = 0, 10000
    while hi-lo > 1:
        mid = (lo+hi)//2
        if possible(mid):
            hi = mid
        else:
            lo = mid
    return hi


def run():
    data = read("recent_capacity")
    if tuple(data["period"]) != PERIOD:
        return None
    daily = data["days"]
    start = date.fromisoformat(PERIOD[2])
    dates = [(start+timedelta(days=i)).isoformat()
             for i in range((date.fromisoformat(max(daily))-start).days+1)]
    out = {}
    for key in ("1", "2", "3", "4", "8", "16", "open_0", "open_20", "open_40"):
        profits = [daily.get(d, {}).get(key) for d in dates]
        bps = [threshold(profits[i:]) for i in range(14)]
        checks = {}
        for n in (bps[0]-1, bps[0]) if bps[0] else (10000,):
            required = (TARGET*10000+n-1)//n
            outcome = calendar(daily, PERIOD[2], key, target=required)["offsets"][0]
            allowed = outcome["wins"] >= 99*outcome["timeouts"]
            if allowed != (n == bps[0]):
                return None
            checks[n] = outcome
        out[key] = dict(bps=bps, checks=checks)
        print(key, bps, checks, flush=True)
    return write("recent_capture", dict(period=PERIOD, results=out))


if __name__ == "__main__":
    print(run())
