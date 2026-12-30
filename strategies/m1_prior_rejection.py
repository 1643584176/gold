"""First morning wick beyond the preceding session, closing back inside immediately."""
import numpy as np

from .m1_execution import cut, net, order, valid
from .m1_idle_swing import sessions
from .m1_market import prefix, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "reject")


def first_touch(day, low, high):
    """Classify exactly one completed bar. Never wait for an outside close to return."""
    q = day.q
    if not low <= q.op[0] <= high:
        return None
    end = min(len(q.close), day.cutoff, int(day.times.searchsorted(315)))
    hits = np.flatnonzero((q.high[:end] > high) | (q.low[:end] < low))
    if not hits.size:
        return None
    j = int(hits[0])
    if q.high[j] > high and q.low[j] < low:
        return j, 0, "both"
    side = 1 if q.low[j] < low else -1
    return j, side, "inside" if low <= q.close[j] <= high else "outside"


class PriorRejection:
    def __init__(self):
        self.previous = None

    def __call__(self, day, base, info, choices):
        previous = self.previous
        q = day.q
        if day.cutoff < 1 or (previous and day.date <= previous[0]):
            return None
        self.previous = (day.date, int(q.low[:day.cutoff].min()), int(q.high[:day.cutoff].max()))
        plans = dict.fromkeys(choices, base)
        if not previous:
            return plans
        date, low, high = previous
        event = first_touch(day, low, high)
        if not event:
            return plans
        j, side, kind = event
        k = j+1
        if first_touch(prefix(day, k), low, high) != event:
            return None
        info.update(previous=date, low=low, high=high, signal=q.stamps[j], kind=kind)
        if k >= min(day.cutoff, day.times.searchsorted(345)):
            info["skip"] = "cutoff"
            return plans
        if base[0][0] <= k:
            info["skip"] = "original_first"
            return plans
        if kind != "inside":
            info["skip"] = "old_close_break" if kind == "outside" else "ambiguous"
            return plans
        # The archived prior/follow and prior/fade rules require an outside close.
        # Reject any overlap on or before this decision without replaying those rules.
        if np.any((q.close[:k] < low) | (q.close[:k] > high)):
            return None
        trade = order(day, k, side)
        if not valid(trade):
            info["skip"] = "invalid_stop"
            return plans
        end = min(day.cutoff, int(day.times.searchsorted(345)))
        if trade[4] >= end:
            trade = cut(trade, end)
        off = int(day.times[base[0][0]] < 360)
        if len(base) <= off or trade[4] >= base[off][0]:
            return None
        plans["reject"] = (trade, *base[off:])
        info.update(entry=q.stamps[k], exit=q.stamps[trade[4]], side=side, net=net(trade),
                    replaced=q.stamps[base[0][0]] if off else None,
                    gap=int(day.times[k]-day.times[j])-1)
        return plans


def main():
    summaries = {}
    for name, start, records in (("prior_reject_early", "2017-01-01", earlier()),
                                 ("prior_reject", "2020-01-01", sessions())):
        if not replay(records, name, start, modes=MODES, variants=PriorRejection()):
            print("Replay failed", name)
            return
        summaries[name] = report(name, MODES)
    print(save("prior_reject_summary", summaries), flush=True)
    windows = rolling(modes=MODES, planner=PriorRejection())
    if not windows:
        print("Window replay failed")
        return
    print(save("prior_reject_windows", windows))
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [a for rows in windows.values() for a in rows if a[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


if __name__ == "__main__":
    main()
