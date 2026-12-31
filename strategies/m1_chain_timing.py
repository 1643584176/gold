"""Freeze the nearest intact level at a turn. Count the attempts that never break it."""
from collections import Counter
from statistics import median

import numpy as np

from .m1_chain_replay import run as replay
from .m1_fixed_clock import write
from .m1_level_chain import Levels, collect
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


class Approach(Levels):
    def __init__(self):
        super().__init__()
        self.pending = None

    def advance(self, bid, spread, stamp):
        previous = self.leg
        super().advance(bid, spread, stamp)
        side = self.leg
        if self.pending and stamp[:10] != self.pending[0][:10]:
            self.pending = None
        kind = "turn"
        start, level = stamp, None
        if side != previous:
            self.pending = None
            if self.unseen[side]:
                line = -side*self.unseen[side][-1][0]
                # Require the entire quote to be on the approach side at confirmation.
                if (bid+spread < line if side > 0 else bid > line):
                    kind, level = "early", line
                    self.pending = stamp, line
        elif self.pending:
            start, level = self.pending
            if not (bid > level if side > 0 else bid+spread < level):
                return None
            self.pending, kind = None, "wait"
        else:
            return None
        return dict(signal=stamp, start=start, kind=kind, level=level, side=side, bid=bid)


def episodes(day, rows):
    """Matched opening prices and a common liquidation mark. No stops or position selection."""
    q = day.q
    result = []
    broken = np.r_[0, (np.diff(day.times) != 1).cumsum()]
    for i, r in enumerate(rows):
        if r["kind"] != "early":
            continue
        k, side = r["next_index"], r["side"]
        end = day.cutoff
        later = None
        for s in rows[i+1:]:
            if s["kind"] != "wait":
                end = s["next_index"]
                break
            if s["start"] == r["signal"]:
                later = s["next_index"]
        if broken[k] != broken[end]:
            result.append(dict(signal=r["signal"], status="gap", observed=later is not None))
            continue
        close = int(q.op[end])+(int(q.spread[end-1]) if side < 0 else 0)

        def mark(j):
            entry = int(q.op[j])+(int(q.spread[j-1]) if side > 0 else 0)
            return side*(close-entry)-40

        info = dict(signal=r["signal"], level=r["level"], side=side, early=mark(k),
                    exit=q.stamps[end], status="miss", observed=later is not None)
        if later is not None:
            info.update(status="cross", wait=mark(later), delay=later-k, entry=q.stamps[later])
        result.append(info)
    return result


def run():
    days = sessions()
    if not days:
        return None
    signals = collect(days, Approach)
    if not signals:
        return None
    write("chain_timing_recent_signals", dict(period=PERIOD, days=signals))
    cases = [r for d, rows in signals.items() for r in episodes(days[d], rows)]
    if sum(r["observed"] for r in cases) != sum(r["kind"] == "wait" for a in signals.values() for r in a):
        return None
    write("chain_timing_recent_paths", dict(period=PERIOD, cases=cases))
    for year in ("2025", "2026", ""):
        group = [r for r in cases if r["signal"].startswith(year)]
        pairs = [r for r in group if r["status"] == "cross"]
        misses = [r for r in group if r["status"] == "miss"]
        print(year, Counter(r["status"] for r in group),
              median(r["early"]-r["wait"] for r in pairs),
              sum(r["early"] for r in pairs), sum(r["wait"] for r in pairs),
              sum(r["early"] for r in misses), flush=True)
    return replay("chain_timing", ("base", "early", "wait"))


if __name__ == "__main__":
    print(run())
