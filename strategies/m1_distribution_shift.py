"""Change the first regular direction only after disjoint prior M1 close quartiles."""
from collections import deque

import numpy as np

from .m1_baseline import adjust, enter, opportunities
from .m1_execution import annotated, net, rebuild
from .m1_idle_swing import sessions
from .m1_market import prefix, save
from .m1_post_stop import earlier
from .m1_recover31 import replay, report
from .m1_setup import box, replace, retest, warnings
from .m1_window_ceiling import disjoint, opportunity, rolling


MODES = ("base", "follow", "fade")


def band(day):
    prices = np.sort(day.q.close[:day.cutoff])
    last = len(prices)-1
    return int(prices[last//4]), int(prices[3*last//4])


def shift(history, opening):
    if len(history) != 2:
        return 0
    (_, (lo, hi)), (_, (bottom, top)) = history
    if not bottom <= opening <= top:
        return 0
    return int(bottom > hi)-int(top < lo)


def flipped(day, base, off, delay):
    """Preserve the early fill. Rebuild the first stop and all downstream entries."""
    k, old = base[off][:2]
    return regular_path(day, base[0] if off else None, k, -old, delay)


def regular_path(day, early, k, side, delay):
    """Rebuild the regular sequence after changing the side or fill minute."""
    off = int(early is not None)
    trades = replace(day, early, k, side)
    if not trades:
        return None
    seq = tuple(t for t in trades if t is not None)
    first = seq[off]
    if len(seq) > off+1:
        i = seq[off+1][0]
        view = prefix(day, i)
        event = box(view, first[4], 30)
        if not event:
            return None
        sprint = (warnings(prefix(day, k), k, side) or {}).get("sprint")
        slot = retest(view, first[4], event, side) if sprint else (event[0], side)
        if slot != (i, side):
            return None
        if delay and day.times[i] < 900:
            race = opportunities(day, i, side).get("race")
            if not race or opportunities(prefix(day, race[0]), i, side).get("race") != race:
                return None
            seq = enter(day, seq, 1, race[0])
    if not seq or any(a[4] >= b[0] for a, b in zip(seq, seq[1:])):
        return None
    return seq


class FirstDirection:
    """Keep previous sessions and frozen timing separate from today's direction."""

    def __init__(self):
        self.history = deque(maxlen=self.lookback)
        self.delays = deque(maxlen=20)

    def records(self, source):
        """Update both histories only when the day's plans have been consumed."""
        for day, ref in source:
            if day.cutoff < 1 or (self.history and day.date <= self.history[-1][0]):
                yield day, {"base": []}
                return
            yield day, ref
            self.history.append((day.date, self.snapshot(day)))
            # The delayed second-entry gate is based on the frozen paper history.
            raw = rebuild(day, ref["base"])
            if not raw or adjust(day, raw, self.delays) != ref:
                print("Frozen timing mismatch", day.date)
                yield day, {"base": []}
                return

    def __call__(self, day, base, info, choices):
        plans = dict.fromkeys(choices, base)
        off = int(day.times[base[0][0]] < 360)
        k, old = base[off][:2]
        if k < 1:
            return None
        direction, details = self.decision(day, k)
        # Keep the actual opening clock even when quotes immediately before it are missing.
        view = prefix(day, k)._replace(times=day.times[:k+1])
        if self.decision(view, k) != (direction, details):
            return None
        if not direction:
            return plans
        delay = (day.date >= "2023-01-01" and len(self.delays) == 20
                 and sum(self.delays) > max(0, max(self.delays)))
        changed = "follow" if old != direction else "fade"
        seq = flipped(day, base, off, delay)
        if not seq:
            print("Cannot rebuild changed orders", day.date)
            return None
        plans[changed] = seq
        info.update(details, direction=direction,
                    changed=changed, entry=day.q.stamps[k], original=old, delay_enabled=delay,
                    before=annotated(day, base[off:]), after=annotated(day, seq[off:]),
                    first_delta=net(seq[off])-net(base[off]),
                    later_delta=sum(map(net, seq[off+1:]))-sum(map(net, base[off+1:])))
        return plans


class Distribution(FirstDirection):
    lookback = 2
    snapshot = staticmethod(band)

    def decision(self, day, k):
        opening = int(day.q.op[0])
        return shift(self.history, opening), dict(history=list(self.history), opening=opening)


def experiment(stem, strategy):
    summary = {}
    for name, start, source in ((stem+"_early", "2017-01-01", earlier()),
                                (stem, "2020-01-01", sessions())):
        planner = strategy()
        if not replay(planner.records(source), name, start, modes=MODES, variants=planner):
            print("Replay failed", name)
            return
        summary[name] = report(name, MODES)
    print(save(stem+"_summary", summary), flush=True)
    planner = strategy()
    windows = rolling(planner.records(sessions()), modes=MODES, planner=planner)
    if not windows:
        print("Window replay failed")
        return
    print(save(stem+"_windows", windows))
    for mode, rows in windows.items():
        print(mode, opportunity(rows)[:3])
    wins = [a for rows in windows.values() for a in rows if a[2] == "target_reached"]
    print("Combined disjoint", len(disjoint(wins)))


def main():
    experiment("shift", Distribution)


if __name__ == "__main__":
    main()
