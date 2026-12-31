"""Test a competing expansion while the first regular position is still open."""
from collections import Counter

from .m1_accounts import limited
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_intraday_wave import SOURCE, Study, evaluate, trailing
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_two_directions import step


MODES = ("base", "exit", "switch", "confirm")
LABEL = "intraday_priority"


def competes(view, start, side):
    """Only the drawdown seen at this signal matters. Ignore earlier recovered pullbacks."""
    close = view.q.close
    j = len(close)-1
    if j < start:
        return False
    best = int((side*close[start-1:]).max())
    return best-side*int(close[j]) >= 2*step(view, j)


def first_conflict(day, first, events):
    """A known order still held at k-1 can exit at opening k, before a later stop in k."""
    i, side, _, _, end = first[:5]
    for k, label, new_side in events:
        if k > end:
            break
        if not (k > i and label == "expand" and new_side == 1 and new_side == -side):
            continue
        if day.times[k]-day.times[k-1] == 1 and competes(prefix(day, k), i, side):
            return k, new_side
    return None


def priority(day, base, events):
    """Close at the first competing open. A replacement waits one whole bar flat."""
    first = limited(day, base)[0]
    clash = first_conflict(day, first, events)
    if clash is None:
        return dict.fromkeys(MODES, base), None
    k, side = clash
    ended = cut(first, k)
    offset = int(day.times[base[0][0]] < 360)
    # Once we leave the old position, none of its contingent retries remain live.
    before = (*base[:offset], ended)
    paths = dict(base=base, exit=before, switch=before, confirm=before)
    info = dict(at=day.q.stamps[k], signal=day.q.stamps[k-1], replaced=False, confirmed=False)
    if k+1 >= day.cutoff or day.times[k+1]-day.times[k] != 1:
        return paths, info
    tr = trailing(day, k+1, side)
    if tr is None:
        return paths, info
    paths["switch"] = (*before, tr)
    info["replaced"] = True
    # At the following close, the move must have advanced beyond the signal close.
    if side*int(day.q.close[k]-day.q.close[k-1]) > 0:
        paths["confirm"] = paths["switch"]
        info["confirmed"] = True
    return paths, info


class Priority(Study):
    def __init__(self, signals):
        super().__init__(signals, modes=MODES)
        self.events = {}

    def __call__(self, day, base, distance):
        info = self.signals[day.date]
        if info["previous"] >= day.date:
            return None
        paths, event = priority(day, base, info["events"])
        if event:
            self.events[day.date] = event
        # In defence/micro mode the unchanged regular signal is the sole instruction.
        guards = dict.fromkeys(self.modes, limited(day, base))
        for mode in self.modes[1:]:
            for seq in (paths[mode], guards[mode]):
                if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
                    return None
                for t in seq:
                    self.expected[mode][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
        return paths, dict.fromkeys(self.modes, {}), guards, {}, Counter()


def run():
    data = read(SOURCE)
    if tuple(data["period"]) != PERIOD:
        return None
    study = Priority(data["signals"])
    if not evaluate(LABEL, study):
        return None
    return write(LABEL+"_recent_0_events", study.events)


if __name__ == "__main__":
    print(run())
