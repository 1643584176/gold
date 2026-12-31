"""Follow-up on upside expansion. Rebuild all short trades and optional early overlaps."""
from collections import Counter

from .m1_accounts import limited
from .m1_execution import cut
from .m1_fixed_clock import read
from .m1_intraday_wave import SOURCE, Study, evaluate, trailing
from .m1_recent import PERIOD


MODES = ("base", "rise", "core", "pulse", "support")


def schedule(day, events, base, mode, regular=False):
    """Only the first regular signal is independent of whether its old stop was hit."""
    core = limited(day, base)[0]
    triggers = [(k, 1, 1) for k, label, side in events if label == "expand" and side == 1]
    if mode == "core":
        triggers = []
    if mode in ("core", "pulse"):
        triggers.append((core[0], 0, core[1]))
    seq = []
    for k, _, side in sorted(triggers):
        if (regular and day.times[k] < 360) or (seq and k <= seq[-1][4]):
            continue
        if k >= day.cutoff or day.times[k]-day.times[k-1] != 1:
            return None
        t = trailing(day, k, side)
        if t is not None:
            seq.append(t)
            if regular:
                break
    return tuple(seq)


def support(day, events, base):
    """Add early rising signals only in free slots. No foreknowledge of a later base fill."""
    off = int(day.times[base[0][0]] < 360)
    finish = min(day.cutoff, int(day.times.searchsorted(345)))
    entries = [(k, 1) for k, label, side in events if label == "expand" and side == 1 and k < finish]
    if off:
        entries.append((base[0][0], 0))
    early = []
    for k, extra in sorted(entries):
        if early and k <= early[-1][4]:
            continue
        t = trailing(day, k, 1) if extra else base[0]
        if t is not None:
            early.append(cut(t, finish) if t[4] > finish else t)
    return (*early, *base[off:])


class Followup(Study):
    def __call__(self, day, base, distance):
        info = self.signals[day.date]
        if info["previous"] >= day.date:
            return None
        events = info["events"]
        main, guards = dict(base=base), dict(base=limited(day, base))
        counts = Counter()
        for mode in self.modes[1:]:
            if mode == "support":
                main[mode], guards[mode] = support(day, events, base), guards["base"]
            else:
                main[mode] = schedule(day, events, base, mode)
                guards[mode] = schedule(day, events, base, mode, regular=True)
            for seq in (main[mode], guards[mode]):
                if seq is None or any(a[4] >= b[0] for a, b in zip(seq, seq[1:])):
                    return None
                for t in seq:
                    self.expected[mode][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
            counts[mode+"_empty"] += int(not main[mode])
        return main, dict.fromkeys(self.modes, {}), guards, {}, counts


def run():
    data = read(SOURCE)
    if tuple(data["period"]) == PERIOD:
        return evaluate("intraday_rise", Followup(data["signals"], modes=MODES))
    return None


if __name__ == "__main__":
    print(run())
