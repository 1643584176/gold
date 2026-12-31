"""Reverse EA entry signals, rebuilding the adverse ladder and exits on actual quotes."""
from multiprocessing import Pool

import numpy as np

from .m1_ea_layers import build, grid
from .m1_ea_sizing import FAMILIES, NAME, replay
from .m1_ea_sizing_audit import audit
from .m1_fixed_clock import read


OUT = "ea_opposite_recent_"


def reflected_grid(day, k, spec, center):
    """Reflect prior grid levels around the closed signal price, leaving quotes intact."""
    tag, original, distance = spec
    side, width = -original, distance//2
    anchor = 2*int(day.q.close[k-1])-center
    first = int(tag[-1])
    events = {k:(tag, side, distance)}
    if first < 5:
        # No pending addition is armed across a gap. Jumping several levels fills
        # only the deepest newly crossed one, as in the ordinary outward ladder.
        prices = day.q.close[k-1:day.cutoff-1]
        depth = side*(anchor-prices)//width
        fresh = ((depth[1:] > first) & (depth[1:] <= 5) & (depth[:-1] < depth[1:])
                 & (np.diff(day.times[k-1:day.cutoff-1]) == 1)
                 & (np.diff(day.times[k:day.cutoff]) == 1))
        for j in np.flatnonzero(fresh):
            events[k+int(j)+1] = ("grid"+str(int(depth[j+1])), side, distance)
    return anchor, events


def opposite(day, events, kind, center):
    if kind in ("trend", "basket"):
        reversed_events = {k:(tag, -s, width) for k, (tag, s, width) in events.items()}
        return build(day, reversed_events, kind, center)
    full = []
    for k, spec in events.items():
        anchor, levels = reflected_grid(day, k, spec, center)
        group = grid(day, k, levels[k], levels, anchor, kind == "tight")
        if group is not None:
            full.append(group)
    regular = next((g for g in full if day.times[g.start] >= 360), None)
    return tuple(full), (regular,) if regular else ()


def run_family(kind):
    return replay(kind, builder=opposite, output=OUT)


def run():
    with Pool(len(FAMILIES)) as pool:
        if pool.map(run_family, FAMILIES) != list(FAMILIES):
            return None
    for tag in ("books", "stats", "logs", "windows"):
        if read(NAME+"base_"+tag) != read(OUT+"base_"+tag):
            print("Control mismatch", tag)
            return None
    return audit(OUT, -1)


if __name__ == "__main__":
    print(run())
