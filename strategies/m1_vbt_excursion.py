"""Exploratory split of the widest crossed boundary by its first excursion."""
from collections import Counter

import numpy as np

from .m1_bollinger_replay import replay
from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, prefix
from .m1_ten_year import PERIOD
from .m1_vbt_levels import FEATURES, HIGHER, signatures
from .m1_vbt_replay import Planner, check_fills


MODES = ("base", "once", "again", "paid", "brief")


def excursion(view, edge, level):
    """Can a breakout follower cover costs on the first confirmed profitable exit?

    Descriptive shadow order only. The entry and the next-open exit must both
    precede the actual decision. No prices at or after the decision are used.
    """
    q = view.q
    dist = edge*(q.close-level)
    beyond = dist > 0
    starts = np.flatnonzero(beyond & ~np.r_[False, beyond[:-1]])
    if not starts.size or dist[-1] == 0 or np.any(np.diff(view.times) != 1):
        return None
    b = int(starts[0])
    note = dict(first=q.stamps[b], visits=len(starts), level=level, edge=edge,
                peak=int(dist.max()), last=int(dist[-1]))
    if dist[-1] > 0:
        return dict(note, group="once" if len(starts) == 1 else "again")
    # First touch of or return through the boundary ends this first excursion.
    end = b+1+int(np.flatnonzero(~beyond[b+1:])[0])
    i = b+1
    entry = int(q.op[i])+int(q.spread[b])*(edge > 0)+edge*10
    note.update(group="brief", returned=q.stamps[end], entry=q.stamps[i], price=entry)
    mark = q.close[i:end]+(q.spread[i:end] if edge < 0 else 0)
    ok = np.flatnonzero(edge*(mark-entry) > 30)
    if ok.size:
        j = i+int(ok[0])+1
        price = int(q.op[j])+int(q.spread[j-1])*(edge < 0)-edge*10
        pnl = (edge*(price-entry)-20)*20
        note.update(exit=q.stamps[j], pnl=pnl, group="paid" if pnl > 0 else "brief")
    return note


class ExcursionPlanner(Planner):
    def __call__(self, day, base, distance):
        result = super().__call__(day, base, distance)
        if result is None:
            return None
        paths, _, guards, _, _ = result
        chosen = dict.fromkeys(MODES, base)
        reduced = dict.fromkeys(MODES, guards["base"])
        event, counts = self.events.get(day.date), Counter()
        if event:
            original, proposed = event["actions"]["base"], event["actions"]["outer"]
            actions = dict.fromkeys(MODES, original)
            if proposed != original:
                n = str(event["outer"])
                upper, lower, edge, side = self.inputs[day.date]["levels"][n]
                info = excursion(prefix(day, base[0][0]), edge, upper if edge > 0 else lower)
                if not info or (info["last"] > 0) != (side == edge):
                    return None
                mode = info["group"]
                chosen[mode], reduced[mode] = paths["outer"], guards["outer"]
                actions[mode] = proposed
                counts[mode] += 1
                event["excursion"] = info
            event["actions"] = actions
        return chosen, {m: {} for m in MODES}, reduced, {}, counts


def run():
    data = read(FEATURES)
    if data["files"] != signatures([*FILES, *HIGHER.values(), OUTPUT/"base_ten_plans.json"]):
        return None
    planner = ExcursionPlanner(data["events"])
    name = replay((*PERIOD, 0), study="vbt_excursion", modes=MODES, builder=planner)
    if not name or planner.events.keys() != planner.inputs.keys():
        return None
    counts = check_fills(read(name+"_trades"), planner.events)
    if counts is None:
        return None
    write(name+"_events", planner.events)
    write(name+"_actual", counts)
    return name


if __name__ == "__main__":
    print(run())
