"""Separate prior-range conflicts by the last completed native H1, H4 and D1 bodies."""
from collections import Counter

from .m1_bollinger_replay import replay
from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, parse_start
from .m1_ten_year import PERIOD
from .m1_vbt_levels import FEATURES, FRAMES, HIGHER, native, signatures
from .m1_vbt_replay import Planner, check_fills


MODES = ("base", "aligned", "opposed")


def group(context, side):
    signs = [context[f][1] for f in FRAMES]
    if signs.count(side) >= 2:
        return "aligned"
    if signs.count(-side) >= 2:
        return "opposed"
    return None


def verify_context(events):
    """Advance a second, chronological cursor. The current unfinished bar is excluded."""
    for key in FRAMES:
        ends, signs = native(key)
        cursor = -1
        for row in events.values():
            stamp = parse_start(row["entry"])
            while cursor+1 < len(ends) and ends[cursor+1] <= stamp:
                cursor += 1
            if cursor < 0 or row["context"][key] != [ends[cursor].isoformat(), signs[cursor]]:
                return False
    return True


class ContextPlanner(Planner):
    def __call__(self, day, base, distance):
        result = super().__call__(day, base, distance)
        if result is None:
            return None
        paths, _, guards, _, _ = result
        chosen = dict.fromkeys(MODES, base)
        limited = dict.fromkeys(MODES, guards["base"])
        event, counts = self.events.get(day.date), Counter()
        if event:
            original, proposed = event["actions"]["base"], event["actions"]["outer"]
            actions = dict.fromkeys(MODES, original)
            if proposed != original:
                key = group(self.inputs[day.date]["context"], proposed)
                if key:
                    chosen[key], limited[key] = paths["outer"], guards["outer"]
                    actions[key] = proposed
                counts[key or "tie"] += 1
            event["actions"] = actions
        return chosen, {m: {} for m in MODES}, limited, {}, counts


def run():
    data = read(FEATURES)
    if (data["files"] != signatures([*FILES, *HIGHER.values(), OUTPUT/"base_ten_plans.json"])
            or not verify_context(data["events"])):
        return None
    planner = ContextPlanner(data["events"])
    name = replay((*PERIOD, 0), study="vbt_context", modes=MODES, builder=planner)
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
