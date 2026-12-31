"""Test exits against the fixed outside concentration formed before a return entry."""
from functools import partial

from .m1_bollinger_replay import COSTS, replay
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_layer_departure import policy
from .m1_outside_profile import CONTROLS, GROUPS, NAME as SOURCE
from .m1_profit_zone import Routes
from .m1_recent import PERIOD
from .m1_shift_timing import plan


LABEL = "outside_exit"
NAME = LABEL+"_recent_0_"
RESERVED = "outside_queue"
QUEUE = RESERVED+"_recent_0_"
RULES = ("weave_apart", "weave_back", "weave_lost")
MODES = ("base", *(p+m for p in ("", "solo_") for m in RULES))


def signals(rows):
    path = {}
    for row in rows.values():
        b = row["new"] if row["state"] in GROUPS else None
        bounds = (b["lower"], b["upper"]) if b else None
        path[row["k"]] = (row["side"], row["width"], bounds)
    return dict.fromkeys(RULES, path)


def crossings(day, start, end, side, entry, bounds, cost):
    """Decide through the last available close. An intrabar stop is unknown at that open."""
    lo, hi = bounds
    reached = back = lost = None
    q = day.q
    for j in range(start, end):
        if day.times[j+1]-day.times[j] != 1:
            break
        close = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
        beyond = close >= hi if side > 0 else close < lo
        if reached is None:
            if beyond and side*(close-entry) > 30+cost:
                reached = j+1
        elif not beyond:
            if back is None:
                back = j+1
            if (close < lo if side > 0 else close >= hi):
                lost = j+1
                break
    return dict(reached=reached, back=back, lost=lost)


class OutsideRoutes(Routes):
    def begin(self, day):
        if self.day is not day:
            self.observed = {}
        super().begin(day)

    def execute(self, day, k, direction, *, inputs, rule, cost):
        side, width, bounds = inputs[k]
        trade = super().execute(day, k, direction, inputs={k: (side, width)}, rule="apart", cost=cost)
        if trade is None or bounds is None or rule == "apart":
            return trade
        key = (k, cost)
        if key not in self.observed:
            times = crossings(day, k, trade[4], side, trade[2], bounds, cost)
            self.observed[key] = dict(end=trade[4], **times)
        at = self.observed[key][rule]
        if at is None or (at == trade[4] and trade[5] == trade[6][at]):
            return trade
        return cut(trade, at)

    def records(self):
        return {str(c): {self.day.q.stamps[k]: v for (k, fee), v in self.observed.items() if c == fee}
                for c in self.costs}


class ReservedRoutes(OutsideRoutes):
    """An extra can only enter when the unchanged apart strategy would also admit it."""

    def __call__(self, day, base, paths, modes):
        # Keep the independently planned defensive and micro paths. They have at most one extra.
        original = super().__call__(day, base, paths, modes)
        if original is None:
            return None
        details, schedules = original
        for m in modes[1:]:
            if m in CONTROLS:
                continue
            inputs = paths[policy(m)]
            solo = m.startswith("solo_")
            for cost in self.costs:
                fill = partial(self.execute, inputs=inputs, cost=cost)
                # Each earlier virtual position blocks through its exit open. No account result,
                # later close or future profit is used to decide the entry at the current open.
                ref = plan(day, base, inputs, solo, fill=partial(fill, rule="apart"))
                if ref is None:
                    return None
                admitted = set(ref[2]["added"])
                keep = {k: v for k, v in inputs.items() if day.q.stamps[k] in admitted}
                result = plan(day, base, keep, solo, fill=partial(fill, rule=m.rsplit("_", 1)[1]))
                if result is None or result[2]["added"] != ref[2]["added"]:
                    return None
                key = (m, cost) if cost else m
                schedules[0][key] = result[0]
                if not cost:
                    details[m] = dict(result[2], eligible=details[m]["eligible"], reduced=details[m]["reduced"])
        return details, schedules


class Study:
    def __init__(self, routes=OutsideRoutes):
        self.source = read(SOURCE+"events")
        self.days = {}
        self.builder = routes(COSTS)

    def __call__(self, day, base, distance):
        source = self.source[day.date]
        rows = source["events"]
        result = self.builder(day, base, signals(rows), MODES)
        if result is None:
            return None
        plans, schedules = result
        if any(plans[m] != source["plans"][m] for m in CONTROLS[1:]):
            return None
        self.days[day.date] = dict(events=rows, plans=plans, protection=self.builder.evidence(),
                                   observed=self.builder.records())
        return schedules


def run(reserved=False):
    label, name = (RESERVED, QUEUE) if reserved else (LABEL, NAME)
    study = Study(ReservedRoutes if reserved else OutsideRoutes)
    if not replay((*PERIOD, 0), study=label, modes=MODES, builder=study):
        return None
    for suffix in ("books", "trades", "summary", "windows"):
        old = read(SOURCE+suffix)
        if any(v != old[k] for k, v in read(name+suffix).items() if k.partition("-")[0] in CONTROLS):
            return None
    if any(v["skipped"] for v in read(name+"summary").values()):
        return None
    return write(name+"events", study.days)


if __name__ == "__main__":
    print(run())
    print(run(reserved=True))
