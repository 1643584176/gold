"""Standalone controls for the same two-wave entries, including sessions with no signals."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import order, valid
from .m1_fixed_clock import read, write
from .m1_intraday_wave import trailing
from .m1_layer_shift import NAME as SOURCE, context
from .m1_intraday_layers import SOURCE as FROZEN
from .m1_recent import PERIOD


LABEL = "shift_independent"
NAME = LABEL+"_recent_0_"
SIGNALS = ("race", "shift", "other", "directional", "new_closes")
MODES = ("base", *SIGNALS, "hold_shift", "hold_race")


def schedule(day, times, failures, hold=False, regular=False, *, fill=None):
    """Build the defensive plan independently of any optional early entries."""
    execute = fill if fill is not None else (order if hold else trailing)
    seq = []
    for k in times:
        if (regular and day.times[k] < 360) or (seq and seq[-1][4] >= k):
            continue
        if not 0 < k < day.cutoff or day.times[k]-day.times[k-1] != 1:
            return None
        side = -1 if k in failures else 1
        tr = execute(day, k, side)
        if tr is None or not valid(tr):
            continue
        seq.append(tr)
        if regular:
            break
    return tuple(seq)


class Independent:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.frozen = read(FROZEN+"events")
        self.plans = {}

    def __call__(self, day, base, distance):
        expected = self.source[day.date]["plans"]
        view = context(day, [], self.frozen[day.date]["events"]["frozen"])
        if view is None:
            return None
        entries, info = view
        failures = set(info["failures"])
        main = dict(base=base)
        guards = dict(base=limited(day, base))
        self.plans[day.date] = {}
        for m in MODES[1:]:
            ref = m.removeprefix("hold_")
            times = entries[ref]
            if [day.q.stamps[k] for k in times] != expected[ref]["eligible"]:
                return None
            orders = {}
            for name, paths in (("full", main), ("reduced", guards)):
                seq = schedule(day, times, failures, m != ref, name == "reduced")
                if seq is None or any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
                    return None
                paths[m] = seq
                orders[name] = {day.q.stamps[t[0]]: [*t[1:4], day.q.stamps[t[4]]] for t in seq}
            self.plans[day.date][m] = orders
        return main, dict.fromkeys(MODES, {}), guards, {}, Counter()


def audit(study):
    logs, books = (read(NAME+k) for k in ("trades", "books"))
    prior = read(SOURCE+"trades")
    added = read(SOURCE+"review")["effects"]
    summary = {}
    for m in MODES[1:]:
        ref = m.removeprefix("hold_")
        eligible = {stamp for data in study.source.values() for stamp in data["plans"][ref]["eligible"]}
        blocked = {stamp for stamp in eligible if stamp not in added[ref]["actual"]
                   and any(t["entry"] <= stamp <= t["exit"] for t in prior[ref])}
        actual = {}
        for t in logs[m]:
            stamp = t["entry"]
            options = study.plans[stamp[:10]][m]
            if stamp not in eligible:
                return None
            if t["ounces"] == 1:
                if stamp not in options["reduced"] or options["reduced"][stamp][0] != t["side"]:
                    return None
                continue
            if not any(stamp in plan and plan[stamp][:3] == [t["side"], t["price"], t["stop"]]
                       and t["exit"] <= plan[stamp][-1] for plan in options.values()):
                return None
            actual[stamp] = t["pnl"]
        if (not actual or any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:]))
                or len(books[m+"-0-0"][-1]) != len(study.source)):
            return None
        active = {stamp[:10] for stamp in actual}
        done = [x for x in books[m+"-0-0"][0] if x[2] != "pending"]
        summary[m] = dict(eligible=len(eligible), actual=len(actual), active_days=len(active),
                          blocked=len(blocked), recovered=len(actual.keys() & blocked),
                          recovered_net=sum(actual[k] for k in actual.keys() & blocked),
                          flat_accounts=sum(x[7] == 0 for x in done),
                          best=max(x[3] for x in done), worst=min(x[3] for x in done))
    write(NAME+"plans", study.plans)
    return write(NAME+"audit", summary)


def run():
    study = Independent()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return audit(study)
    return None


if __name__ == "__main__":
    print(run())
