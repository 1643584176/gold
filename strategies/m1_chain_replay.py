"""Same opportunity stream and invalidation rule, different entry decisions."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_recent import PERIOD


MODES = ("base", "all", "advance", "repeat", "neutral", "reverse")


def allowed(mode, row):
    if mode in ("clear", "intact"):
        if row["kind"] != "early":
            return False
        count = row["context"]["incoming"]
        return count == 0 if mode == "intact" else count is not None and count >= 2
    if mode == "neutral":
        return row["kind"] == "advance" and not row["major"]
    return mode in ("all", "reverse") or row["kind"] == mode


def plan(day, rows, mode, regular=False):
    """Only act while flat. The first opposing event other than a repeat ends the episode."""
    trades = ()
    for n, row in enumerate(rows):
        k, side = row["next_index"], row["side"]
        if (not allowed(mode, row) or (regular and day.times[k] < 360)
                or (trades and k <= trades[-1][4])):
            continue
        if (row["signal"] != day.q.stamps[k-1] or day.times[k]-day.times[k-1] != 1
                or int(day.q.close[k-1]) != row["bid"]):
            return None
        trade = order(day, k, -side if mode == "reverse" else side)
        if not valid(trade):
            continue
        # The scanner already reproduced each event on the prefix ending before its open.
        for p in range(n+1, len(rows)):
            later = rows[p]
            i = later["next_index"]
            if i > trade[4]:
                break
            if later["side"] != side and later["kind"] != "repeat":
                trade = cut(trade, i)
                break
        trades += (trade,)
        if regular:
            break
    return trades


class Study:
    def __init__(self, signals, modes=MODES):
        self.signals = signals
        self.modes = modes
        self.plans = defaultdict(dict)

    def __call__(self, day, base, distance):
        paths, primary = dict(base=base), dict(base=limited(day, base))
        counts = Counter()
        rows = self.signals[day.date]
        for mode in self.modes[1:]:
            main, guard = plan(day, rows, mode), plan(day, rows, mode, True)
            if main is None or guard is None or any(a[4] >= b[0] for a, b in zip(main, main[1:])):
                return None
            paths[mode], primary[mode] = main, guard
            counts[mode+"_empty"] += int(not main)
            for tr in main+guard:
                stamp = day.q.stamps[tr[0]]
                self.plans[mode][stamp] = dict(side=tr[1], stop=tr[3], exit=day.q.stamps[tr[4]])
        return paths, dict.fromkeys(self.modes, {}), primary, {}, counts


def run(label="level_chain", modes=MODES):
    frozen = read(label+"_recent_signals")
    if tuple(frozen["period"]) != PERIOD:
        return None
    study = Study(frozen["days"], modes)
    name = replay((*PERIOD, 0), study=label, modes=modes, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    types = {r["signal"]: r["kind"] for rows in study.signals.values() for r in rows}
    actual = {}
    for mode in modes[1:]:
        seq = logs[mode]
        if not seq or any(a["exit"] >= b["entry"] for a, b in zip(seq, seq[1:])):
            return None
        counts = Counter()
        for t in seq:
            ref = study.plans[mode].get(t["entry"])
            if not ref or ref["side"] != t["side"]:
                return None
            if t["ounces"] == 20:
                if t["exit"] > ref["exit"] or t["stop"] != ref["stop"]:
                    return None
                prior = datetime.fromisoformat(t["entry"])-timedelta(minutes=1)
                counts[types[prior.isoformat()]] += 1
            else:
                counts["micro"] += 1
        actual[mode] = counts
    print(actual)
    return write(name+"_events", dict(period=PERIOD, planned=study.plans, actual=actual))


if __name__ == "__main__":
    print(run())
