"""Price expansion versus the same elapsed session minute on preceding days."""
from collections import Counter, deque

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import step


STUDY = "intraday_wave"
MODES = ("base", "opening", "expand", "turn", "resume")
SOURCE = STUDY+"_recent_signals"


def history_row(day):
    """Absolute close-to-session-average deviations as fractions of the first bid."""
    state = np.full(1440, np.nan)
    n = min(day.cutoff, len(day.q.close))
    if n:
        p = day.q.close[:n]
        average = np.cumsum(p, dtype=np.int64)/np.arange(1, n+1)
        state[day.times[:n]-day.times[0]] = abs(p-average)/int(day.q.op[0])
    return state


def band(history):
    matrix = np.array(history)
    n = np.isfinite(matrix).sum(axis=0)
    # Historical upper quartile by nearest rank. No use of today's range.
    k = np.maximum(0, (3*n+3)//4-1)
    v = np.sort(matrix, axis=0)[k, np.arange(matrix.shape[1])]
    v[n < 5] = np.nan
    return v


def scan(day, curve):
    """Only completed bars. Emit each extension, turn, and resumption once per wave."""
    q = day.q
    n = min(day.cutoff-1, len(q.close))
    bids = q.close[:n].tolist()
    spreads = q.spread[:n].tolist()
    clock = day.times.tolist()
    events = []
    total = direction = extreme = trough = 0
    turned = resumed = False
    for j, p in enumerate(bids):
        total += p
        gap = j and clock[j] != clock[j-1]+1
        if gap:
            direction = 0
        if clock[j+1]-clock[j] != 1:
            continue
        if j == 0:
            events.append((1, "opening", 1))
            continue
        if gap:
            continue
        dev = (j+1)*p-total
        if direction and direction*dev <= 0:
            direction = 0
        if not direction:
            ref = curve[clock[j]-clock[0]]
            if not (ref >= 0):
                continue
            width = max(round(ref*int(q.op[0])), step(day, j), 2*(spreads[j]+40))
            if abs(dev) < width*(j+1) or dev*(p-bids[j-1]) <= 0:
                continue
            direction = 1 if dev > 0 else -1
            extreme = direction*p
            turned = resumed = False
            events.append((j+1, "expand", direction))
        else:
            now = direction*p
            if not turned:
                extreme = max(extreme, now)
                if extreme-now >= step(day, j):
                    turned, trough = True, now
                    events.append((j+1, "turn", -direction))
            elif not resumed:
                trough = min(trough, now)
                if now-trough >= step(day, j):
                    resumed = True
                    events.append((j+1, "resume", direction))
    return events


def freeze():
    index = read("quote_index")["days"]
    dates = read("base_recent_scope")["warmup"]
    history = deque((history_row(get_day(d, index)) for d in dates), maxlen=20)
    last, signals, counts = dates[-1], {}, Counter()
    for date, day in sessions().items():
        if date <= last:
            return None
        curve = band(history)
        events = scan(day, curve)
        # Check active decisions from incomplete views without the pending open.
        for k, label, side in events:
            if not scan(prefix(day, k), curve)[-1:] == [(k, label, side)]:
                return None
            counts[label] += 1
        signals[date] = dict(previous=last, count=len(history), events=events)
        history.append(history_row(day))
        last = date
    print(counts, flush=True)
    return write(SOURCE, dict(period=PERIOD, signals=signals, counts=counts))


def trailing(day, k, side):
    """Broker-side protective stop plus a closed-price, two-step trailing exit."""
    tr = order(day, k, side)
    if not valid(tr):
        return None
    top = int(day.q.close[k-1])*side
    for j in range(k, tr[4]):
        x = side*int(day.q.close[j])
        top = max(top, x)
        if top-x >= 2*step(day, j) and day.times[j+1]-day.times[j] == 1:
            return cut(tr, j+1)
    return tr


def plans(day, events, mode, regular=False):
    seq = []
    for k, label, side in events:
        if label != mode or (regular and day.times[k] < 360) or (seq and k <= seq[-1][4]):
            continue
        if k >= day.cutoff or day.times[k]-day.times[k-1] != 1:
            return None
        tr = trailing(day, k, side)
        if tr is not None:
            seq.append(tr)
            if regular:
                break
    return tuple(seq)


class Study:
    def __init__(self, signals, modes=MODES, make=plans):
        self.signals, self.modes, self.make = signals, modes, make
        self.expected = {m: {} for m in modes[1:]}

    def __call__(self, day, base, distance):
        data = self.signals[day.date]
        if data["previous"] >= day.date:
            return None
        main, reduced = dict(base=base), dict(base=limited(day, base))
        counts = Counter()
        for m in self.modes[1:]:
            for paths, regular in ((main, False), (reduced, True)):
                seq = self.make(day, data["events"], m, regular)
                if seq is None or any(a[4] >= b[0] for a, b in zip(seq, seq[1:])):
                    return None
                paths[m] = seq
                for t in seq:
                    self.expected[m][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
            counts[m+"_empty"] += int(not main[m])
        return main, dict.fromkeys(self.modes, {}), reduced, {}, counts


def evaluate(label, study):
    name = replay((*PERIOD, 0), study=label, modes=study.modes, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    for mode, expected in study.expected.items():
        if expected and not logs[mode]:
            return None
        for fill in logs[mode]:
            row = expected.get(fill["entry"])
            if not row or row[0] != fill["side"]:
                return None
            if fill["ounces"] == 20 and (row[1:3] != [fill["price"], fill["stop"]]
                                         or fill["exit"] > row[3]):
                return None
    return write(name+"_orders", study.expected)


def run():
    if not freeze():
        return None
    return evaluate(STUDY, Study(read(SOURCE)["signals"]))


if __name__ == "__main__":
    print(run())
