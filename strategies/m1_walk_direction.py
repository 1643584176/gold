"""Two ex-ante horizons. All regressions are frozen before each session's first quote."""
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import CUTOFF_MINUTE, get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


WINDOWS = (5, 15, 60, 240)
HORIZONS = (60, 240)
MODES = ("base", "hour", "four", "agree", "quick", "slow")


def features(day):
    """Row k can only access prices through k-1. Reset all rolling sums at internal gaps."""
    n = min(len(day.q.close), day.cutoff-1)
    q = day.q
    k = np.arange(1, n+1)
    gap = np.diff(day.times[:n+1]) != 1
    start = np.maximum.accumulate(np.r_[0, np.where(gap, k, 0)])[:-1]
    body = (q.close[:n]-q.op[:n]).astype(float)
    raw = np.column_stack((body, body*body, np.sign(body), body*np.abs(body)))
    sums = np.vstack((np.zeros(4), raw.cumsum(axis=0)))
    cols = []
    for width in WINDOWS:
        left = np.maximum(start, k-width)
        net, energy, votes, impact = (sums[k]-sums[left]).T
        cols.extend((net/np.sqrt(np.maximum(energy, 1)), votes/np.sqrt(k-left),
                     impact/np.maximum(energy, 1)))
    scale = np.minimum(8000, (q.close[:n]+199)//200)
    allowed = (k-start >= 15) & ~gap
    return np.column_stack(cols), scale, allowed


def dot_at(view):
    """Independent calculation on a truncated session, no cumulative sums."""
    n = len(view.q.close)
    start = max(0, n-max(WINDOWS))
    t = view.times[start:n]
    pauses = np.flatnonzero(np.diff(t) != 1)
    if pauses.size:
        start += int(pauses[-1])+1
    if n-start < 15:
        return None
    body = (view.q.close[start:n]-view.q.op[start:n]).astype(float)
    out = []
    for width in WINDOWS:
        z = body[-width:]
        energy = max(float(z@z), 1.)
        out.extend((z.sum()/np.sqrt(energy), np.sign(z).sum()/np.sqrt(len(z)), z@np.abs(z)/energy))
    return np.array(out)


class Online:
    """Alternating days supply two separate training sets; each date has unit weight."""
    def __init__(self, split_target=False):
        self.split_target = split_target
        p = len(WINDOWS)*3
        self.xx = np.array([np.eye(p), np.eye(p)])
        self.xy = np.zeros((2, p, 2))
        self.count = [0, 0]
        self.last = ""

    def weights(self):
        if min(self.count) < 5:
            return None
        return np.linalg.solve(self.xx, self.xy)

    def learn(self, day, data):
        if self.last >= day.date:
            return False
        x, scale, ok = data
        k = np.flatnonzero(ok)+1
        # Only after that day's close use uninterrupted labels from actual opens.
        # Shorten to the mandatory liquidation open if it comes before the horizon.
        j = np.minimum(k[:, None]+np.asarray(HORIZONS), day.cutoff)
        valid_rows = day.times[j[:, -1]]-day.times[k] == j[:, -1]-k
        k, j = k[valid_rows], j[valid_rows]
        if len(k):
            z = x[k-1]
            delta = day.q.op[j]-day.q.op[k, None]
            if self.split_target:
                # The second label begins where the first ends. If the session
                # ends within one hour, there is zero remaining move that day.
                delta[:, 1] -= delta[:, 0]
            y = np.clip(delta/scale[k-1, None], -1., 1.)
            split = sum(self.count) % 2
            self.xx[split] += z.T@z/len(z)
            self.xy[split] += z.T@y/len(z)
            self.count[split] += 1
        self.last = day.date
        return True


def consensus(estimates, fee):
    return ((estimates.min(axis=0) > fee).astype(np.int8)
            -(estimates.max(axis=0) < -fee).astype(np.int8))


def directions(day, data, weights, variant="overlap"):
    x, scale, allowed = data
    states = np.zeros((len(x)+1, 2), dtype=np.int8)
    if weights is not None:
        pred = (x@weights)*scale[None, :, None]
        if variant == "split":
            pred[:, day.times[1:len(x)+1]+60 >= CUTOFF_MINUTE, 1] = 0
        if variant == "lag":
            # The later forecast made at k-60 concerns the period starting at k.
            old = pred[:, :, 1].copy()
            pred[:, :, 1] = 0
            if len(x) > 60:
                k = np.arange(61, len(x)+1)
                keep = allowed[k-61] & (day.times[k]-day.times[k-60] == 60)
                pred[:, k[keep]-1, 1] = old[:, k[keep]-61]
        states[1:] = consensus(pred, day.q.spread[:len(x), None]+40)
        states[1:][~allowed] = 0
    return states


def freeze(label="walk_direction", variant="overlap"):
    idx = read("quote_index")["days"]
    model = Online(variant != "overlap")
    for stamp in read("base_recent_scope")["warmup"]:
        day = get_day(stamp, idx)
        if not model.learn(day, features(day)):
            return None
    daily, checked = {}, 0
    for d, day in sessions().items():
        if d <= model.last:
            return None
        data, w = features(day), model.weights()
        states = directions(day, data, w, variant)
        changes = np.flatnonzero((states[1:] != states[:-1]).any(axis=1))+1
        rows = []
        for k in changes.tolist():
            a, b = map(int, states[k])
            if a or b:
                v = prefix(day, k)
                x = dot_at(v)
                if x is None or not np.allclose(x, data[0][k-1], atol=1e-10, rtol=0):
                    return None
                size = min(8000, (int(v.q.close[-1])+199)//200)
                estimate = (x@w)*size
                if variant == "split" and v.times[k]+60 >= CUTOFF_MINUTE:
                    estimate[:, 1] = 0
                if variant == "lag":
                    estimate[:, 1] = 0
                    if k > 60 and v.times[k]-v.times[k-60] == 60:
                        past = prefix(v, k-60)
                        prev = dot_at(past)
                        if prev is not None:
                            scale = min(8000, (int(past.q.close[-1])+199)//200)
                            estimate[:, 1] = (prev@w)[:, 1]*scale
                check = consensus(estimate, int(v.q.spread[-1])+40)
                if (a, b) != tuple(check.tolist()) or day.times[k]-day.times[k-1] != 1:
                    return None
                checked += 1
            rows.append([k, a, b, day.q.stamps[k-1]])
        daily[d] = dict(last=model.last, trained=list(model.count), changes=rows)
        if not model.learn(day, data):
            return None
    print("Checked active transitions", checked, flush=True)
    return write(label+"_recent_signals", dict(period=PERIOD, days=daily, checked=checked))


def action(mode, a, b):
    if mode == "hour":
        return a
    if mode == "four":
        return b
    if mode == "agree":
        return a if a == b else 0
    if a*b == -1:
        return a if mode == "quick" else b
    return 0


def exits(mode, initial, current):
    a, b = initial
    x, y = current
    return (mode != "four" and x*a < 0) or (mode != "hour" and y*b < 0)


def plans(day, rows, mode, regular=False):
    seq, before = [], 0
    for idx, row in enumerate(rows):
        k, a, b, stamp = row
        side = action(mode, a, b)
        new, before = side and side != before, side
        if not new or (regular and day.times[k] < 360) or (seq and k <= seq[-1][4]):
            continue
        if day.q.stamps[k-1] != stamp or day.times[k]-day.times[k-1] != 1:
            return None
        tr = order(day, k, side)
        if not valid(tr):
            continue
        for r in range(idx+1, len(rows)):
            j, x, y, _ = rows[r]
            if j > tr[4]:
                break
            if exits(mode, (a, b), (x, y)):
                tr = cut(tr, j)
                break
        seq.append(tr)
        if regular:
            break
    return tuple(seq)


class Study:
    def __init__(self, daily, modes=MODES):
        self.daily = daily
        self.modes = modes
        self.orders = defaultdict(dict)

    def __call__(self, day, base, distance):
        data = self.daily[day.date]
        if data["last"] >= day.date:
            return None
        paths, guards = dict(base=base), dict(base=limited(day, base))
        counts = Counter()
        for m in self.modes[1:]:
            main = plans(day, data["changes"], m)
            guard = plans(day, data["changes"], m, True)
            if main is None or guard is None or any(u[4] >= v[0] for u, v in zip(main, main[1:])):
                return None
            paths[m], guards[m] = main, guard
            counts[m+"_empty"] += int(not main)
            for t in main+guard:
                self.orders[m][day.q.stamps[t[0]]] = [t[1], t[3], day.q.stamps[t[4]]]
        return paths, dict.fromkeys(self.modes, {}), guards, {}, counts


def run(variant="overlap"):
    label = "walk_direction" if variant == "overlap" else "walk_"+variant
    modes = MODES if variant == "overlap" else ("base", "agree", "quick", "slow")
    if not freeze(label, variant):
        return None
    study = Study(read(label+"_recent_signals")["days"], modes)
    name = replay((*PERIOD, 0), study=label, modes=modes, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    for m in modes[1:]:
        if not logs[m] and study.orders[m]:
            return None
        for t in logs[m]:
            match = study.orders[m].get(t["entry"])
            if (not match or match[0] != t["side"] or
                    (t["ounces"] == 20 and (match[1] != t["stop"] or t["exit"] > match[2]))):
                return None
    return write(name+"_orders", study.orders)


if __name__ == "__main__":
    for version in ("overlap", "split", "lag"):
        print(run(version), flush=True)
