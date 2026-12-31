"""Re-evaluate the cost of entering now versus waiting, using two forecast intervals."""
from collections import Counter, defaultdict

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import CUTOFF_MINUTE, get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_walk_direction import Online, features, dot_at


MODES = ("base", "mean", "worst")
POSITIONS = np.array([0, 1, -1], dtype=np.int8)


def policy(pred, cost, mode):
    """pred[training fold, decision, interval], round-trip cost per ounce in cents."""
    a = POSITIONS[:, None]
    b = POSITIONS[None, :]
    # Value of holding a now, then b, and ultimately closing. A direction change
    # costs two half spreads, two slips and two half commissions.
    gross = pred[:, :, 0, None, None]*a+pred[:, :, 1, None, None]*b
    value = gross.mean(axis=0) if mode == "mean" else gross.min(axis=0)
    fee = cost[:, None, None]*.5
    future = (value-fee*(abs(a-b)+abs(b))).max(axis=2)
    result = []
    for prior in POSITIONS:
        scores = future-fee[:, :, 0]*abs(POSITIONS-prior)
        best = POSITIONS[scores.argmax(axis=1)]
        if prior:
            # Equal values keep an open position. Opposite orders must wait a bar.
            best = np.where(scores[:, int(1 if prior == 1 else 2)] >= scores.max(axis=1),
                            prior, 0)
        result.append(best)
    return np.column_stack(result)


def forecast(day, weights):
    x, scale, valid_rows = features(day)
    estimate = (x@weights)*scale[None, :, None]
    estimate[:, day.times[1:len(x)+1]+60 >= CUTOFF_MINUTE, 1] = 0
    return estimate, valid_rows


def freeze():
    model = Online(True)
    idx = read("quote_index")["days"]
    for d in read("base_recent_scope")["warmup"]:
        day = get_day(d, idx)
        if not model.learn(day, features(day)):
            return None
    daily = {}
    for d, day in sessions().items():
        weights = model.weights()
        info = dict(last=model.last, mean=[], worst=[])
        if weights is not None:
            pred, mask = forecast(day, weights)
            fees = day.q.spread[:len(mask)]+40
            for mode in MODES[1:]:
                desired = policy(pred, fees, mode)
                desired[~mask] = POSITIONS
                # Save the full decision table independently of trades or outcomes.
                info[mode] = desired.tolist()
        daily[d] = info
        if not model.learn(day, features(day)):
            return None
    return write("walk_policy_recent_signals", dict(period=PERIOD, days=daily))


def path(day, actions, regular=False):
    """Recalculate the action after stops. A stop or opening exit occupies that minute."""
    trades = []
    if not actions:
        return ()
    table = np.asarray(actions, dtype=np.int8)
    starts = np.flatnonzero(table[:, 0])+1
    exits = {s: np.flatnonzero(table[:, i] == 0)+1 for i, s in ((1, 1), (2, -1))}
    for k in starts.tolist():
        if (trades and k <= trades[-1][4]) or (regular and day.times[k] < 360):
            continue
        side = int(table[k-1, 0])
        t = order(day, k, side)
        if not valid(t):
            continue
        choices = exits[side]
        ix = int(choices.searchsorted(k+1))
        if ix < len(choices) and choices[ix] <= t[4]:
            t = cut(t, int(choices[ix]))
        trades.append(t)
        if regular:
            break
    return tuple(trades)


class Study:
    def __init__(self, daily):
        self.daily = daily
        self.orders = defaultdict(dict)
        self.model = Online(True)
        idx = read("quote_index")["days"]
        for d in read("base_recent_scope")["warmup"]:
            day = get_day(d, idx)
            self.model.learn(day, features(day))

    def __call__(self, day, base, distance):
        data = self.daily[day.date]
        if data["last"] != self.model.last or data["last"] >= day.date:
            return None
        weights = self.model.weights()
        paths, guards = dict(base=base), dict(base=limited(day, base))
        counts = Counter()
        for mode in MODES[1:]:
            actions = data[mode]
            paths[mode], guards[mode] = path(day, actions), path(day, actions, True)
            counts[mode+"_empty"] += int(not paths[mode])
            verify = set()
            for t in paths[mode]+guards[mode]:
                k, side, _, stop, j = t[:5]
                verify.add(k)
                if j < day.cutoff and not actions[j-1][1 if side > 0 else 2]:
                    verify.add(j)
                self.orders[mode][day.q.stamps[k]] = [side, stop, day.q.stamps[j]]
            for k in verify:
                if day.times[k]-day.times[k-1] != 1:
                    return None
                v = prefix(day, k)
                x = dot_at(v)
                if x is None:
                    return None
                scale = min(8000, (int(v.q.close[-1])+199)//200)
                pred = (x@weights)[:, None, :]*scale
                if v.times[k]+60 >= CUTOFF_MINUTE:
                    pred[:, 0, 1] = 0
                z = policy(pred, np.array([int(v.q.spread[-1])+40]), mode)
                if z[0].tolist() != actions[k-1]:
                    return None
            counts[mode+"_checked"] += len(verify)
        if not self.model.learn(day, features(day)):
            return None
        return paths, dict.fromkeys(MODES, {}), guards, {}, counts


def run():
    if not freeze():
        return None
    study = Study(read("walk_policy_recent_signals")["days"])
    name = replay((*PERIOD, 0), study="walk_policy", modes=MODES, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    for m in MODES[1:]:
        if not logs[m] or any(u["exit"] >= v["entry"] for u, v in zip(logs[m], logs[m][1:])):
            return None
        for t in logs[m]:
            row = study.orders[m].get(t["entry"])
            if (not row or t["side"] != row[0] or
                    (t["ounces"] == 20 and (t["stop"] != row[1] or t["exit"] > row[2]))):
                return None
    return write(name+"_orders", study.orders)


if __name__ == "__main__":
    print(run())
