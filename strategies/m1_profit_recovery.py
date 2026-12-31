"""First loss of a profit reference, recovery, and failure of the recovered leg."""
from collections import Counter

import numpy as np

from .m1_accounts import TARGET, limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_sustained_exit import signal, verify
from .m1_ten_year import PERIOD


MODES = ("base", "retest", "new_high", "no_high")
FEE = 30  # cents per ounce to cover exit slippage and both commissions at base costs


def first_index(mask, start, end):
    hits = np.flatnonzero(mask[start:end])
    return start+int(hits[0]) if hits.size else None


def path(moves, start, ref):
    """Indices refer only to completed quotes before the protective or scheduled exit."""
    n = len(moves)
    regained = first_index(moves >= ref, start+1, n)
    cost = first_index(moves <= FEE, start, n)
    peak = int(moves[:start].max())
    higher = first_index(moves > peak, start+1, n)
    first = "exit"
    trough = broken = None
    if cost is not None and (regained is None or cost < regained):
        first = "cost"
    elif regained is not None:
        first = "regain"
        trough = int(moves[start:regained].min())
        broken = first_index(moves < trough, regained+1, n)
    return dict(first=first, regained=regained, cost=cost, peak=peak, higher=higher,
                trough=trough, broken=broken,
                new_high=broken is not None and higher is not None and higher < broken)


def confirm(view, trade):
    """Independent streaming replication, with no price from the execution minute."""
    k, side, entry, stop = trade[:4]
    risk = side*(entry-stop)
    seen = verify(view, k, side, entry, risk)
    if seen is None:
        return None
    _, ref, loss = seen
    prior = None
    bottom = recovered = None
    new_high = False
    for j in range(k, len(view.q.close)):
        p = int(view.q.close[j])+(int(view.q.spread[j]) if side < 0 else 0)
        move = side*(p-entry)
        if j < k+loss:
            prior = move if prior is None else max(prior, move)
        elif recovered is None:
            if move <= FEE:
                return None
            if move < ref:
                bottom = move if bottom is None else min(bottom, move)
                continue
            recovered = j
        elif move < bottom:
            return j, bottom, recovered, new_high
        if j >= k+loss and move > prior:
            new_high = True
    return None


def describe(day, trade, actual):
    """Stop the path at the actual exit where an account target truncates the plan."""
    k, side, entry, stop, end, _, opens = trade[:7]
    q = day.q
    if actual is not None:
        end = q.stamps.index(actual["exit"])
    moves = side*(q.close[k:end]+(q.spread[k:end] if side < 0 else 0)-entry)
    risk = side*(entry-stop)
    hit = signal(day.times[k:end], moves, risk)
    if hit is None:
        return {}
    armed, ref, loss = hit
    if verify(prefix(day, k+loss+1), k, side, entry, risk) != hit:
        return None
    info = path(moves, loss, ref)
    b, g = info["broken"], info["regained"]
    if b is not None:
        if confirm(prefix(day, k+b+1), trade) != (k+b, info["trough"], k+g, info["new_high"]):
            return None
    first = info["first"]
    point = {"regain": g, "cost": info["cost"], "exit": end-k}[first]
    finish = actual["pnl"] if actual is not None else net(trade)

    def stamp(index):
        return None if index is None else q.stamps[k+index]

    def at_open(j):
        return (side*(int(opens[j])-entry)-FEE)*20

    def details(index):
        if index is None:
            return None
        return dict(time=stamp(index), net=(int(moves[index])-FEE)*20,
                    exit=stamp(index+1), realized=at_open(k+index+1))

    i, j = k+loss, k+point
    now = at_open(i+1)
    # A stop between opens preempts waiting. At a stop bar's open a scheduled exit wins.
    later = finish if first == "exit" else at_open(j+1)
    check_end = j if first == "exit" else j+1
    close_min = int(moves[loss:min(len(moves), point+1)].min())
    full_gap = int(np.count_nonzero(np.diff(day.times[i:end+1]) != 1))
    prior = actual["balance"]-actual["pnl"] if actual is not None else None
    return dict(entry=q.stamps[k], side=side, price=entry, end=q.stamps[end], pnl=finish,
                remaining=TARGET-prior if prior is not None else None, risk=risk, ref=ref,
                armed=stamp(armed), loss=details(loss), immediate=now, first=first,
                regain=details(g), cost=details(info["cost"]), high=details(info["higher"]),
                peak=info["peak"], trough=info["trough"], broken=details(b), new_high=info["new_high"],
                minutes=int(day.times[j]-day.times[i]), observed=point-loss,
                gap=bool(np.any(np.diff(day.times[i:check_end+1]) != 1)), full_gap=full_gap,
                waiting_net=later, waiting_delta=later-now, low_mark=(close_min-FEE)*20,
                decision=k+b+1 if b is not None else None)


def accepted(row, mode):
    return bool(row and row["broken"] and (mode == "retest" or
                (mode == "new_high" and row["new_high"]) or
                (mode == "no_high" and not row["new_high"])))


class Recovery:
    def __init__(self):
        self.old = read("sustained_ten_0_audit")["changed"]
        self.base = {t["entry"]: t for t in read("base_ten_trades") if t["ounces"] == 20}
        self.seen = set()
        self.planned, self.real = {}, {}
        self.orders = {m: {} for m in MODES[1:]}
        self.changes = {m: {} for m in MODES[1:]}

    def __call__(self, day, base, distance):
        first = int(day.times[base[0][0]] < 360)
        paths = dict.fromkeys(MODES, base)
        counts = Counter()
        for position, trade in enumerate(base[first:], first):
            key = day.q.stamps[trade[0]]
            row = describe(day, trade, None)
            if row is None:
                return None
            actual = self.base.get(key)
            if actual:
                if ((actual["side"], actual["price"], actual["stop"]) != trade[1:4]
                        or actual["exit"] > day.q.stamps[trade[4]]):
                    return None
                actual_row = describe(day, trade, actual)
                if actual_row is None:
                    return None
                if actual_row:
                    self.real[key] = actual_row
            if not row:
                continue
            self.planned[key] = row
            if key in self.old:
                before = self.old[key]
                if (row["ref"] != before["distance"] or row["loss"]["time"] != before["signal"]
                        or row["armed"] != before["armed"]):
                    return None
                self.seen.add(key)
            for mode in MODES[1:]:
                if paths[mode] is not base or not accepted(row, mode):
                    continue
                j = row["decision"]
                paths[mode] = base[:position]+(cut(trade, j),)
                self.changes[mode][key] = day.q.stamps[j]
                counts[mode] += 1
        for m in MODES[1:]:
            for t in paths[m]:
                self.orders[m][day.q.stamps[t[0]]] = (*t[1:4], day.q.stamps[t[4]])
        regs = {m: limited(day, seq) for m, seq in paths.items()}
        return paths, dict.fromkeys(MODES, {}), regs, {}, counts


def run():
    builder = Recovery()
    name = replay((*PERIOD, 0), study="profit_recovery", modes=MODES, builder=builder)
    if not name or builder.seen != set(builder.old):
        print("Reference mismatch", len(builder.seen))
        return None
    logs, actual = read(name+"_trades"), {}
    for mode in MODES[1:]:
        fills = []
        for t in logs[mode]:
            key = t["entry"]
            order = builder.orders[mode].get(key)
            if not order or (t["side"], t["price"]) != order[:2]:
                return None
            if t["ounces"] == 1:
                continue
            if t["stop"] != order[2] or t["exit"] > order[3]:
                return None
            if t["exit"] == builder.changes[mode].get(key):
                if t["pnl"] != builder.planned[key]["broken"]["realized"]:
                    return None
                fills.append(key)
        if not fills:
            return None
        actual[mode] = fills
        print(mode, len(builder.changes[mode]), len(fills))
    print("planned and realized", len(builder.planned), len(builder.real))
    return write(name+"_paths", dict(planned=builder.planned, actual=builder.real, fills=actual,
                                     previous=sorted(builder.seen)))


if __name__ == "__main__":
    print(run())
