"""Historical 20 oz fills, costs, stop priority and execution checks. Units are cents."""
import numpy as np


def stop_distance(close):
    return min(8000, (int(close)+199)//200)


def order(day, k, d, *, distance=None):
    """Precompute target-free execution and the first possible trigger at each close."""
    q = day.q
    entry = int(q.op[k])+(int(q.spread[k-1]) if d > 0 else 0)+d*10
    if distance is None:
        distance = stop_distance(q.close[k-1])
    stop = int(q.close[k-1])-d*distance+(int(q.spread[k-1]) if d < 0 else 0)
    ask = np.roll(q.spread, 1) if d < 0 else 0
    market = q.op+ask
    extreme = q.low if d > 0 else q.high+ask
    hit = np.flatnonzero(d*(extreme[k:day.cutoff]-stop) <= 0)
    j = k+int(hit[0]) if hit.size else day.cutoff
    exit_price = int(market[j])
    if hit.size and d*(exit_price-stop) > 0:
        exit_price = stop
    marks = q.close[k:j]+(q.spread[k:j] if d < 0 else 0)
    close_net = (d*(marks-entry)-10)*20-400
    return k, d, entry, stop, j, exit_price, market, close_net


def net(trade):
    _, d, entry, _, _, price = trade[:6]
    return (d*(price-entry)-10)*20-400


def valid(trade):
    i, d, _, stop, _, _, market = trade[:7]
    return d*(int(market[i])-stop) > 0


def cut(trade, j):
    """Retain all earlier target checks. Exit at open even if a stop would hit later in j."""
    k, d, entry, stop, _, _, market, marks = trade
    return k, d, entry, stop, j, int(market[j]), market, marks[:j-k]


def costlier(trade, cents):
    """Apply extra round-trip cost per ounce at entry, including in open risk."""
    k, d, entry, stop, end, price, market, marks = trade
    return k, d, entry+d*cents, stop, end, price, market, marks-20*cents


def diagnostic(day, trades):
    q = day.q
    rows = []
    for tr in trades:
        if tr is None:
            break
        k, d, _, _, j = tr[:5]
        rows.append((q.stamps[k], q.stamps[j], d, net(tr), int(tr[7].max(initial=0))))
    return rows


def rebuild(day, rows):
    """Recover target-free fills for the baseline and morning experiments only."""
    idx = {s: i for i, s in enumerate(day.q.stamps)}
    trades = []
    for start, end, side, pnl, _ in rows:
        tr = order(day, idx[start], side)
        # A scheduled open exit can precede an intrabar stop in the same minute.
        # The full row, including its realized P&L, must still match below.
        if tr[4] > idx[end] or (tr[4] == idx[end] and net(tr) != pnl):
            tr = cut(tr, idx[end])
        if trades and tr[0] <= trades[-1][4]:
            return None
        trades.append(tr)
    if [list(row) for row in diagnostic(day, trades)] != rows:
        return None
    return tuple(trades)


def anchored(day, k, d, stop):
    level = int(day.q.close[k-1])+(int(day.q.spread[k-1]) if d < 0 else 0)
    distance = d*(level-stop)
    if distance <= 0:
        return None
    tr = order(day, k, d, distance=distance)
    return tr if valid(tr) and tr[3] == stop else None


def annotated(day, trades):
    return [(*row, tr[3]) for row, tr in zip(diagnostic(day, trades), trades)]


def restore(day, rows):
    """Reprice a saved experiment, including the paper stop on re-entry."""
    idx = {s: i for i, s in enumerate(day.q.stamps)}
    trades = []
    for start, end, d, pnl, _, stop in rows:
        tr = anchored(day, idx[start], d, stop)
        if tr is None or tr[4] < idx[end]:
            return None
        if tr[4] != idx[end] or net(tr) != pnl:
            tr = cut(tr, idx[end])
        if trades and trades[-1][4] >= tr[0]:
            return None
        trades.append(tr)
    if [list(t) for t in annotated(day, trades)] != rows:
        return None
    return tuple(trades)
