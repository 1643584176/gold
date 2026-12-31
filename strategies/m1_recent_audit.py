"""Independent fill bookkeeping with VectorBT and visible-quote checks with Prague dates."""
from collections import defaultdict
import os

import numpy as np

from .m1_accounts import local
from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, get_day
from .m1_recent import PERIOD
from .m1_vbt_levels import signatures


def fees_match(vbt, logs):
    """Reprice fills only. Pair each open and close even when both share one minute."""
    signed = np.array([t["side"]*t["ounces"] for t in logs], dtype=float)
    size = np.column_stack((signed, -signed)).ravel()
    prices = np.array([(t["price"], t["fill"]) for t in logs]).ravel()/100
    pf = vbt.Portfolio.from_orders(prices, size, fixed_fees=np.abs(size)*0.10,
                                   init_cash=1_000_000, allow_partial=False)
    net = np.rint(pf.trades.records_arr["pnl"]*100).astype(np.int64)
    return np.array_equal(net, [t["pnl"] for t in logs])


def run():
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    os.environ["MPLCONFIGDIR"] = str(OUTPUT/"mpl_cache")
    import vectorbt as vbt

    idx = read("quote_index")
    if idx["files"] != signatures(FILES) or tuple(read("base_recent_scope")["period"]) != PERIOD:
        return None
    positions, totals, stats = defaultdict(list), {}, {}
    for study, modes in (("first_contest", ("base", "close", "turn")), ("early_runner", ("runner",))):
        name = study+"_recent_0_"
        books, summary, fills = [read(name+k) for k in ("books", "summary", "trades")]
        for mode in modes:
            key = mode+"-0-0"
            logs, book = fills[mode], books[key]
            if (not fees_match(vbt, logs)
                    or any(t["exit"] >= u["entry"] for t, u in zip(logs, logs[1:]))):
                print("Fill audit failed", mode)
                return None
            cursor = 0
            for a, opened in zip(book[0], book[1], strict=True):
                group = logs[cursor:cursor+a[7]]
                cursor += len(group)
                if (len({local(t["entry"]) for t in group}) != opened
                        or sum(t["pnl"] for t in group) != a[3]
                        or (a[2] == "target_reached" and (opened < 4 or a[3] < 1000000))):
                    return None
                balance = 10000000
                for t in group:
                    if not (a[0] <= t["entry"] <= t["exit"] <= a[1]
                            and balance+t["pnl"] == t["balance"]):
                        return None
                    positions[t["entry"][:10]].append((mode, balance, t))
                    balance = t["balance"]
            if cursor != len(logs):
                return None
            totals[mode] = dict(count=cursor, gaps=0, daily=0, minimum=10000000)
            stats[mode] = summary[key]
    for d, orders in sorted(positions.items()):
        if not PERIOD[2] <= d < PERIOD[3]:
            return None
        day = get_day(d, idx["days"])
        q, opening = day.q, {}
        loc = {t: i for i, t in enumerate(q.stamps)}
        for mode, balance, trade in orders:
            i, j = loc[trade["entry"]], loc[trade["exit"]]
            side, ounces, stop = trade["side"], trade["ounces"], trade["stop"]
            entry = q.op[i]+(q.spread[i-1] if side > 0 else 0)+side*10
            out = q.op[j]+(q.spread[j-1] if side < 0 else 0)
            worst = q.low[i:j+1] if side > 0 else q.high[i:j+1]+q.spread[i-1:j]
            if (entry != trade["price"] or j > day.cutoff or
                    (stop is not None and np.any(side*(worst[:-1]-stop) <= 0))):
                return None
            if trade["fill"] != out-side*10 and not (
                    stop is not None and side*(worst[-1]-stop) <= 0 < side*(out-stop)
                    and trade["fill"] == stop-side*10):
                return None
            equity = balance+(side*(worst-entry)-10)*ounces
            equity[-1] = min(trade["balance"], balance+(side*(out-entry)-10)*ounces)
            row = totals[mode]
            row["gaps"] += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
            row["minimum"] = min(row["minimum"], int(equity.min()))
            date = local(trade["entry"])
            op = opening.setdefault((mode, date), balance)
            if date != local(trade["exit"]):
                split = next(k-i for k in range(i+1, j+1) if local(q.stamps[k]) != date)
                row["daily"] = max(row["daily"], op-int(equity[:split].min()))
                equity, op = equity[split:], balance
            row["daily"] = max(row["daily"], op-int(equity.min()))
    for m, row in totals.items():
        if any(row[k] != stats[m][k] for k in ("daily", "minimum", "gaps")):
            return None
    print(totals)
    return write("recent_fill_audit", dict(version=vbt.__version__, period=PERIOD, modes=totals))


if __name__ == "__main__":
    print(run())
