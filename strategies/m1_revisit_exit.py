"""Keep entries unchanged. Test closing a position on a conflicting second rebound."""
from collections import Counter, defaultdict

from .m1_accounts import limited
from .m1_clock_replay import PERIODS
from .m1_execution import cut, net
from .m1_fixed_clock import read, write
from .m1_market import FILES
from .m1_revisit_replay import replay
from .m1_revisit_review import compare
from .m1_window_ceiling import disjoint, opportunity


MODES = ("base", "exit")


def exits(day, base, rows, audit):
    """Apply the earliest opposing signal while invested. No automatic reversal."""
    trades = []
    for trade in base:
        i, side, _, stop, end, price, market = trade[:7]
        changed = False
        for r in rows:
            k = r["k"]
            if r.get("direction") != -side or not i < k <= end:
                continue
            # An existing scheduled exit or opening stop still takes precedence.
            if k == end and (price == int(market[k]) or side*(int(market[k])-stop) <= 0):
                break
            earlier = cut(trade, k)
            audit[day.q.stamps[i]] = dict(exit=day.q.stamps[k], original=day.q.stamps[end],
                                          pnl=net(earlier), reference=net(trade))
            trade, changed = earlier, True
            break
        trades.append(trade)
        if changed and day.times[i] >= 360:
            break
    return (dict(base=base, exit=tuple(trades)), {m: {} for m in MODES},
            dict.fromkeys(MODES, limited(day, base)), {})


def evaluate(period, audit):
    actual = read(f"opposed_{period}_trades")["exit"]
    decisions = read(f"opposed_{period}_selection")
    stats = read(f"opposed_{period}_summary")
    windows = read(f"opposed_{period}_windows")
    fills = []
    for t in actual:
        row = audit.get(t["entry"])
        if not row or decisions[t["entry"][:10]]["exit"]["regular_only"]:
            continue
        if t["exit"] > row["exit"] or t["exit"] == row["exit"] and t["pnl"] != row["pnl"]:
            return None
        if t["exit"] == row["exit"]:
            fills.append(t["entry"])
    paths = defaultdict(list)
    for t in read(f"second_{period}_trades")["base"]:
        paths[t["entry"][:10]].append(t)
    taken = {(t["entry"][:10], t["event"]) for t in read(f"second_{period}_trades")["guard"]
             if "event" in t}
    attribution = defaultdict(Counter)
    for d, data in read(f"second_{period}_events").items():
        for i, r in enumerate(data["events"]):
            if "orders" not in r:
                continue
            pos = next((t for t in paths[d] if t["entry"] < r["entry"] <= t["exit"]), None)
            label = "other"
            if (d, i) in taken:
                label = "filled"
            elif pos:
                label = "aligned" if pos["side"] == r["direction"] else "opposed"
            attribution[label][r["race"]] += 1
    wins = [w for group in windows.values() for w in group if w[2] == "target_reached"]
    result = dict(plans=audit, fills=fills, attribution=attribution,
                  sensitivity=compare("exit", stats), joint=len(disjoint(wins)),
                  windows=opportunity(windows["exit"])[:3])
    print(period, len(audit), len(fills), result["windows"], attribution, flush=True)
    return write(f"opposed_{period}_review", result)


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, _, start, end in PERIODS:
        audit = {}
        def builder(day, base, rows):
            return exits(day, base, rows, audit)
        if not replay(period, start, end, idx["days"], study="opposed",
                      modes=MODES, builder=builder, source="second"):
            return None
        if not evaluate(period, audit):
            return None
    return True


if __name__ == "__main__":
    print(run())
