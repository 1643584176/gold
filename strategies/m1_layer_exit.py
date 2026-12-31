"""Use first resolutions of nested recoveries to manage positions already open."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net
from .m1_fixed_clock import read, write
from .m1_intraday_layers import NAME as SOURCE, SOURCE as FROZEN, confirmed, layers
from .m1_market import prefix
from .m1_recent import PERIOD


LABEL = "layer_exit"
NAME = LABEL+"_recent_0_"
DEFERRED = ("extended", "retest", "either")
MODES = ("base", "failed", "recovered", "opposed", "ahead", "behind", *DEFERRED)


def directions(day, observed, plans):
    rows = confirmed(day, observed)
    if rows is None:
        return None
    paths, _, tests = layers(day, rows)
    events = {}
    for mode, side in (("failure", -1), ("success", 1)):
        if [day.q.stamps[k] for k in paths[mode]] != plans[mode]["eligible"]:
            return None
        for k in paths[mode]:
            seen = prefix(day, k)
            early = layers(seen, [r for r in rows if r["j"] < k])[0]
            if k in events or k not in early[mode]:
                return None
            events[k] = side
    floors = {v["decision"]: v["floor"] for v in tests.values() if v.get("first") == "failure"}
    return sorted(events.items()), floors


def follow(day, k, floor):
    """Only a later close can confirm the initial break. A recovery or gap cancels the wait."""
    q = day.q
    limit = min(len(q.close), day.cutoff-1)
    result = {}
    for j in range(k, limit):
        if day.times[j+1]-day.times[j] != 1:
            return dict(result, end="gap")
        if q.close[j] >= floor:
            return dict(result, end="reclaimed", back=j)
        if q.close[j] < q.low[k-1]:
            result.setdefault("extended", j+1)
        if q.high[j] >= floor:
            result.setdefault("retest", j+1)
        if result:
            result.setdefault("either", j+1)
        if len(result) == len(DEFERRED):
            return dict(result, end="confirmed")
    return dict(result, end="cutoff" if day.cutoff < len(q.close) else "pending")


def shorten(day, base, events, mode, delays=None):
    """An early close cancels retries tied to an unobserved stop. Keep independent orders."""
    trades, updates = [], {}
    q = day.q
    for original in base:
        i, side, _, stop, end, price, market = original[:7]
        trade = original
        for k, signal in events:
            if k > end:
                break
            if k <= i or signal != -side:
                continue
            if ((mode == "failed" or mode in DEFERRED) and signal != -1) or (
                    mode == "recovered" and signal != 1):
                continue
            if mode in DEFERRED:
                # Only the first conflict during this trade is eligible. Never re-arm.
                k = delays[k].get(mode)
                if k is None or k > end:
                    break
            ahead = side*(int(q.close[k-1])-int(q.close[i-1])) > 0
            if (mode == "ahead" and not ahead) or (mode == "behind" and ahead):
                continue
            # An opening stop or scheduled exit is already being executed at this open.
            if k == end and (price == int(market[k]) or side*(int(market[k])-stop) <= 0):
                break
            trade = cut(original, k)
            updates[q.stamps[i]] = dict(exit=q.stamps[k], pnl=net(trade), original=q.stamps[end],
                                        prior=net(original), ahead=bool(ahead))
            break
        trades.append(trade)
        if trade is not original and day.times[i] >= 360:
            break
    return tuple(trades), updates


class Planner:
    def __init__(self):
        self.events = read(SOURCE+"events")
        self.descents = read(FROZEN+"events")
        self.changes = {m: {} for m in MODES[1:]}
        self.waits = {}
        self.guards = {}

    def __call__(self, day, base, distance):
        frozen = self.descents[day.date]["events"]["frozen"]
        result = directions(day, frozen, self.events[day.date]["plans"])
        if result is None:
            return None
        events, floors = result
        waits = {}
        for k, floor in floors.items():
            outcome = follow(day, k, floor)
            for m in DEFERRED:
                at = outcome.get(m)
                if at and follow(prefix(day, at), k, floor).get(m) != at:
                    return None
            waits[k] = outcome
            self.waits[day.q.stamps[k]] = dict(outcome, floor=floor, low=int(day.q.low[k-1]), k=k)
        self.guards[day.date] = day.q.stamps[limited(day, base)[0][0]]
        paths = dict(base=base)
        for m in MODES[1:]:
            paths[m], updates = shorten(day, base, events, m, waits)
            self.changes[m].update(updates)
            if any(t[4] >= u[0] for t, u in zip(paths[m], paths[m][1:])):
                return None
        return paths, dict.fromkeys(MODES, {}), dict.fromkeys(MODES, limited(day, base)), {}, Counter()


def review(planner):
    logs, books, stats = (read(NAME+k) for k in ("trades", "books", "summary"))
    audit = {}
    for m in MODES[1:]:
        plan = planner.changes[m]
        taken = {}
        if any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:])):
            return None
        for t in logs[m]:
            row = plan.get(t["entry"])
            if not row or t["ounces"] != 20:
                continue
            if t["exit"] == row["exit"] and t["pnl"] == row["pnl"]:
                taken[t["entry"]] = row
            elif t["exit"] > row["exit"] and t["entry"] != planner.guards[t["entry"][:10]]:
                return None
        if not taken:
            return None
        base = {t["entry"]: t for t in logs["base"] if t["ounces"] == 20}
        direct = {k: row["pnl"]-base[k]["pnl"] for k, row in taken.items()
                  if k in base and row["exit"] < base[k]["exit"]}
        gain = stats[m+"-0-0"]["net"]-stats["base-0-0"]["net"]
        daily = books[m+"-0-0"][-1]
        if gain != sum(daily[d]-v for d, v in books["base-0-0"][-1].items()):
            return None
        audit[m] = dict(eligible=len(plan), actual=len(taken), taken=taken, matched=direct,
                        gain=gain, other=gain-sum(direct.values()))
    write(NAME+"waits", planner.waits)
    write(NAME+"events", planner.changes)
    return write(NAME+"audit", audit)


def run():
    planner = Planner()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=planner):
        return review(planner)
    return None


if __name__ == "__main__":
    print(run())
