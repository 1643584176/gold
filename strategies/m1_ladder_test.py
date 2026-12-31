"""Price-driven tests of two hypothetical liquidation levels. No added exposure."""
from collections import Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .m1_accounts import limited
from .m1_bollinger_replay import CachedBook, replay
from .m1_execution import order, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_scale_out import ScaleBook
from .m1_shift_timing import plan
from .m1_two_directions import step


LABEL = "ladder"
RULES = ("breakout", "resume", "reverse", "mix")
MODES = ("base", "half", *RULES, *("solo_"+r for r in RULES), "mix_half", "solo_mix_half")
LONDON = ZoneInfo("Europe/London")


def scan(day):
    """Freeze four successive virtual countertrend fills. A gap clears all state."""
    q, clock = day.q, day.times.tolist()
    close, spread, opens = q.close.tolist(), q.spread.tolist(), q.op.tolist()
    edge = datetime.fromisoformat(day.date).replace(hour=8, tzinfo=LONDON)
    london = edge.astimezone(timezone.utc).hour*60
    side, anchor, path, live = 0, 0, [], None
    events = {}
    for j in range(min(day.cutoff-1, len(close))):
        if not j or clock[j]-clock[j-1] != 1:
            side, anchor, path, live = 0, j, [], None
            width = step(day, j)
            continue
        # A step seen on close j-1 may first be priced at open j.
        diff = close[j-1]-close[anchor]
        if abs(diff) >= width:
            direction = 1 if diff > 0 else -1
            if direction != side:
                path = []
                side = direction
            anchor, width = j-1, step(day, j-1)
            actual = opens[j]+(spread[j-1] if side < 0 else 0)-side*10
            path.append((j, side*actual))
            if len(path) == 4:
                total = sum(p for _, p in path)
                tilted = total+path[2][1]+path[3][1]
                live = None
                if 2*tilted > 3*total:
                    live = dict(side=side, indices=[k for k, _ in path], equal4=total,
                                late6=tilted, peak=side*close[j-1], test=None, failed=None)
                path = []
        if live is None:
            continue
        s = live["side"]
        price = s*close[j]
        # Short baskets liquidate at Ask, long baskets at Bid. Both pay
        # 10 cents closing slippage and 20 cents total commission per ounce.
        cost = price+(spread[j] if s > 0 else 0)+30
        equal = 4*cost <= live["equal4"]
        late = 6*cost <= live["late6"]
        if live["test"] is None:
            live["peak"] = max(live["peak"], price)
            if equal:
                live = None
            elif late:
                live["test"] = j
            continue
        if live["failed"] is None:
            if late and not equal:
                continue
            label = "reverse" if equal else "resume"
            if not equal:
                live["failed"] = j
        elif equal:
            live = None
            continue
        elif price > live["peak"]:
            label = "breakout"
        else:
            continue
        if clock[j+1]-clock[j] == 1:
            events[j+1] = dict(live, rule=label, direction=-s if equal else s,
                               crosses_london=clock[live["indices"][0]] < london <= clock[j])
        if label != "resume":
            live = None
    return events


def execute(day, k, _, *, directions):
    tr = order(day, k, directions[k])
    return tr if valid(tr) else None


def route(mode):
    return mode.removeprefix("solo_").removesuffix("_half")


class Study:
    def __init__(self):
        self.days = {}

    def __call__(self, day, base, distance):
        events = scan(day)
        if any(scan(prefix(day, k)).get(k) != e for k, e in events.items()):
            print("Signal mismatch", day.date)
            return None
        paths = dict(base=base, half=base)
        guards = dict.fromkeys(paths, limited(day, base))
        plans = {}
        for mode in MODES[2:]:
            if mode.endswith("_half"):
                orig = mode.removesuffix("_half")
                paths[mode], guards[mode] = paths[orig], guards[orig]
                continue
            rule = route(mode)
            directions = {k: e["direction"] for k, e in events.items()
                          if rule in ("mix", e["rule"])}
            def enter(d, k, side):
                return execute(d, k, side, directions=directions)
            result = plan(day, base, directions, mode.startswith("solo_"), fill=enter)
            if result is None:
                print("Order conflict", day.date, mode)
                return None
            paths[mode], guards[mode], plans[mode] = result
        self.days[day.date] = dict(events={day.q.stamps[k]: e for k, e in events.items()},
                                   plans=plans)
        return paths, dict.fromkeys(MODES, {}), guards, {}, Counter(e["rule"] for e in events.values())


def make(now, mode, cost, log):
    cls = ScaleBook if mode.endswith("half") else CachedBook
    return cls(now, 20, cost, log=log)


def review(name, days):
    logs = read(name+"_trades")
    stats = {}
    for mode, rows in logs.items():
        counts = Counter()
        original = mode.removesuffix("_half")
        if any(t["exit"] >= u["entry"] for t, u in zip(rows, rows[1:])):
            return None
        for t in rows:
            if t["ounces"] == 1:
                continue
            d, stamp = t["entry"][:10], t["entry"]
            if "reduce_at" in t:
                counts["reductions"] += 1
                if not stamp < t["reduce_at"] <= t["exit"]:
                    return None
                pnl = sum((t["side"]*(price-t["price"])-20)*10
                          for price in (t["reduce_fill"], t["fill"]))
                if pnl != t["pnl"]:
                    return None
            if mode in ("base", "half"):
                continue
            extra = days[d]["plans"][original]["added"]
            if mode.startswith("solo_") or stamp in extra:
                event = days[d]["events"].get(stamp)
                if not event or t["side"] != event["direction"]:
                    return None
                counts[event["rule"]] += 1
                counts["orders"] += 1
                counts["london"] += int(event["crosses_london"])
                counts["net_extra"] += t["pnl"]
        if ((mode not in ("base", "half") and not counts["orders"])
                or (mode.endswith("half") and not counts["reductions"])):
            return None
        stats[mode] = counts
        print(mode, counts, flush=True)
    return stats


def run():
    study = Study()
    name = replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study, book_factory=make)
    if name:
        write(name+"_events", study.days)
        check = review(name, study.days)
        if check:
            return write(name+"_actual", check)


if __name__ == "__main__":
    print(run())
