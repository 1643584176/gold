"""Compare room back to a frozen peak and the effect of preserving defensive headroom."""
from collections import Counter

from .m1_account_risk import INITIAL
from .m1_accounts import TARGET, defensive, limited, reset_if_due
from .m1_bollinger_replay import CachedBook, replay
from .m1_execution import costlier, net, stop_distance
from .m1_fixed_clock import read, write
from .m1_intraday_density import zone
from .m1_intraday_descent import NAME as SOURCE, descent, observe
from .m1_intraday_vacancy import priority
from .m1_market import prefix
from .m1_recent import PERIOD


LABEL = "descent_reserve"
NAME = LABEL+"_recent_0_"
CONTROLS = ("base", "all_day", "step_step", "median", "held")
PROTECTED = {"reserve": "median", "reserve_held": "held"}
MODES = (*CONTROLS, "room", "through", *PROTECTED)
DEFENSIVE_BALANCE = INITIAL-200_000


def projected_loss(day, k, extra):
    """Use only the preceding close and spread. The actual next open may gap."""
    q = day.q
    return 20*(stop_distance(q.close[k-1])+int(q.spread[k-1])+40+extra)


def price_context(day, history):
    room, through, matched = set(), set(), set()
    for row in history.values():
        k = row["hit"].get("median")
        if k is None:
            continue
        j = row["j"]
        snap = prefix(day, j+1)
        z = zone(snap, j)
        frozen = descent(snap, j, z["lo"], z["hi"])
        if not frozen or any(row[key] != v for key, v in frozen.items()):
            return None
        seen = prefix(day, k)
        if observe(seen, frozen).get("median") != k:
            return None
        matched.add(k)
        remaining = frozen["high"]-int(seen.q.close[-1])
        if remaining > int(seen.q.spread[-1])+40:
            room.add(k)
        elif remaining <= 0:
            through.add(k)
    return dict(room=tuple(sorted(room)), through=tuple(sorted(through)), median=tuple(sorted(matched)))


class Schedule:
    """Each rejected extra must restore displaced instructions and re-evaluate later signals."""
    def __init__(self, day, base):
        self.day = day
        self.base = base
        self.variants = {}
        self.priced = {}

    def path(self, times):
        if times not in self.variants:
            result = priority(self.day, self.base, times, True)
            if result is None:
                return None
            trades, details = result
            if any(a[4] >= b[0] for a, b in zip(trades, trades[1:])):
                return None
            self.variants[times] = trades, set(details["added"])
        return self.variants[times]

    def select(self, times, balance, cost):
        blocked = []
        while True:
            plan = self.path(times)
            if plan is None:
                return None
            trades, additions = plan
            cash = balance
            ended = False
            for t in trades:
                if ended:
                    continue
                k = t[0]
                if self.day.q.stamps[k] in additions:
                    loss = projected_loss(self.day, k, cost)
                    if cash-loss <= DEFENSIVE_BALANCE:
                        blocked.append([self.day.q.stamps[k], cash, loss])
                        times = tuple(i for i in times if i != k)
                        break
                # The next decision, if any, occurs after this position has settled.
                # A trigger ends the session even if the next open gives back the target.
                ended = bool(t[7].size and int(t[7].max())-20*cost >= TARGET-cash)
                cash += net(t)-20*cost
            else:
                key = times, cost
                if key not in self.priced:
                    self.priced[key] = tuple(costlier(t, cost) for t in trades) if cost else trades
                return self.priced[key], additions, blocked, key


class ReserveBook(CachedBook):
    def __init__(self, start, mode, cost, log, planner):
        super().__init__(start, 20, cost, log=log)
        self.mode, self.cost, self.planner = mode, cost, planner

    def step(self, day, now, pair, cache):
        reset_if_due(self, now)
        if self.finishing or defensive(self, now):
            return super().step(day, now, pair, cache)
        schedule = self.planner.schedule
        if schedule.day is not day:
            return False
        times = self.planner.times[PROTECTED[self.mode]]
        result = schedule.select(times, self.risk.balance, self.cost)
        if result is None:
            return False
        trades, additions, blocked, key = result
        count = len(self.log) if self.log is not None else 0
        skipped = len(self.skipped)
        if not super().step(day, now, trades, cache.setdefault(key, {})):
            return False
        # A skipped order would invalidate the cash used for later admission checks.
        if len(self.skipped) != skipped:
            return False
        if self.log is not None:
            fills = self.log[count:]
            if len(fills) > len(trades) or any(
                    t["entry"] in additions and
                    t["balance"]-t["pnl"]-projected_loss(day, u[0], self.cost) <= DEFENSIVE_BALANCE
                    for t, u in zip(fills, trades)):
                return False
            if any([t["entry"], t["side"], t["price"], t["stop"]] !=
                   [day.q.stamps[u[0]], u[1], u[2], u[3]] or t["exit"] > day.q.stamps[u[4]]
                   for t, u in zip(fills, trades)):
                return False
            self.planner.record[day.date][self.mode] = dict(
                blocked=blocked, extra=[t["entry"] for t in fills if t["entry"] in additions])
        return True


class Planner:
    def __init__(self, source):
        self.source = source
        self.record = {}

    def book(self, start, mode, cost, log):
        if mode in PROTECTED:
            return ReserveBook(start, mode, cost, log, self)
        return CachedBook(start, 20, cost, log=log)

    def __call__(self, day, base, distance):
        data = self.source[day.date]
        pos = {s: i for i, s in enumerate(day.q.stamps)}
        self.schedule = Schedule(day, base)
        self.times = price_context(day, data["events"]["frozen"])
        if self.times is None:
            return None
        self.record[day.date] = {}
        for m in CONTROLS[1:]:
            slots = tuple(pos[s] for s in data["plans"][m]["eligible"])
            if m == "median" and slots != self.times[m]:
                return None
            self.times[m] = slots
        paths = dict(base=base)
        for mode in MODES[1:]:
            key = PROTECTED.get(mode, mode)
            plan = self.schedule.path(self.times[key])
            if plan is None:
                return None
            paths[mode] = plan[0]
            if mode not in PROTECTED:
                self.record[day.date][mode] = dict(eligible=len(self.times[key]), extra=sorted(plan[1]))
        guards = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), guards, {}, Counter()


def review(planner):
    books, logs, windows = (read(NAME+k) for k in ("books", "trades", "windows"))
    old, trades, old_windows = (read(SOURCE+k) for k in ("books", "trades", "windows"))
    for m in CONTROLS:
        if (logs[m] != trades[m] or windows[m] != old_windows[m] or
                any(v != old[k] for k, v in books.items() if k.startswith(m+"-"))):
            return None
    audit = {}
    for m in MODES[1:]:
        additions = {k for r in planner.record.values() for k in r.get(m, {}).get("extra", [])}
        blocked = [item for r in planner.record.values() for item in r.get(m, {}).get("blocked", [])]
        actual = [t for t in logs[m] if t["entry"] in additions and t["ounces"] == 20]
        if not actual or any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:])):
            return None
        if any(cash-loss > DEFENSIVE_BALANCE for _, cash, loss in blocked):
            return None
        audit[m] = dict(added=len(actual), extra_net=sum(t["pnl"] for t in actual), blocked=blocked)
    write(NAME+"events", planner.record)
    return write(NAME+"audit", audit)


def run():
    planner = Planner(read(SOURCE+"events"))
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=planner, book_factory=planner.book):
        return review(planner)
    return None


if __name__ == "__main__":
    print(run())
