"""Standalone XAUUSD M1 signal and paper execution. UTC times, prices and P&L in cents.

Feed one completed bid bar at a time to GoldStrategy.on_bar. Its pending intent is for
the NEXT minute only. This module never connects to a broker or sends orders.
"""
import csv
from collections import deque
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import NamedTuple

from .m1_ftmo_breaks import CALENDAR, holiday_risk

ROOT = Path(__file__).resolve().parents[1] / "data" / "market"
OZ = 20
FLOOR = 20
SLIP = 10
FEE = 200


class Bar(NamedTuple):
    day: str
    minute: int
    op: int
    high: int
    low: int
    close: int
    spread: int


class Intent(NamedTuple):
    day: str
    minute: int
    side: int
    stop: int
    leg: int
    sprint: bool


class Position(NamedTuple):
    plan: Intent
    price: int


class Fill(NamedTuple):
    day: str
    entry_minute: int
    leg: int
    side: int
    entry: int
    stop: int
    exit_day: str
    exit_minute: int
    price: int
    reason: str
    net: int


@lru_cache(maxsize=8192)
def cutoff(day):
    stamp = date.fromisoformat(day)
    if stamp.weekday() >= 5:
        return 0
    end = 1185 if stamp.weekday() == 4 else 1290
    covered = False
    for known, start, until in CALENDAR.periods:
        if known.date() > stamp:
            continue
        if start.date() < stamp < until.date():
            return 0
        if start.date() == stamp:
            covered = True
            end = min(end, max(0, start.hour*60+start.minute-15))
    return min(end, 945) if not covered and holiday_risk(stamp) else end


def distance(price):
    return min(8000, (price+199)//200)


def drift(bars, offset=0):
    """Four adjacent 30-minute moves. Offset 5 holds the latest price flat for 5 minutes."""
    p = bars[-1].close
    a = bars[-120+offset].op
    delta = p-a
    if 2*abs(delta) < distance(p):
        return 0
    b, c, e = bars[-91+offset].close, bars[-61+offset].close, bars[-31+offset].close
    d = 1 if delta > 0 else -1
    return d if (d*(b-a)>0)+(d*(c-b)>0)+(d*(e-c)>0)+(d*(p-e)>0) >= 3 else 0


class Strategy:
    """One continuous paper account. No profit target, reset, compounding or forced daily order."""

    def __init__(self, *, cost=1, delay=0, selective=True):
        self.cost, self.delay, self.selective = cost, delay, selective
        self.history = deque(maxlen=20)
        self.months = {}
        self.day = ""
        self.previous = None
        self.position = self.pending = None
        self.fills = []
        self.balance = self.peak = self.drawdown = 0
        self.gaps = self.stale = 0
        self.error = ""

    def begin(self, bar):
        if self.day and self.end:
            self.history.append((self.opening, self.previous.close, self.high-self.low))
            month = self.months.setdefault(self.day[:7], [self.opening, 0])
            month[1] = self.previous.close
        self.day, self.end = bar.day, cutoff(bar.day)
        self.opening, self.high, self.low = bar.op, bar.high, bar.low
        self.bars = deque(maxlen=121)
        self.last_side = self.leg = 0
        self.wait = None
        self.pending = None
        self.sprint = self.inside = False
        self.breakout = None
        self.enabled = len(self.history) == 20 and self.end > 360
        if self.enabled and self.selective:
            # Budget at most 5% of the typical daily range for one normal round trip.
            typical = median(r[2] for r in self.history)
            self.enabled = typical >= 20*(FLOOR+2*SLIP+2*FEE//OZ)
        last = (date.fromisoformat(self.day[:7]+"-01")-timedelta(days=1)).isoformat()[:7]
        self.reverse = (self.enabled and self.history[-1][1] < self.history[-3][0]
                        and all(m in self.months and self.months[m][1] < self.months[m][0]
                                for m in (last, self.day[:7])))

    def first(self, minute):
        b = self.bars
        if minute < 359 or len(b) < 6:
            return 0
        p = b[-1].close
        if minute <= 900 and len(b) >= 120:
            side, old = drift(b), self.last_side
            self.last_side = side
            if minute >= 360 and side and old != side:
                if side*(p-b[-2].close) > 0 or drift(b, 5) == side:
                    return -1 if self.reverse and side == 1 else side
        if minute >= 900 and not self.selective:
            prior = list(b)[-6:-1]
            return int(p > max(r.high for r in prior))-int(p < min(r.low for r in prior))
        return 0

    def second(self, bar):
        elapsed = bar.minute-self.wait
        if elapsed <= 30:
            self.box_high = max(self.box_high, bar.high)
            self.box_low = min(self.box_low, bar.low)
            return 0
        inside = self.box_low <= bar.close <= self.box_high
        if self.breakout is None:
            if inside:
                return 0
            if not self.sprint:
                return self.side
            self.breakout = bar.minute
        else:
            age = bar.minute-self.breakout
            if (self.inside and not inside) or age > 15:
                self.wait = None
            elif inside:
                self.inside = True
                if age >= 4:
                    return self.side
        return 0

    def close(self, bar, quote, reason):
        plan, price = self.position
        out = quote-plan.side*SLIP*self.cost
        net = (out-price)*plan.side*OZ-2*FEE*self.cost
        fill = Fill(plan.day, plan.minute, plan.leg, plan.side, price, plan.stop,
                    bar.day, bar.minute, out, reason, net)
        self.fills.append(fill)
        self.position = None
        self.balance += net
        self.peak = max(self.peak, self.balance)
        self.drawdown = max(self.drawdown, self.peak-self.balance)
        if plan.leg == 1 and reason == "stop":
            self.wait = bar.minute
            self.side, self.sprint = plan.side, plan.sprint
            self.box_high, self.box_low = 0, 10**9
        return fill

    def on_bar(self, bar):
        """Consume a fully closed UTC minute. Pending decisions never see the fill bar."""
        prev = self.previous
        if self.error:
            return None
        if not (0 <= bar.minute < 1440 and 0 < bar.low <= bar.op <= bar.high
                and bar.low <= bar.close <= bar.high and bar.spread >= 0):
            self.error = "Invalid bid bar or spread"
            return None
        if prev and (bar.day < prev.day or (bar.day == prev.day and bar.minute <= prev.minute)):
            self.error = "Duplicate or non-increasing minute"
            return None
        new = self.day != bar.day
        if new:
            self.begin(bar)
        gap = new or bar.minute != prev.minute+1
        if gap:
            self.bars.clear()
            self.last_side = 0
            self.wait = self.pending = None
            if self.position:
                self.gaps += 1
        self.previous = bar
        self.high, self.low = max(self.high, bar.high), min(self.low, bar.low)
        self.bars.append(bar)
        spread = max(FLOOR, prev.spread if prev else FLOOR)*self.cost
        if self.pending and bar.minute == self.pending.minute:
            s = self.pending
            self.pending = None
            bid_exit = bar.op+(spread if s.side < 0 else 0)
            risk = (bid_exit-s.stop)*s.side
            if (bar.minute < self.end and risk > 0
                    and (not self.selective or (spread <= 2*FLOOR*self.cost
                                                and 4*risk <= 5*distance(bar.op)))):
                price = bar.op+(spread if s.side > 0 else 0)+s.side*SLIP*self.cost
                self.position = Position(s, price)
            else:
                self.stale += 1
        if self.position:
            s = self.position.plan
            ask = spread if s.side < 0 else 0
            quote = bar.op+ask
            if new or bar.minute >= self.end:
                return self.close(bar, quote, "missing_cutoff" if new else "cutoff")
            extreme = (bar.low if s.side > 0 else bar.high)+ask
            if s.side*(extreme-s.stop) <= 0:
                return self.close(bar, quote if s.side*(quote-s.stop) <= 0 else s.stop, "stop")
            return None
        minute = bar.minute+1+self.delay
        if not self.enabled or self.pending or minute >= self.end:
            return None
        if not self.leg:
            side = self.first(bar.minute+1)
        elif self.wait is not None:
            side = self.second(bar)
        else:
            return None
        if side:
            self.leg += 1
            self.wait = None
            stop = bar.close-side*distance(bar.close)+(max(FLOOR, bar.spread)*self.cost if side < 0 else 0)
            sprint = len(self.bars) >= 120 and 4*side*(bar.close-self.bars[-5].op) >= distance(bar.close)
            self.pending = Intent(bar.day, minute, side, stop, self.leg, sprint)
            return self.pending
        return None


def history(start="2010-11-01", end="9999-12-31", files=None):
    for path in (sorted(ROOT.glob("XAUUSD_M1_*.csv")) if files is None else files):
        with path.open(encoding="utf-8") as stream:
            next(stream)
            for line in stream:
                day = line[:10]
                if day < start:
                    continue
                if day >= end:
                    break
                t, o, h, l, c, _, spread, _ = line.split(",")
                yield Bar(day, int(t[11:13])*60+int(t[14:16]), round(float(o)*100),
                          round(float(h)*100), round(float(l)*100), round(float(c)*100), int(spread))


def run(models, bars):
    for bar in bars:
        for engine in models.values():
            engine.on_bar(bar)
            if engine.error:
                print(engine.error, bar.day, bar.minute)
                return False
    return True


class Gate:
    """Keep tracking all opportunities at twice normal costs, even while paused."""

    def __init__(self):
        self.days = deque(maxlen=252)
        self.allowed = False

    def settle(self, net, count):
        self.days.append((net, count))
        self.allowed = (len(self.days) == self.days.maxlen
                        and sum(n for _, n in self.days) >= 50
                        and sum(p for p, _ in self.days) > max(p for p, _ in self.days))


class GoldStrategy:
    """Paper strategy. Permission for each new session is determined before its first bar."""

    def __init__(self, *, stress=False):
        self.shadow = Strategy(cost=2)
        self.paper = Strategy()
        self.models = {"normal": self.paper}
        if stress:
            self.models.update(double=self.shadow, late=Strategy(delay=1))
        self.gate = Gate()
        self.fills = {name: [] for name in self.models}
        self.eligible = set()
        self.day = ""
        self.error = ""
        self.last_balance = self.last_count = 0

    @property
    def position(self):
        p = self.paper.position
        return p if p and p.plan.day in self.eligible else None

    @property
    def pending(self):
        p = self.paper.pending
        return p if p and p.day in self.eligible and not self.error else None

    def on_bar(self, bar):
        if self.error:
            return None
        if bar.day != self.day:
            s = self.shadow
            if self.day and s.end:
                self.gate.settle(s.balance-self.last_balance, len(s.fills)-self.last_count)
            self.last_balance, self.last_count = s.balance, len(s.fills)
            self.day = bar.day
            if self.gate.allowed and cutoff(bar.day):
                self.eligible.add(bar.day)
        shadow_event = self.shadow.on_bar(bar)
        if self.shadow.error:
            self.error = self.shadow.error
            return None
        result = None
        for name, model in self.models.items():
            event = shadow_event if model is self.shadow else model.on_bar(bar)
            if model.error:
                self.error = model.error
                return None
            if event is not None and event.day in self.eligible:
                if isinstance(event, Fill):
                    self.fills[name].append(event)
                if name == "normal":
                    result = event
        return result


def metrics(fills, start, end):
    group = [t for t in fills if start <= t.exit_day < end]
    balance = peak = dd = 0
    totals = {}
    for t in group:
        balance += t.net
        peak = max(peak, balance)
        dd = max(dd, peak-balance)
        totals[t.exit_day] = totals.get(t.exit_day, 0)+t.net
    return dict(trades=len(group), net=balance/100, closed_dd=dd/100,
                without_best_five_days=(balance-sum(sorted(
                    (v for v in totals.values() if v > 0), reverse=True)[:5]))/100,
                overnight=sum(t.day != t.exit_day for t in group))


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Replay closed UTC XAUUSD M1 bars without placing orders.")
    parser.add_argument("--file", type=Path, action="append", help="MT5 CSV in chronological order. Repeat for multiple files.")
    parser.add_argument("--stress", action="store_true", help="Also replay double costs and one minute late entry.")
    parser.add_argument("--from-date", default="2011-01-01", help="First date included in the totals, YYYY-MM-DD.")
    parser.add_argument("--until", default="9999-12-31", help="Exclusive UTC end date.")
    args = parser.parse_args()
    engine = GoldStrategy(stress=args.stress)
    try:
        start, end = date.fromisoformat(args.from_date), date.fromisoformat(args.until)
        if start >= end:
            print("Start must precede end.")
            return
        # Retain warm-up even when displaying only a later period.
        bars = history("0001-01-01", args.until, args.file)
        if not run({"gold": engine}, bars):
            return
    except (OSError, ValueError, IndexError, OverflowError) as error:
        print("Stopped reading quotes", error)
        return
    last = engine.paper.previous
    if not last:
        print("No quotes in range.")
        return
    print(f"Paper only. Last closed bar {last.day} {last.minute//60:02d}:{last.minute%60:02d} UTC")
    if engine.position:
        pos = engine.position
        print("Open position", pos.plan.side, "entry", pos.price/100, "stop", pos.plan.stop/100)
    elif engine.pending:
        plan = engine.pending
        print("Next open subject to spread and gap checks", plan.minute, "side", plan.side, "stop", plan.stop/100)
    elif len(engine.gate.days) < 252:
        print("Warming up", len(engine.gate.days), "/ 252 prior sessions")
    else:
        print("Flat" if engine.gate.allowed else "Paused. Tracking signals at double costs.")
    for name, rows in engine.fills.items():
        print(name, json.dumps(metrics(rows, args.from_date, args.until)))


if __name__ == "__main__":
    main()
