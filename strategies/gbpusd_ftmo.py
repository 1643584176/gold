"""Serial 2-Step evaluations and a separate 14-calendar-day project test."""
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, timedelta

from .gbpusd_m1 import MODES, OUTPUT, prepare
from .m1_accounts import DAILY, FLOOR, INITIAL
from .m1_window_ceiling import disjoint


DAY = timedelta(days=1)
PERIODS = {
    "main": ("2020-01-01", "2026-12-30"),
    "recent": ("2025-01-07", "2026-12-30"),
    "early": ("2017-01-01", "2020-01-01"),
}


@dataclass
class Phase:
    start: date
    stage: str
    balance: int = INITIAL
    peak: int = INITIAL
    minimum: int = INITIAL
    daily: int = 0
    dd: int = 0
    days: int = 0
    trades: int = 0
    holes: int = 0

    def step(self, trades, opening, cost):
        target = INITIAL + (500_000 if self.stage == "verification" else 1_000_000)
        if trades:
            self.days += 1
        if opening <= INITIAL-200_000 or self.balance >= target:
            trades = trades[:1]
        for n, trade in enumerate(trades, 1):
            before = self.balance
            low = before + trade.low - cost
            self.minimum = min(self.minimum, low)
            self.dd = max(self.dd, self.peak-low, trade.dd)
            self.peak = max(self.peak, before+trade.high-cost)
            self.daily = max(self.daily, opening-low)
            self.balance += trade.pnl-cost
            self.trades += 1
            self.holes += bool(trade.gaps)
            if self.daily > DAILY or self.minimum < FLOOR:
                return "breach", n
            if self.balance <= FLOOR+100_000:
                return "retired", n
            if self.balance >= target:
                return ("passed" if self.days >= 4 else None), n
        return None, len(trades)


def replay(plans, start, end, project=False, cost=0, log=False, idle_limit=None):
    """One live account. Reset capital between phases, never reuse a trading day."""
    account = Phase(start, "challenge")
    rows, journal, daily = [], [], {}
    carry = None
    idle = 0
    for offset in range((end-start).days):
        now = start + DAY*offset
        if now < account.start:
            continue
        stamp = now.isoformat()
        trades = plans.get(stamp, ())
        opening = account.balance if carry is None else carry
        carry = None
        status, count = account.step(trades, opening, cost)
        idle = 0 if count else idle+1
        if idle_limit and idle >= idle_limit:
            status = "inactive"
        for trade in trades[:count]:
            close = trade.exit[:10]
            net = trade.pnl-cost
            daily[close] = daily.get(close, 0)+net
            if close != stamp:
                carry = account.balance-net
            if log:
                journal.append(dict(phase=account.start.isoformat(), **vars(trade)))
        daily.setdefault(stamp, 0)
        last = now
        if carry is not None:
            last = date.fromisoformat(close)
        late = project and last >= account.start + 14*DAY
        if late and status != "breach":
            # The first tradable quote arrived after expiry. Never award a pass.
            status = "timeout"
        elif project and not status and now >= account.start + 13*DAY:
            status = "timeout"
        if status:
            rows.append(dict(**vars(account), end=now if late else last, status=status,
                             late_settlement=late))
            advance = not project and status == "passed" and account.stage == "challenge"
            account = Phase((now if late else last)+DAY, "verification" if advance else "challenge")
            carry = None
            idle = 0
    if account.start < end or account.stage == "verification":
        rows.append(dict(**vars(account), end=end-DAY, status="pending"))
    return rows, journal, daily


def metrics(rows, project):
    attempts = []
    running = holes = clean = 0
    for r in rows:
        running += r["balance"]-INITIAL
        holes += r["holes"]
        if r["status"] == "pending":
            continue
        if not project and r["stage"] == "challenge" and r["status"] == "passed":
            continue
        attempts.append((r["status"], running))
        clean += r["status"] == "passed" and not holes
        running = holes = 0
    outcomes = Counter(s for s, _ in attempts)
    return dict(passed=outcomes["passed"], ended=len(attempts), gap_free_passes=clean,
                late=sum(r.get("late_settlement", False) for r in rows),
                challenge=sum(r["stage"] == "challenge" and r["status"] == "passed" for r in rows),
                retired=outcomes["retired"], breach=outcomes["breach"], inactive=outcomes["inactive"],
                losing=sum(p < 0 for _, p in attempts),
                positive_timeout=sum(p > 0 and s == "timeout" for s, p in attempts),
                pending=int(rows[-1]["status"] == "pending"),
                net=sum(r["balance"]-INITIAL for r in rows)/100,
                daily=max(r["daily"] for r in rows)/100,
                dd=max(r["dd"] for r in rows)/100,
                minimum=min(r["minimum"] for r in rows)/100,
                trades=sum(r["trades"] for r in rows), holes=sum(r["holes"] for r in rows))


def windows(plans, start, end):
    wins = []
    total = 0
    for stamp in plans:
        now = date.fromisoformat(stamp)
        if now < start or now+14*DAY > end:
            continue
        total += 1
        rows, _, _ = replay(plans, now, now+14*DAY, project=True)
        if rows[0]["status"] == "passed":
            wins.append((stamp, rows[0]["end"].isoformat()))
    return dict(total=total, wins=wins, disjoint=disjoint(wins))


def save(name, data):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / (name+".json")).write_text(json.dumps(data, default=str), encoding="utf-8")


def evaluate(days, modes=MODES, name="levels"):
    summary = {}
    for period, bounds in PERIODS.items():
        start, end = map(date.fromisoformat, bounds)
        for project in (False, True):
            tag = period + ("_14" if project else "_2step")
            base = {}
            for mode in modes:
                plans = {day: d[mode] for day, d in days.items()}
                key = tag+"_"+mode
                rows, journal, daily = replay(plans, start, end, project, log=True)
                stats = metrics(rows, project)
                if stats["trades"] != len(journal) or sum(daily.values()) != round(stats["net"]*100):
                    return None
                if mode == modes[0]:
                    base = daily
                diffs = sorted(daily.get(d, 0)-base.get(d, 0) for d in daily.keys() | base.keys())
                stats["delta_ex5"] = sum(diffs[:-5])/100
                stats["years"] = {y: sum(p for d, p in daily.items() if d.startswith(y))/100
                                  for y in sorted({d[:4] for d in daily})}
                save(name+"_"+key, dict(accounts=rows, trades=journal, daily=daily))
                print(key, stats, flush=True)
                stats["offsets"] = [metrics(replay(plans, start+i*DAY, end, project)[0], project)
                                    for i in range(14)]
                stats["stress"] = {c: metrics(replay(plans, start, end, project, c*100)[0], project)
                                   for c in (4, 8, 20)}
                if project:
                    stats["windows"] = windows(plans, start, end)
                summary[key] = stats
    save(name+"_summary", summary)
    return summary


if __name__ == "__main__":
    data = prepare("2017-01-01", "2026-12-30")
    if data:
        save("plans", {d: {m: [asdict(t) for t in seq] for m, seq in plans.items()}
                       for d, plans in data.items()})
        evaluate(data)
