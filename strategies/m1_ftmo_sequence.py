"""One active $100k account per alternative. Run python -B -m strategies.m1_ftmo_sequence."""

import csv
from datetime import datetime, timezone

from .m1_ftmo import INITIAL, OUNCES, PRAGUE, local_day
from .m1_ftmo_breakout import RECENT, RULES, StrategyAccount, market
from .m1_ftmo_target import elapsed_minutes
from .m1_ftmo_breaks import CALENDAR, LIMIT, MINUTE
from .m1_reclaim import ROOT, rows


START = "2020-01-01"


def midnight_utc(day):
    return datetime.fromisoformat(day).replace(tzinfo=PRAGUE).astimezone(timezone.utc).isoformat()


class Sequence:
    """Keep signal history outside the account. Replace only after a flat target exit."""

    def __init__(self, rule, stress=False, start=START):
        self.rule, self.stress = rule, stress
        self.label = rule
        self.ounces = OUNCES
        self.begin = midnight_utc(start)
        self.accounts = []
        self.finished_pnl = 0.0
        self.recent_base = None
        self.recent_begin = midnight_utc(RECENT)
        self.filtered = 0
        self.calendar = CALENDAR
        self.break_exits = set()

    @property
    def net(self):
        current = self.accounts[-1].equity - INITIAL if self.accounts else 0
        return round(self.finished_pnl + current, 2)

    def step(self, bar, *, force_exit=False, allow_entry=True):
        stamp, op, high, low, close, spread, new_spread, pivot, buy, sell, breakout, bounds, gap = bar
        if stamp < self.begin:
            return
        if self.recent_base is None and stamp >= self.recent_begin:
            self.recent_base = self.net
        a = self.accounts[-1] if self.accounts else None
        if a is None or a.status == "target_reached":
            if a is not None:
                self.finished_pnl = round(self.finished_pnl + a.balance - INITIAL, 2)
            strategy = "combined" if self.rule == "filtered" else self.rule
            a = StrategyAccount(strategy, local_day(stamp), self.stress, ounces=self.ounces)
            a.begin = stamp if self.accounts else self.begin
            self.accounts.append(a)
        if a.status != "pending":
            return
        phase = self.calendar.phase(stamp)
        if phase == "closed":
            a.book.pending = None
            if a.book.side:
                a.status, a.end = "failed_market_break", stamp
            return
        missed = None
        if a.book.side and a.last_quote:
            now = datetime.fromisoformat(stamp)
            if now - a.last_quote > MINUTE:
                if self.calendar.crossed(a.last_quote, now):
                    missed = "failed_market_break"
                elif now - a.last_quote - MINUTE > LIMIT:
                    missed = "failed_unverified_gap"
        if phase == "flatten" or missed:
            if a.book.side and (missed or not force_exit):
                self.break_exits.add(stamp)
            force_exit = True
        if a.book.side or a.book.pending:
            a.quote(stamp, op, high, low, close, spread, close_spread=new_spread, force_exit=force_exit)
        if missed and not a.status.startswith("failed"):
            a.status, a.end = missed, stamp
        if a.status != "pending":
            return
        if force_exit or (not allow_entry and not a.book.side):
            return
        if self.rule == "filtered" and breakout and gap < bounds[0] - bounds[1]:
            if not (a.book.side or buy or sell):
                self.filtered += 1
            breakout = 0
        if a.book.side or buy or sell or breakout:
            a.decide(stamp, close, new_spread, pivot, buy, sell, breakout, bounds)


def simulate(bars, start=START, rules=(*RULES, "filtered"), costs=(False, True)):
    paths = [Sequence(rule, stress, start) for stress in costs for rule in rules]
    last = ""
    for bar in market(bars):
        if bar is None:
            return None
        last = bar[0]
        for path in paths:
            path.step(bar)
    for path in paths:
        if path.accounts and path.accounts[-1].status == "pending":
            path.accounts[-1].end = last
    return [path for path in paths if path.accounts]


def write(paths, folder, prefix="m1_ftmo_sequence", *, include_lots=False):
    with (folder / f"{prefix}.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / f"{prefix}_accounts.csv"
    ).open("w", encoding="utf-8", newline="") as accounts, (
        folder / f"{prefix}_trades.csv"
    ).open("w", encoding="utf-8", newline="") as trades:
        stats, detail, ledger = csv.writer(summary), csv.writer(accounts), csv.writer(trades)
        stats.writerow(("cost", "rule", "targets", "within_90d", "failed", "last_status",
                        "last_balance", "last_equity", "min_equity", "max_daily_loss", "closed",
                        "net_usd", "recent_net_usd", "filtered_signals"))
        detail.writerow(("cost", "rule", "account", "begin_utc", "end_utc", "status", "minutes",
                         "closed", "balance", "equity", "min_equity", "max_daily_loss", "worst_utc",
                         "open_side", "entry_days", "holding_gaps", "risk_skips"))
        extra = ("lots",) if include_lots else ()
        ledger.writerow(("cost", "rule", "account", "source", "signal_utc", "side", "entry_utc",
                         "entry", "initial_stop", "exit_utc", "final_stop", "exit", "minutes",
                         "net_usd", "balance", *extra))
        for path in paths:
            key = ("stress" if path.stress else "normal", path.label)
            chain = path.accounts
            last = chain[-1]
            done = [a for a in chain if a.status == "target_reached"]
            recent = "" if path.recent_base is None or last.end < path.recent_begin else round(
                path.net - path.recent_base, 2)
            line = (*key, len(done), sum(elapsed_minutes(a.begin, a.end) <= 90 * 1440 for a in done),
                    int(last.status.startswith("failed")), last.status, last.balance, last.equity,
                    min(a.minimum for a in chain), max(a.max_daily for a in chain),
                    sum(len(a.book.trades) for a in chain), path.net, recent, path.filtered)
            stats.writerow(line)
            print(*line)
            for number, a in enumerate(chain, 1):
                detail.writerow((*key, number, a.begin, a.end, a.status, elapsed_minutes(a.begin, a.end),
                                 len(a.book.trades), a.balance, a.equity, a.minimum, a.max_daily,
                                 a.worst_stamp, a.book.side, len(a.open_days), a.gaps, a.skipped))
                before = INITIAL
                for i, (source, t, after) in enumerate(zip(a.sources, a.book.trades, a.settlements, strict=True)):
                    size = (a.sizes[i] / 100,) if include_lots else ()
                    ledger.writerow((*key, number, source, *t[:8], elapsed_minutes(t.entry_utc, t.exit_utc),
                                     round(after - before, 2), after, *size))
                    before = after


def main():
    paths = simulate(bar for bar in rows() if bar[0] >= "2019")
    if paths:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        write(paths, folder)


if __name__ == "__main__":
    main()
