"""Six ordered exit levels for one 20 oz trade, no pyramiding or hedging."""
import numpy as np

from .m1_accounts import DAILY, FLOOR, floor, local, reset_if_due
from .m1_execution import valid
from .m1_lot_size import LoggedRisk, SizeBook
from .m1_market import parse_start
from .m1_recover31 import PragueRisk


SIZES = (3, 3, 4, 3, 3, 4)


def stages(trade, width, extra):
    """Follow the original net-price ladder even in execution cost stresses."""
    i, side, entry, _, end, price, market, marks = trade
    exits = {}
    peak = np.maximum.accumulate(marks+20*extra)
    for n, size in enumerate(SIZES, 1):
        at = i+1+int(peak.searchsorted(((n*width+5)//6)*20))
        if at > end or (at == end and price == market[end]):
            break
        exits[at] = exits.get(at, 0)+size
    # The sixth target is already the scheduled full exit at the open.
    remaining, paid, start = 20, 0, i
    marked = marks.copy()
    legs = []
    for k, oz in exits.items():
        marked[start-i:k-i] = paid+(marks[start-i:k-i]//20)*remaining
        px = int(market[k])-side*10
        pnl = oz*(side*(px-entry)-20)
        legs.append((k, oz, px, pnl))
        paid += pnl
        start, remaining = k, remaining-oz
    marked[start-i:] = paid+(marks[start-i:]//20)*remaining
    return marked, legs


def settle(risk, day, tr, profile, opening, target):
    """Recheck the account target after each partial. Count the position only once."""
    i, side, entry, stop, j, raw, market = tr[:7]
    marked, legs = profile
    hits = np.flatnonzero(marked >= target-risk.balance)
    if hits.size:
        j = i+int(hits[0])+1
        raw = int(market[j])
    fill = raw-side*10
    name = "long" if side > 0 else "short"
    before, start, remaining = risk.balance, i, 20
    reductions = []
    for k, size, price, paid in legs:
        if k > j or (k == j and raw == market[k]):
            break
        if size >= remaining:
            return None
        realized = risk.balance+paid
        interim = realized+(side*(int(market[k])-entry)-10)*(remaining-size)
        closed = risk.closed_peak, risk.closed_dd
        PragueRisk.add(risk, day, dict(side=name, entry=entry/100, initial_stop=None,
                       exit=price/100, balance=interim/100), start, k, day_open=opening,
                       ounces=remaining, entry_fee=10*remaining)
        risk.balance = realized
        risk.closed_peak = max(closed[0], realized)
        risk.closed_dd = max(closed[1], risk.closed_peak-realized)
        risk.trades -= 1
        remaining -= size
        start = k
        reductions.append([day.q.stamps[k], size, price, paid])
    final = risk.balance+(side*(fill-entry)-20)*remaining
    PragueRisk.add(risk, day, dict(side=name, entry=entry/100, initial_stop=stop/100,
                   exit=fill/100, balance=final/100), start, j, day_open=opening,
                   ounces=remaining, entry_fee=10*remaining)
    if risk.audit.log is not None:
        risk.audit.log.append(dict(entry=day.q.stamps[i], exit=day.q.stamps[j], side=side,
            ounces=20, price=entry, stop=stop, fill=fill, reductions=reductions,
            remaining=remaining, pnl=final-before, balance=final))
    return j, bool(hits.size)


class GridBook(SizeBook):
    def __init__(self, now, extra, *, log, tight):
        super().__init__(now, 20, extra, log=log)
        self.extra, self.tight = extra, tight

    def step(self, day, now, pair, cache):
        if now.date() < self.start.date():
            return True
        reset_if_due(self, now)
        if self.finishing:
            return super().step(day, now, pair, cache)
        if not isinstance(self.risk, LoggedRisk):
            self.risk = LoggedRisk()
            self.risk.audit = self
            self.risk.date = None
        r = self.risk
        opening = r.balance
        for tr in pair:
            i, s, entry, stop = tr[:4]
            if not valid(tr):
                return False
            if r.balance-(s*(entry-stop)+30)*20 < floor(opening):
                self.skipped.append(day.q.stamps[i])
                if day.times[i] >= 360:
                    break
                continue
            key = (self.tight, self.extra, i)
            if key not in cache:
                ref = int(day.q.close[i-1])+(int(day.q.spread[i-1]) if s < 0 else 0)
                width = 60 if self.tight else abs(ref-stop)//2
                cache[key] = stages(tr, width, self.extra)
            self.opened.add(local(day.q.stamps[i]))
            result = settle(r, day, tr, cache[key], opening, self.target)
            if not result or r.minimum < FLOOR or r.daily_loss > DAILY or self.worst > DAILY:
                return False
            j, triggered = result
            if triggered or j >= day.cutoff:
                break
        self.daily[day.date] = r.balance-opening
        if r.balance >= self.target:
            self.finish(parse_start(day.q.stamps[j]), "target_reached")
        return True
