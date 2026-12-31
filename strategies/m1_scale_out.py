"""One 20 oz position, optionally reduce to 10 oz at the next open after +1R."""
import numpy as np

from .m1_accounts import DAILY, FLOOR, local, reset_if_due
from .m1_execution import valid
from .m1_lot_size import LoggedRisk, SizeBook, fill
from .m1_market import parse_start
from .m1_recover31 import PragueRisk


def reduction(trade, balance, target, ordinary):
    """Return the two fills only if the first one changes exposure before final exit."""
    i, side, entry, stop, end, price, market, marks = trade
    risk = (side*(entry-stop)+30)*20
    hits = np.flatnonzero(marks >= risk)
    if not hits.size:
        return None
    p = i+int(hits[0])+1
    if ordinary[3] and ordinary[0] <= p:
        return None
    first = int(market[p])-side*10
    if p == end and price == market[p]:
        return None
    paid = (side*(first-entry)-20)*10
    later = np.flatnonzero(marks[p-i:] >= 2*(target-balance-paid))
    if later.size:
        end = p+int(later[0])+1
        price = int(market[end])
    final = price-side*10
    return p, first, paid, end, final, (side*(final-entry)-20)*10, bool(later.size)


def mark_split(risk, day, opening, trade, result):
    """Mark 20 oz to the reduction open, then 10 oz from that open, with one entry."""
    i, side, entry, stop = trade[:4]
    p, first, paid, j, final, rest, _ = result
    before = risk.balance
    name = "long" if side > 0 else "short"
    # First segment ends with the first fill plus the remaining position marked
    # at the executable open. Never use this transient equity as closed profit.
    op = int(trade[6][p])
    interim = before+paid+(side*(op-entry)-10)*10
    saved = risk.closed_peak, risk.closed_dd
    PragueRisk.add(risk, day, dict(side=name, entry=entry/100, initial_stop=None,
                   exit=first/100, balance=interim/100), i, p, day_open=opening)
    risk.balance = before+paid
    risk.closed_peak = max(saved[0], risk.balance)
    risk.closed_dd = max(saved[1], risk.closed_peak-risk.balance)
    risk.trades -= 1
    PragueRisk.add(risk, day, dict(side=name, entry=entry/100, initial_stop=stop/100,
                   exit=final/100, balance=(risk.balance+rest)/100), p, j,
                   day_open=opening, ounces=10, entry_fee=100)
    if risk.audit.log is not None:
        stamps = day.q.stamps
        risk.audit.log.append(dict(entry=stamps[i], exit=stamps[j], side=side,
            price=entry, stop=stop, ounces=20, reduce_at=stamps[p], reduce_fill=first,
            reduce_pnl=paid, remaining=10, fill=final, pnl=paid+rest, balance=risk.balance))


class ScaleBook(SizeBook):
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
        risk = self.risk
        opening = risk.balance
        for trade in pair:
            if not valid(trade):
                return False
            i, side, entry, stop = trade[:4]
            ordinary = fill(trade, 20, risk.balance, opening, target=self.target)
            if ordinary is None:
                self.skipped.append(day.q.stamps[i])
                if day.times[i] >= 360:
                    break
                continue
            self.opened.add(local(day.q.stamps[i]))
            split = reduction(trade, risk.balance, self.target, ordinary)
            if split:
                mark_split(risk, day, opening, trade, split)
                j, triggered = split[3], split[-1]
            else:
                j, price, pnl, triggered = ordinary
                risk.add(day, dict(side="long" if side > 0 else "short", initial_stop=stop/100,
                         entry=entry/100, exit=price/100, balance=(risk.balance+pnl)/100),
                         i, j, day_open=opening)
            if risk.minimum < FLOOR or risk.daily_loss > DAILY or self.worst > DAILY:
                return False
            if triggered or j >= day.cutoff:
                break
        self.daily[day.date] = risk.balance-opening
        if risk.balance >= self.target:
            self.finish(parse_start(day.q.stamps[j]), "target_reached")
        return True
