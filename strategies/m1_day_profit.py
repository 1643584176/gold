"""Same frozen entries, compare letting winners run to settling a day's share."""
from multiprocessing import Pool

import numpy as np

from .m1_accounts import TARGET, deadline, limited, reset_if_due
from .m1_bollinger_replay import replay
from .m1_clock_replay import PERIODS
from .m1_execution import cut, net
from .m1_lot_size import SizeBook


MODES = ("base", "bank", "room")


def share(now, due, balance):
    """Weekdays from today through the last day inclusive. No future quote calendar."""
    days = (due.date()-now.date()).days
    n = max(1, sum((now.weekday()+i) % 7 < 5 for i in range(days)))
    return (TARGET-balance+n-1)//n


def manage(seq, opening, goal, mode):
    """Test total net including earlier realised trades. Leave hard stops unchanged."""
    done = 0
    for n, tr in enumerate(seq):
        marks = tr[7]+done
        reached = np.flatnonzero(marks >= goal)
        if reached.size:
            first = int(reached[0])
            if mode == "bank":
                decision = first
            else:
                flat = np.flatnonzero(marks[first:] <= 0)
                decision = first+int(flat[0]) if flat.size else None
            if decision is not None:
                if np.any(marks[:decision+1] >= TARGET-opening):
                    return seq, None
                end = tr[0]+decision+1
                if end < tr[4] or int(tr[6][end]) != tr[5] or n+1 < len(seq):
                    info = dict(goal=goal, trigger=tr[0]+first, before=done,
                                remaining=TARGET-opening, decision=end-1, old_end=tr[4])
                    return (*seq[:n], cut(tr, end)), info
        done += net(tr)
        if done >= goal and n+1 < len(seq):
            return seq[:n+1], dict(goal=goal, before=done, settled=True, remaining=TARGET-opening)
    return seq, None


class ProfitBook(SizeBook):
    def __init__(self, now, mode, cost=0, log=False):
        super().__init__(now, 20, cost, log=log)
        self.mode = mode

    def step(self, day, now, pair, cache):
        if now.date() < self.start.date():
            return True
        reset_if_due(self, now)
        if self.finishing or self.mode == "base":
            return super().step(day, now, pair, cache)
        opening = self.risk.balance
        goal = share(now, deadline(self), opening)
        seq, info = manage(pair, opening, goal, self.mode)
        if not super().step(day, now, seq, cache):
            return False
        if self.log is not None and info and self.log and self.log[-1]["entry"] == day.q.stamps[seq[-1][0]]:
            t = self.log[-1]
            if t["exit"] == day.q.stamps[seq[-1][4]]:
                t["profit_rule"] = {k: day.q.stamps[v] if k in ("trigger", "decision", "old_end") else v
                                    for k, v in info.items()}
        return True


def plans(day, base, distance):
    return (dict.fromkeys(MODES, base), {m: {} for m in MODES},
            dict.fromkeys(MODES, limited(day, base)), {}, {})


def run_period(args):
    return replay((*args, 0), study="day_profit", modes=MODES, builder=plans, book_factory=ProfitBook)


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run_period, PERIODS))
