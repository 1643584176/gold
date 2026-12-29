"""Closed and intrabar risk for a single historical account. Amounts are cents."""
from dataclasses import dataclass

import numpy as np


INITIAL = 10_000_000


def cents(value):
    return round(float(value)*100)


@dataclass
class Risk:
    balance: int = INITIAL
    closed_peak: int = INITIAL
    closed_dd: int = 0
    peak: int = INITIAL
    possible_peak: int = INITIAL
    dd: int = 0
    possible_dd: int = 0
    minimum: int = INITIAL
    daily_loss: int = 0
    trades: int = 0

    def add(self, day, r, i, j, *, day_open=None, ounces=20, entry_fee=200):
        """Mark bids/asks up to exit. M1 alone does not tell which extreme came first."""
        q = day.q
        d = 1 if r["side"] == "long" else -1
        entry = cents(r["entry"])
        stop = cents(r["initial_stop"]) if r["initial_stop"] is not None else None
        before = self.balance
        settled = cents(r["balance"])
        idx = slice(i, j+1)
        spread = q.spread[i-1:j] if d < 0 else 0
        def equity(price):
            return before-entry_fee+d*(price[idx]+spread-entry)*ounces

        op = equity(q.op)
        top = equity(q.high if d > 0 else q.low)
        low = equity(q.low if d > 0 else q.high)
        close = equity(q.close)
        # After a forced opening exit neither later extreme is observable while invested.
        # For intrabar stops the favorable extreme might precede the stop, or follow it.
        exit_op = int(q.op[j])+(int(q.spread[j-1]) if d < 0 else 0)
        intrabar = stop is not None and d*(exit_op-stop) > 0 and cents(r["exit"]) == stop-d*10
        maybe_top = int(top[-1]) if intrabar else int(op[-1])
        top[-1] = max(int(op[-1]), settled)
        low[-1] = min(int(op[-1]), settled)
        close[-1] = settled
        # Smallest drawdown consistent with OHLC: low before high in each live minute.
        prior = np.maximum.accumulate(np.r_[self.peak, top])[:-1]
        self.dd = max(self.dd, int((np.maximum(prior, op)-low).max()), int((top-close).max()))
        self.peak = max(self.peak, int(top.max()))
        # Largest drawdown consistent with OHLC: high before low, including possible stop bar high.
        top[-1] = max(int(top[-1]), maybe_top)
        peaks = np.maximum.accumulate(np.r_[self.possible_peak, top])[1:]
        self.possible_dd = max(self.possible_dd, int((peaks-low).max()))
        self.possible_peak = int(peaks[-1])
        opening = before if day_open is None else day_open
        self.daily_loss = max(self.daily_loss, opening-int(low.min()))
        self.minimum = min(self.minimum, int(low.min()))
        self.balance = settled
        self.closed_peak = max(self.closed_peak, settled)
        self.closed_dd = max(self.closed_dd, self.closed_peak-settled)
        self.trades += 1
