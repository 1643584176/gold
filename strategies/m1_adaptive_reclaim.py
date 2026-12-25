"""M1-only swing reclaim study. Run from the project root with python -m strategies.m1_adaptive_reclaim."""

import csv
from collections import deque
from datetime import datetime, timedelta

from .m1_reclaim import ROOT, rows


def signals(bars, multiplier=20, trend=28800, window=1440):
    """Freeze the reversal threshold at each new extreme using only earlier ranges."""
    ranges, prices, pivots = deque(), deque(), deque(maxlen=4)
    total_range = total_price = 0.0
    rising, extreme, width = True, None, 0.005
    for stamp, op, high, low, raw_close, _, spread, _ in bars:
        close, low = float(raw_close), float(low)
        prices.append(close)
        total_price += close
        if len(prices) > trend:
            total_price -= prices.popleft()
        current = max(0.001, multiplier * total_range / window) if len(ranges) == window else 0.005
        ranges.append((float(high) - low) / close)
        total_range += ranges[-1]
        if len(ranges) > window:
            total_range -= ranges.popleft()

        candidate = setup = None
        if extreme is None or (close > extreme if rising else close < extreme):
            extreme, width = close, current
        elif (close <= extreme * (1 - width) if rising else close >= extreme * (1 + width)):
            pivots.append(extreme)
            if not rising:
                candidate = extreme * (1 - width / 5)
                if len(pivots) == 4 and len(prices) == trend:
                    h1, l1, h2, l2 = pivots
                    if h2 < h1 and l2 < l1 < close and close > total_price / trend:
                        setup = (stamp, *pivots, close, total_price / trend, width)
            extreme, width, rising = close, current, not rising
        yield stamp, op, low, close, spread, candidate, setup


def simulate(events, floor=0.20, slip=0.05, start="2011"):
    """One long at a time. Check the existing stop before applying closing signals."""
    trades = []
    position = pending = None
    cash = peak = drawdown = risk_cash = risk_peak = risk_drawdown = 0.0
    previous = ""
    for stamp, op, low, close, spread, candidate, setup in events:
        if stamp <= previous:
            print("Timestamp out of order", stamp)
            return None
        previous = stamp
        if stamp < start:
            continue
        if pending:
            signal, initial = pending
            pending = None
            opened = datetime.fromisoformat(stamp)
            if opened - datetime.fromisoformat(signal[0]) == timedelta(minutes=1):
                entry = float(op) + max(floor, float(spread) * 0.01) + slip
                if entry > initial:
                    position = (*signal, stamp, entry, initial)
                    stop, risk = initial, entry - initial
        if position and low <= stop:
            fill = min(stop, float(op)) - slip
            pnl = fill - entry
            nights = (datetime.fromisoformat(stamp).date() - opened.date()).days
            trades.append((*position, stamp, stop, fill, pnl, pnl / risk, nights))
            cash += pnl
            risk_cash += pnl / risk
            position = None
        if position and candidate is not None:
            stop = max(stop, candidate)
        elif not position and setup:
            pending = (setup, candidate)
        equity = cash + (close - entry if position else 0.0)
        risk_equity = risk_cash + ((close - entry) / risk if position else 0.0)
        peak, risk_peak = max(peak, equity), max(risk_peak, risk_equity)
        drawdown = max(drawdown, peak - equity)
        risk_drawdown = max(risk_drawdown, risk_peak - risk_equity)
    if not previous or previous < start:
        print("No evaluation data")
        return None
    return trades, equity, drawdown, risk_equity, risk_drawdown, position


def main():
    result = simulate(signals(rows()))
    if result is None:
        return
    trades, equity, dd, risk_equity, risk_dd, position = result
    path = ROOT / "reports" / "xauusd_m1_adaptive_reclaim.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("signal_utc", "high1", "low1", "high2", "low2", "confirm_close",
                         "trend_mean", "reversal_fraction", "entry_utc", "entry", "initial_stop",
                         "exit_utc", "final_stop", "exit", "pnl_1oz", "risk_multiple", "calendar_nights"))
        for trade in trades:
            writer.writerow([round(x, 10) if isinstance(x, float) else x for x in trade])
    print(f"{len(trades)} closed, open={bool(position)}, marked P&L {equity:.2f}, "
          f"M1 close DD {dd:.2f}, equal risk {risk_equity:.2f}R, DD {risk_dd:.2f}R")


if __name__ == "__main__":
    main()
