"""XAUUSD M1 close-based swing reversal research. Run with python strategies/m1_reclaim.py."""

import csv
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data"
FILES = ("XAUUSD_M1_2004_2016.csv", "XAUUSD_M1_2016_2026.csv")
LEDGER = ROOT / "reports" / "xauusd_m1_reclaim.csv"
FIELDS = ("signal_utc", "entry_utc", "exit_utc", "prior_high", "prior_low",
          "last_high", "last_low", "confirm_close", "entry", "initial_stop",
          "final_stop", "exit", "pnl_1oz", "risk_multiple", "calendar_nights")


def rows():
    for name in FILES:
        with (ROOT / "market" / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            yield from reader


def simulate(bars, reversal=0.005, floor=0.20, slip=0.05, start="2011"):
    """Use earlier rows for warmup. A close-confirmed stop applies from the next bar."""
    pivots = deque(maxlen=4)
    rising = True
    extreme = None
    pending = position = None
    trades = []
    cash = peak = drawdown = 0.0
    previous = ""
    for stamp, raw_open, _, raw_low, raw_close, _, spread, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        close = float(raw_close)
        if extreme is None:
            extreme = close

        if pending:
            signal, levels, confirmation = pending
            pending = None
            if datetime.fromisoformat(stamp) - datetime.fromisoformat(signal) == timedelta(minutes=1):
                entry = float(raw_open) + max(float(spread) * 0.01, floor) + slip
                stop = initial = levels[-1] * (1 - reversal / 5)
                if entry > stop:
                    position = (signal, stamp, levels, confirmation, entry, initial)

        if position and float(raw_low) <= stop:
            signal, opened, levels, confirmation, entry, initial = position
            fill = min(float(raw_open), stop) - slip
            pnl = fill - entry
            cash += pnl
            nights = (datetime.fromisoformat(stamp).date() - datetime.fromisoformat(opened).date()).days
            trades.append((signal, opened, stamp, *levels, confirmation, entry,
                           initial, stop, fill, pnl, pnl / (entry - initial), nights))
            position = None

        if stamp >= start:
            equity = cash + (close - position[4] if position else 0.0)
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)

        # The extreme is only known as a pivot after the reversal, never at its timestamp.
        if rising:
            extreme = max(extreme, close)
            if close <= extreme * (1 - reversal):
                pivots.append(extreme)
                rising = False
                extreme = close
        else:
            extreme = min(extreme, close)
            if close >= extreme * (1 + reversal):
                pivots.append(extreme)
                rising = True
                extreme = close
                if position:
                    stop = max(stop, pivots[-1] * (1 - reversal / 5))
                elif len(pivots) == 4 and stamp >= start:
                    high1, low1, high2, low2 = pivots
                    if high2 < high1 and low2 < low1 < close:
                        pending = (stamp, tuple(pivots), close)
    if not previous or previous < start:
        print("No evaluation data")
        return None
    return trades, drawdown, position, equity


def main():
    result = simulate(rows())
    if result is None:
        return
    trades, drawdown, position, equity = result
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for trade in trades:
            writer.writerow([round(x, 8) if isinstance(x, float) else x for x in trade])
    print(f"Closed {len(trades)}, P&L {sum(t[12] for t in trades):.2f}, "
          f"M1 close drawdown {drawdown:.2f}, marked P&L {equity:.2f}, open {bool(position)}")
    print(LEDGER)


if __name__ == "__main__":
    main()
