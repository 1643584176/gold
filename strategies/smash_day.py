"""Single-instrument, daily-bar Smash Day backtest (standard library only)."""

import csv
import math
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Config:
    extreme_window: int = 0
    trend_window: int = 0
    holding_days: int = 7
    stop_points: float | None = None
    point_size: float | None = None
    quantity: float = 1.0
    slippage: float = 0.0
    commission: float = 0.0
    initial_capital: float = 10000.0

    def __post_init__(self) -> None:
        for name in ("extreme_window", "trend_window", "holding_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("quantity", "initial_capital"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("slippage", "commission"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (self.stop_points is None) != (self.point_size is None):
            raise ValueError("stop_points and point_size must be specified together")
        for name in ("stop_points", "point_size"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if self.stop_points is not None and not math.isfinite(self.stop_points * self.point_size):
            raise ValueError("stop distance must be finite")


def _validate_bars(bars: list[Bar]) -> None:
    previous_date = None
    for index, bar in enumerate(bars, 1):
        try:
            parsed_date = date.fromisoformat(bar.date)
            if parsed_date.isoformat() != bar.date:
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise ValueError(f"bar {index}: date must be YYYY-MM-DD") from exc
        if previous_date is not None and parsed_date <= previous_date:
            raise ValueError(f"bar {index}: dates must be strictly increasing")
        previous_date = parsed_date
        if not all(math.isfinite(value) for value in (bar.open, bar.high, bar.low, bar.close)):
            raise ValueError(f"bar {index}: OHLC values must be finite")
        if bar.low > min(bar.open, bar.close) or bar.high < max(bar.open, bar.close) or bar.low > bar.high:
            raise ValueError(f"bar {index}: inconsistent OHLC values")


def load_bars(path: str) -> list[Bar]:
    """Read ascending daily OHLC bars from a UTF-8 CSV with a header."""
    bars = []
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"date", "open", "high", "low", "close"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must have date,open,high,low,close headers")
        for row in reader:
            try:
                bars.append(Bar(row["date"].strip(), *(float(row[key]) for key in ("open", "high", "low", "close"))))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"CSV line {reader.line_num}: invalid date or OHLC value") from exc
    _validate_bars(bars)
    if not bars:
        raise ValueError("CSV has no data bars")
    return bars


def _signal(bars: list[Bar], index: int, config: Config) -> int:
    if index < 1:
        return 0
    bar, previous = bars[index], bars[index - 1]
    side = 1 if bar.close < previous.low else -1 if bar.close > previous.high else 0
    if not side:
        return 0
    if config.extreme_window:
        start = index + 1 - config.extreme_window
        if start < 0:
            return 0
        closes = [item.close for item in bars[start:index + 1]]
        if (side == 1 and bar.close != min(closes)) or (side == -1 and bar.close != max(closes)):
            return 0
    if config.trend_window:
        start = index - 1 - config.trend_window
        if start < 0:
            return 0
        history = bars[start:index - 1]
        if side == 1 and previous.high > max(item.high for item in history):
            return 0
        if side == -1 and previous.low < min(item.low for item in history):
            return 0
    return side


def backtest(bars: list[Bar], config: Config) -> dict:
    """Run one-position backtest, without forcing a close at end of data."""
    bars = list(bars)
    _validate_bars(bars)
    if not bars:
        raise ValueError("at least one bar is required")
    cash = config.initial_capital
    peak = cash
    max_drawdown = 0.0
    max_drawdown_pct = 0.0
    trades = []
    equity_curve = []
    position = None
    pending = None
    stop_distance = None if config.stop_points is None else config.stop_points * config.point_size

    for index, bar in enumerate(bars):
        # A previous signal's order expires after this bar, filled or not.
        if pending is not None and position is None:
            side, trigger, signal_date = pending
            touched = bar.high >= trigger if side == 1 else bar.low <= trigger
            if touched:
                raw_entry = max(bar.open, trigger) if side == 1 else min(bar.open, trigger)
                entry = raw_entry + side * config.slippage
                position = {"side": side, "entry_date": bar.date, "signal_date": signal_date,
                            "entry_price": entry, "entry_index": index,
                            "entry_at_open": side * (bar.open - trigger) >= 0,
                            "stop": None if stop_distance is None else entry - side * stop_distance}
                cash -= config.commission
        pending = None

        exit_price = None
        exit_reason = None
        if position is not None and position["stop"] is not None:
            side, stop = position["side"], position["stop"]
            touched = bar.low <= stop if side == 1 else bar.high >= stop
            if touched:
                raw_exit = min(bar.open, stop) if side == 1 else max(bar.open, stop)
                # The opening price predates an intraday entry, but not an open fill.
                if position["entry_index"] == index and not position["entry_at_open"]:
                    raw_exit = stop
                exit_price = raw_exit - side * config.slippage
                exit_reason = "stop"

        signal = _signal(bars, index, config)
        if position is not None and exit_reason is None:
            side = position["side"]
            if signal == -side and index > position["entry_index"]:
                exit_reason = "opposite_signal"
            elif (index - position["entry_index"] >= config.holding_days
                  and side * (bar.close - side * config.slippage - position["entry_price"])
                  * config.quantity - 2 * config.commission > 0):
                exit_reason = "profitable_time_exit"
            if exit_reason:
                exit_price = bar.close - side * config.slippage

        if exit_reason is not None:
            side = position["side"]
            gross = side * (exit_price - position["entry_price"]) * config.quantity
            cash += gross - config.commission
            trades.append({"side": "long" if side == 1 else "short", "signal_date": position["signal_date"],
                           "entry_date": position["entry_date"], "entry_price": position["entry_price"],
                           "exit_date": bar.date, "exit_price": exit_price, "exit_reason": exit_reason,
                           "bars_held": index - position["entry_index"], "quantity": config.quantity,
                           "gross_pnl": gross, "net_pnl": gross - 2 * config.commission})
            position = None

        if position is None and signal:
            pending = (signal, bar.high if signal == 1 else bar.low, bar.date)

        unrealized = 0.0 if position is None else position["side"] * (bar.close - position["entry_price"]) * config.quantity
        equity = cash + unrealized
        peak = max(peak, equity)
        drawdown = peak - equity
        max_drawdown = max(max_drawdown, drawdown)
        if peak > 0:
            max_drawdown_pct = max(max_drawdown_pct, drawdown / peak * 100)
        equity_curve.append({"date": bar.date, "equity": equity})

    wins = [trade["net_pnl"] for trade in trades if trade["net_pnl"] > 0]
    losses = [trade["net_pnl"] for trade in trades if trade["net_pnl"] < 0]
    open_position = None
    if position is not None:
        open_position = {"side": "long" if position["side"] == 1 else "short",
                         "signal_date": position["signal_date"], "entry_date": position["entry_date"],
                         "entry_price": position["entry_price"], "stop": position["stop"],
                         "quantity": config.quantity,
                         "unrealized_pnl": position["side"] * (bars[-1].close - position["entry_price"]) * config.quantity}
    return {
        "summary": {"initial_capital": config.initial_capital, "final_equity": equity_curve[-1]["equity"],
                    "net_pnl": equity_curve[-1]["equity"] - config.initial_capital,
                    "realized_net_pnl": sum(trade["net_pnl"] for trade in trades),
                    "closed_trades": len(trades), "wins": len(wins), "losses": len(losses),
                    "win_rate_pct": len(wins) / len(trades) * 100 if trades else None,
                    "profit_factor": sum(wins) / -sum(losses) if losses else None,
                    "max_drawdown": max_drawdown, "max_drawdown_pct": max_drawdown_pct},
        "trades": trades, "open_position": open_position, "equity_curve": equity_curve,
    }

