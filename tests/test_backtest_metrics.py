from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from core.backtest.metrics import compute_backtest_metrics
from core.strategy.base import SignalDirection


@dataclass
class FakeTrade:
    pnl_usd: float


def test_metrics_with_no_trades_returns_zeros():
    metrics = compute_backtest_metrics([], pd.DataFrame(), initial_balance=10_000)
    assert metrics["total_trades"] == 0
    assert metrics["final_equity_usd"] == 10_000


def test_metrics_with_winning_and_losing_trades():
    trades = [FakeTrade(pnl_usd=50.0), FakeTrade(pnl_usd=-20.0), FakeTrade(pnl_usd=30.0)]

    timestamps = pd.date_range("2026-01-01", periods=5, freq="1min")
    equity_curve = pd.DataFrame(
        {"equity": [10_000, 10_050, 10_030, 10_060, 10_060]}, index=timestamps
    )

    metrics = compute_backtest_metrics(trades, equity_curve, initial_balance=10_000)

    assert metrics["total_trades"] == 3
    assert metrics["win_rate_pct"] == round(2 / 3 * 100, 2)
    assert metrics["final_equity_usd"] == 10_060
    assert metrics["total_return_pct"] == round((10_060 - 10_000) / 10_000 * 100, 3)
    assert metrics["max_drawdown_pct"] <= 0
