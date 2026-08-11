"""Cálculo de métricas de performance profesionales para backtesting."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_backtest_metrics(trades: list, equity_curve: pd.DataFrame, initial_balance: float) -> dict:
    if not trades:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "final_equity_usd": initial_balance,
        }

    pnls = np.array([t.pnl_usd for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    win_rate = len(wins) / len(pnls) * 100 if len(pnls) else 0.0
    gross_profit = wins.sum() if len(wins) else 0.0
    gross_loss = abs(losses.sum()) if len(losses) else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    final_equity = float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty else initial_balance
    total_return_pct = (final_equity - initial_balance) / initial_balance * 100

    max_drawdown_pct = _max_drawdown_pct(equity_curve["equity"]) if not equity_curve.empty else 0.0

    returns = equity_curve["equity"].pct_change().dropna() if not equity_curve.empty else pd.Series(dtype=float)
    sharpe = _annualized_sharpe(returns)
    sortino = _annualized_sortino(returns)

    return {
        "total_trades": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3) if profit_factor != float("inf") else "inf",
        "total_return_pct": round(total_return_pct, 3),
        "max_drawdown_pct": round(max_drawdown_pct, 3),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "avg_win_usd": round(float(wins.mean()), 4) if len(wins) else 0.0,
        "avg_loss_usd": round(float(losses.mean()), 4) if len(losses) else 0.0,
        "final_equity_usd": round(final_equity, 2),
    }


def _max_drawdown_pct(equity_series: pd.Series) -> float:
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max * 100
    return float(drawdown.min())


def _annualized_sharpe(returns: pd.Series, periods_per_year: int = 525_600, risk_free: float = 0.0) -> float:
    """periods_per_year=525600 asume barras de 1 minuto (para timeframes distintos,
    ajustar este parámetro al llamar la función si se necesita precisión exacta)."""
    if returns.empty or returns.std() == 0:
        return 0.0
    excess = returns - risk_free
    return float(np.sqrt(periods_per_year) * excess.mean() / returns.std())


def _annualized_sortino(returns: pd.Series, periods_per_year: int = 525_600, risk_free: float = 0.0) -> float:
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    if downside.std() == 0 or downside.empty:
        return 0.0
    excess = returns - risk_free
    return float(np.sqrt(periods_per_year) * excess.mean() / downside.std())


def compute_diagnostic_breakdown(trades: list, whipsaw_ambiguous_count: int = 0) -> dict:
    """Desglosa los trades por dirección (long/short) y por razón de salida
    (stop_loss/take_profit), y reporta cuántas velas tuvieron ambigüedad de
    SL/TP tocados simultáneamente (ver nota en `core/backtest/engine.py`).

    Útil para diagnosticar SI un mal resultado de backtest se debe a un sesgo
    direccional (ej. solo pierde en shorts), a que casi nunca llega a tocar el
    take profit, o a que la ambigüedad intrabar está distorsionando el resultado."""
    if not trades:
        return {
            "whipsaw_ambiguous_candles": whipsaw_ambiguous_count,
            "long_trades": 0,
            "short_trades": 0,
            "stop_loss_exits": 0,
            "take_profit_exits": 0,
        }

    long_trades = [t for t in trades if t.direction.value == "long"]
    short_trades = [t for t in trades if t.direction.value == "short"]
    sl_exits = [t for t in trades if t.exit_reason == "stop_loss"]
    tp_exits = [t for t in trades if t.exit_reason == "take_profit"]

    def _win_rate(subset: list) -> float:
        if not subset:
            return 0.0
        wins = sum(1 for t in subset if t.pnl_usd > 0)
        return round(wins / len(subset) * 100, 2)

    def _pnl_sum(subset: list) -> float:
        return round(sum(t.pnl_usd for t in subset), 2)

    return {
        "whipsaw_ambiguous_candles": whipsaw_ambiguous_count,
        "whipsaw_pct_of_trades": round(whipsaw_ambiguous_count / len(trades) * 100, 2) if trades else 0.0,
        "long_trades": len(long_trades),
        "long_win_rate_pct": _win_rate(long_trades),
        "long_pnl_usd": _pnl_sum(long_trades),
        "short_trades": len(short_trades),
        "short_win_rate_pct": _win_rate(short_trades),
        "short_pnl_usd": _pnl_sum(short_trades),
        "stop_loss_exits": len(sl_exits),
        "stop_loss_exits_pct": round(len(sl_exits) / len(trades) * 100, 2),
        "take_profit_exits": len(tp_exits),
        "take_profit_exits_pct": round(len(tp_exits) / len(trades) * 100, 2),
    }
