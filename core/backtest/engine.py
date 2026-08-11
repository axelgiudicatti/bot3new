"""
Motor de backtesting. Simula la estrategia + risk manager sobre datos
históricos, aplicando comisiones y slippage, para validar el sistema completo
ANTES de arriesgar capital (incluso antes de correr en paper trading real).

Uso:
    python -m core.backtest.engine --symbol BTC/USDT:USDT --timeframe 1m
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import pandas as pd
import typer
from loguru import logger
from sqlalchemy import select

from config.settings import get_config
from core.backtest.metrics import compute_backtest_metrics, compute_diagnostic_breakdown
from core.database.db import get_session
from core.database.models import Candle
from core.risk.risk_manager import RiskManager
from core.strategy.base import SignalDirection
from core.strategy.factory import build_strategy

app = typer.Typer(add_completion=False)


@dataclass
class BacktestTrade:
    entry_time: dt.datetime
    exit_time: dt.datetime | None
    direction: SignalDirection
    entry_price: float
    exit_price: float | None
    quantity: float
    stop_loss: float
    take_profit: float
    pnl_usd: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: pd.DataFrame | None = None
    metrics: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


def load_candles_df(
    symbol: str,
    timeframe: str,
    start_date: dt.datetime | None = None,
    end_date: dt.datetime | None = None,
) -> pd.DataFrame:
    query = select(Candle).where(Candle.symbol == symbol, Candle.timeframe == timeframe)
    if start_date is not None:
        query = query.where(Candle.timestamp >= start_date)
    if end_date is not None:
        query = query.where(Candle.timestamp <= end_date)
    query = query.order_by(Candle.timestamp.asc())

    with get_session() as session:
        rows = session.scalars(query).all()

    if not rows:
        raise ValueError(
            f"No hay velas en la base de datos para {symbol}/{timeframe}. "
            f"Ejecuta primero: python -m core.data.historical_loader --symbol {symbol} --timeframe {timeframe}"
        )

    df = pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "close": r.close,
                "volume": r.volume,
            }
            for r in rows
        ]
    )
    return df.set_index("timestamp")


def run_backtest(
    symbol: str,
    timeframe: str,
    initial_balance_usd: float | None = None,
    fee_pct: float | None = None,
    slippage_pct: float | None = None,
    disable_circuit_breaker: bool = False,
    start_date: dt.datetime | None = None,
    end_date: dt.datetime | None = None,
) -> BacktestResult:
    cfg = get_config()
    bt_cfg = cfg["backtest"]
    risk_cfg = cfg["risk"]
    strategy_cfg = cfg["strategy"]

    initial_balance_usd = initial_balance_usd or bt_cfg["initial_balance_usd"]
    fee_pct = (fee_pct if fee_pct is not None else bt_cfg["fee_pct"]) / 100
    slippage_pct = (slippage_pct if slippage_pct is not None else bt_cfg["slippage_pct"]) / 100

    if start_date is not None:
        logger.warning(
            f"Backtest restringido a datos DESDE {start_date} -- si estás evaluando un "
            f"modelo de IA, confirma que fue entrenado SOLO con datos anteriores a esta "
            f"fecha, o el resultado seguirá teniendo fuga de datos (data leakage)."
        )

    candles_df = load_candles_df(symbol, timeframe, start_date=start_date, end_date=end_date)
    strategy = build_strategy(symbol=symbol, timeframe=timeframe)

    # Carga velas de contexto (timeframes superiores, ej. 15m) si están
    # disponibles en la base de datos -- necesarias para estrategias con
    # filtro de tendencia macro real (ver `core/strategy/baseline_strategy.py`).
    context_candles: dict[str, pd.DataFrame] = {}
    for context_tf in cfg.get("timeframes", {}).get("context", []):
        try:
            # El contexto puede usar historia anterior a start_date libremente
            # (necesaria para el warmup del EMA de tendencia), pero NUNCA debe
            # extenderse más allá de end_date -- si no, se filtraría información
            # futura del período de prueba hacia el filtro de tendencia.
            context_candles[context_tf] = load_candles_df(symbol, context_tf, end_date=end_date)
        except ValueError:
            logger.warning(
                f"No hay velas de contexto {context_tf} para {symbol} en la base de datos "
                f"(descárgalas con: python -m core.data.historical_loader download "
                f"--symbol '{symbol}' --timeframe {context_tf} --days N). "
                f"La estrategia usará su filtro de tendencia local como fallback."
            )

    features_df = strategy.prepare_features(candles_df, context_candles=context_candles)
    logger.info(
    f"🧮 [{symbol}] Features calculadas: "
    f"{features_df.shape[0]} filas x {features_df.shape[1]} columnas"
    )
    signals_df = strategy.generate_signals_batch(features_df)
    logger.info(
    f"🤖 [{symbol}] Señal: "
    f"{signal.direction.value} | confidence={signal.confidence:.4f}"
    )
    effective_max_drawdown_pct = 10_000.0 if disable_circuit_breaker else risk_cfg["max_daily_drawdown_pct"]
    if disable_circuit_breaker:
        logger.warning(
            "Circuit breaker de drawdown diario DESACTIVADO para este backtest "
            "(solo diagnóstico -- no usar así en paper/live trading)."
        )

    risk_manager = RiskManager(
        max_risk_per_trade_pct=risk_cfg["max_risk_per_trade_pct"],
        max_daily_drawdown_pct=effective_max_drawdown_pct,
        max_open_positions=1,  # backtest simplificado: una posición a la vez por símbolo
        default_leverage=risk_cfg["default_leverage"],
        stop_loss_atr_multiplier=risk_cfg["stop_loss_atr_multiplier"],
        take_profit_atr_multiplier=risk_cfg["take_profit_atr_multiplier"],
    )

    equity = initial_balance_usd
    equity_curve_rows = []
    trades: list[BacktestTrade] = []
    open_trade: BacktestTrade | None = None
    min_confidence = strategy_cfg["params"].get("min_signal_confidence", 0.55)
    whipsaw_ambiguous_count = 0  # velas donde SL y TP se tocaron a la vez (no sabemos cuál fue primero)

    for timestamp, row in signals_df.iterrows():
        price = row["close"]
        atr = row.get("atr", 0.0)

        # --- Gestión de la posición abierta: ¿toca SL/TP en esta vela? ---
        if open_trade is not None:
            hit_sl = (
                row["low"] <= open_trade.stop_loss
                if open_trade.direction == SignalDirection.LONG
                else row["high"] >= open_trade.stop_loss
            )
            hit_tp = (
                row["high"] >= open_trade.take_profit
                if open_trade.direction == SignalDirection.LONG
                else row["low"] <= open_trade.take_profit
            )

            if hit_sl and hit_tp:
                # Ambigüedad intrabar: con datos OHLCV (sin tick-by-tick) no
                # podemos saber si el precio tocó primero el SL o el TP dentro
                # de la misma vela. Asumimos SL (el escenario pesimista) para
                # no sobreestimar la performance -- pero esto puede estar
                # penalizando de más si en la realidad el TP se tocaba primero.
                whipsaw_ambiguous_count += 1

            if hit_sl or hit_tp:
                exit_price = open_trade.stop_loss if hit_sl else open_trade.take_profit
                direction_mult = 1 if open_trade.direction == SignalDirection.LONG else -1
                gross_pnl = (exit_price - open_trade.entry_price) * direction_mult * open_trade.quantity
                fee = exit_price * open_trade.quantity * fee_pct
                net_pnl = gross_pnl - fee

                open_trade.exit_time = timestamp
                open_trade.exit_price = exit_price
                open_trade.pnl_usd = net_pnl
                open_trade.exit_reason = "stop_loss" if hit_sl else "take_profit"

                equity += net_pnl
                trades.append(open_trade)
                open_trade = None

        # --- ¿Abrir una posición nueva? ---
        if open_trade is None and row.get("signal_direction") in (
            SignalDirection.LONG.value,
            SignalDirection.SHORT.value,
        ):
            direction = SignalDirection(row["signal_direction"])
            decision = risk_manager.evaluate_signal(
                direction=direction,
                confidence=row["signal_confidence"],
                entry_price=price,
                atr=atr if pd.notna(atr) else 0.0,
                current_equity=equity,
                open_positions_count=0,
                min_confidence=min_confidence,
                current_time=timestamp,
            )
            if decision.approved:
                slip_mult = 1 + slippage_pct if direction == SignalDirection.LONG else 1 - slippage_pct
                entry_price = price * slip_mult
                entry_fee = entry_price * decision.quantity * fee_pct
                equity -= entry_fee

                open_trade = BacktestTrade(
                    entry_time=timestamp,
                    exit_time=None,
                    direction=direction,
                    entry_price=entry_price,
                    exit_price=None,
                    quantity=decision.quantity,
                    stop_loss=decision.stop_loss_price,
                    take_profit=decision.take_profit_price,
                )

        equity_curve_rows.append({"timestamp": timestamp, "equity": equity})

    equity_curve = pd.DataFrame(equity_curve_rows).set_index("timestamp")
    metrics = compute_backtest_metrics(trades, equity_curve, initial_balance_usd)
    diagnostics = compute_diagnostic_breakdown(trades, whipsaw_ambiguous_count)

    return BacktestResult(trades=trades, equity_curve=equity_curve, metrics=metrics, diagnostics=diagnostics)


@app.command()
def main(
    symbol: str = typer.Option(..., help="Símbolo, p.ej. 'BTC/USDT:USDT'"),
    timeframe: str = typer.Option("1m", help="Timeframe a testear"),
    start_date: str = typer.Option(
        None, "--start-date", help="Filtra velas desde esta fecha (YYYY-MM-DD). "
        "Úsalo para testear SOLO el período holdout al evaluar un modelo de IA."
    ),
    end_date: str = typer.Option(
        None, "--end-date", help="Filtra velas hasta esta fecha (YYYY-MM-DD)."
    ),
    disable_circuit_breaker: bool = typer.Option(
        False,
        "--disable-circuit-breaker",
        help="Diagnóstico: ignora el circuit breaker de drawdown diario para ver "
        "el edge 'crudo' de la estrategia sin el sesgo de selección que introduce "
        "(el freno siempre corta el día justo después de una racha de pérdidas, "
        "nunca después de ganancias). NO usar para decidir ir a paper/live trading.",
    ),
):
    parsed_start = dt.datetime.fromisoformat(start_date).replace(tzinfo=dt.timezone.utc) if start_date else None
    parsed_end = dt.datetime.fromisoformat(end_date).replace(tzinfo=dt.timezone.utc) if end_date else None

    result = run_backtest(
        symbol=symbol,
        timeframe=timeframe,
        disable_circuit_breaker=disable_circuit_breaker,
        start_date=parsed_start,
        end_date=parsed_end,
    )

    logger.info(f"=== Resultados de backtest: {symbol} / {timeframe} ===")
    for k, v in result.metrics.items():
        logger.info(f"  {k}: {v}")
    logger.info(f"Total de trades: {len(result.trades)}")

    logger.info("=== Diagnóstico ===")
    for k, v in result.diagnostics.items():
        logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    app()
