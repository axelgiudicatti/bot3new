from __future__ import annotations

import datetime as dt

from core.database.db import drop_db, get_session, init_db
from core.database.models import Candle, OrderSide, PositionStatus, Trade


def setup_module(module):
    init_db()


def teardown_module(module):
    drop_db()


def test_init_db_creates_tables_idempotently():
    init_db()  # no debería lanzar error al llamarse dos veces
    init_db()


def test_insert_and_query_candle():
    with get_session() as session:
        session.add(
            Candle(
                symbol="BTC/USDT:USDT",
                timeframe="1m",
                timestamp=dt.datetime.now(dt.timezone.utc),
                open=100,
                high=101,
                low=99,
                close=100.5,
                volume=12.3,
            )
        )

    with get_session() as session:
        candle = session.query(Candle).filter_by(symbol="BTC/USDT:USDT").first()
        assert candle is not None
        assert candle.close == 100.5


def test_insert_trade_with_enum_fields():
    with get_session() as session:
        session.add(
            Trade(
                symbol="ETH/USDT:USDT",
                side=OrderSide.BUY,
                entry_time=dt.datetime.now(dt.timezone.utc),
                entry_price=2000.0,
                quantity=0.5,
                strategy_name="baseline_ema_rsi",
                status=PositionStatus.OPEN,
            )
        )

    with get_session() as session:
        trade = session.query(Trade).filter_by(symbol="ETH/USDT:USDT").first()
        assert trade is not None
        assert trade.side == OrderSide.BUY
        assert trade.status == PositionStatus.OPEN
