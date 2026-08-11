from __future__ import annotations

from unittest.mock import patch

import pytest

from core.exchange.base import OrderSide, OrderType
from core.exchange.paper_exchange import PaperExchange


@pytest.fixture
def paper_exchange():
    exchange = PaperExchange(initial_balance_usd=10_000, fee_pct=0.1, slippage_pct=0.0)
    return exchange


def test_initial_balance(paper_exchange):
    balance = paper_exchange.get_balance()
    assert balance.total_usd == 10_000
    assert balance.available_usd == 10_000


def test_open_long_position_reduces_available_by_fee(paper_exchange):
    with patch.object(paper_exchange, "get_latest_price", return_value=100.0):
        result = paper_exchange.place_order(
            symbol="BTC/USDT:USDT", side=OrderSide.BUY, quantity=1.0, leverage=2.0
        )
    assert result.status == "filled"
    assert result.average_price == 100.0

    positions = paper_exchange.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "BTC/USDT:USDT"
    assert positions[0].quantity == 1.0
    assert positions[0].entry_price == 100.0

    # El balance baja solo por la comisión (0.1% de 100 = 0.1 USD), no por el margen.
    balance = paper_exchange.get_balance()
    assert balance.total_usd == pytest.approx(10_000 - 0.1, abs=1e-6)


def test_close_position_realizes_pnl(paper_exchange):
    with patch.object(paper_exchange, "get_latest_price", return_value=100.0):
        paper_exchange.place_order(symbol="ETH/USDT:USDT", side=OrderSide.BUY, quantity=2.0)

    with patch.object(paper_exchange, "get_latest_price", return_value=110.0):
        result = paper_exchange.close_position("ETH/USDT:USDT")

    assert result.status == "filled"
    # PnL bruto esperado: (110 - 100) * 2 = 20 USD, menos comisiones de entrada y salida.
    balance = paper_exchange.get_balance()
    assert balance.total_usd > 10_000  # con ganancia neta positiva
    assert len(paper_exchange.get_positions()) == 0


def test_slippage_worsens_fill_price():
    exchange = PaperExchange(initial_balance_usd=10_000, fee_pct=0.0, slippage_pct=1.0)
    with patch.object(exchange, "get_latest_price", return_value=100.0):
        buy_result = exchange.place_order(symbol="SOL/USDT:USDT", side=OrderSide.BUY, quantity=1.0)
        # Con slippage del 1%, comprar debería llenarse un poco más caro que 100.
        assert buy_result.average_price > 100.0
