"""
Interfaz abstracta que TODO exchange debe implementar.

Esta es la pieza central de la arquitectura "exchange-agnostic": el resto del
sistema (estrategia, riesgo, backtest, orquestador) programa exclusivamente
contra `ExecutionEngine`. Para añadir Binance/Bybit/OKX en el futuro, basta con
crear una nueva subclase (p.ej. `BinanceExecutionEngine`) que implemente estos
mismos métodos — nada más en el proyecto necesita cambiar.
"""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class Kline:
    timestamp: dt.datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class OrderResult:
    exchange_order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    requested_quantity: float
    filled_quantity: float
    average_price: float
    status: str  # filled | pending | rejected | cancelled
    fee_usd: float = 0.0
    raw: dict = field(default_factory=dict)


@dataclass
class Position:
    symbol: str
    side: OrderSide
    quantity: float
    entry_price: float
    leverage: float
    unrealized_pnl_usd: float
    liquidation_price: float | None = None


@dataclass
class Balance:
    total_usd: float
    available_usd: float
    used_margin_usd: float


class ExecutionEngine(ABC):
    """Contrato que debe cumplir cualquier exchange (real o simulado)."""

    name: str = "base"

    # ------------------------------------------------------------------
    # Datos de mercado
    # ------------------------------------------------------------------
    @abstractmethod
    def get_klines(
        self, symbol: str, timeframe: str, limit: int = 500, since: dt.datetime | None = None
    ) -> list[Kline]:
        """Devuelve velas OHLCV históricas para un símbolo/timeframe."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float:
        """Devuelve el último precio (mark price o last trade) de un símbolo."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Cuenta
    # ------------------------------------------------------------------
    @abstractmethod
    def get_balance(self) -> Balance:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self) -> list[Position]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Ejecución de órdenes
    # ------------------------------------------------------------------
    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        leverage: float = 1.0,
        reduce_only: bool = False,
    ) -> OrderResult:
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, symbol: str, exchange_order_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def close_position(self, symbol: str) -> OrderResult:
        """Cierra la posición abierta de un símbolo a mercado (reduce_only)."""
        raise NotImplementedError
