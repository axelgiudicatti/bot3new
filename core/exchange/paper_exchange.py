"""
`PaperExchange`: implementación de `ExecutionEngine` que simula fills, balance
y posiciones en memoria/DB, sin tocar el exchange real.

Usa una fuente de datos real (por defecto, KuCoin vía ccxt en modo solo-lectura)
para precios y velas, pero toda la ejecución de órdenes es simulada localmente
con slippage y comisiones configurables. Esto permite validar la estrategia y
el pipeline completo end-to-end sin arriesgar capital ni necesitar API keys de
trading (solo lectura, o incluso datos públicos sin autenticación).
"""
from __future__ import annotations

import datetime as dt
import uuid

from loguru import logger

from core.exchange.base import (
    Balance,
    ExecutionEngine,
    Kline,
    OrderResult,
    OrderSide,
    OrderType,
    Position,
)

try:
    import ccxt
except ImportError:  # pragma: no cover
    ccxt = None


class PaperExchange(ExecutionEngine):
    """Exchange 100% simulado. Ideal para desarrollo y validación de estrategias."""

    name = "paper"

    def __init__(
        self,
        initial_balance_usd: float = 10_000.0,
        fee_pct: float = 0.06,
        slippage_pct: float = 0.02,
        market_data_source: str = "kucoin",
    ):
        self.balance_usd = initial_balance_usd
        self.fee_pct = fee_pct / 100
        self.slippage_pct = slippage_pct / 100
        self._positions: dict[str, Position] = {}

        # Cliente de solo-lectura para obtener precios/velas reales sin necesitar keys.
        self._market_client = None
        if ccxt is not None:
            exchange_cls = getattr(ccxt, market_data_source, None)
            if exchange_cls is not None:
                self._market_client = exchange_cls({"enableRateLimit": True})

    # ------------------------------------------------------------------
    # Datos de mercado (delegado a un cliente público de solo lectura)
    # ------------------------------------------------------------------
    def get_klines(
        self, symbol: str, timeframe: str, limit: int = 500, since: dt.datetime | None = None
    ) -> list[Kline]:
        if self._market_client is None:
            raise RuntimeError(
                "ccxt no está disponible; instala ccxt para obtener datos de mercado."
            )
        since_ms = int(since.timestamp() * 1000) if since else None
        raw = self._market_client.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since_ms, limit=limit
        )
        return [
            Kline(
                timestamp=dt.datetime.fromtimestamp(row[0] / 1000, tz=dt.timezone.utc),
                open=row[1],
                high=row[2],
                low=row[3],
                close=row[4],
                volume=row[5],
            )
            for row in raw
        ]

    def get_latest_price(self, symbol: str) -> float:
        if self._market_client is None:
            raise RuntimeError("ccxt no está disponible.")
        ticker = self._market_client.fetch_ticker(symbol)
        return float(ticker["last"])

    # ------------------------------------------------------------------
    # Cuenta simulada
    # ------------------------------------------------------------------
    def get_balance(self) -> Balance:
        used_margin = sum(
            (pos.quantity * pos.entry_price) / max(pos.leverage, 1) for pos in self._positions.values()
        )
        unrealized = sum(pos.unrealized_pnl_usd for pos in self._positions.values())
        return Balance(
            total_usd=self.balance_usd + unrealized,
            available_usd=self.balance_usd - used_margin,
            used_margin_usd=used_margin,
        )

    def get_positions(self) -> list[Position]:
        # Refresca el PnL no realizado con el precio actual antes de devolver.
        for symbol, pos in self._positions.items():
            try:
                last_price = self.get_latest_price(symbol)
            except Exception:  # noqa: BLE001
                continue
            direction = 1 if pos.side == OrderSide.BUY else -1
            pos.unrealized_pnl_usd = (
                (last_price - pos.entry_price) * direction * pos.quantity
            )
        return list(self._positions.values())

    # ------------------------------------------------------------------
    # Ejecución simulada de órdenes
    # ------------------------------------------------------------------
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
        last_price = price if order_type == OrderType.LIMIT and price else self.get_latest_price(symbol)

        # Simulación de slippage: el fill es ligeramente peor que el precio de mercado.
        slip_direction = 1 if side == OrderSide.BUY else -1
        fill_price = last_price * (1 + slip_direction * self.slippage_pct)

        notional = fill_price * quantity
        fee_usd = notional * self.fee_pct

        if reduce_only and symbol in self._positions:
            self._close_or_reduce_position(symbol, quantity, fill_price, fee_usd)
        else:
            self._open_or_increase_position(symbol, side, quantity, fill_price, leverage, fee_usd)

        logger.info(
            f"[PAPER] {side.value.upper()} {quantity} {symbol} @ {fill_price:.4f} "
            f"(fee={fee_usd:.4f} USD, leverage={leverage}x)"
        )

        return OrderResult(
            exchange_order_id=str(uuid.uuid4()),
            symbol=symbol,
            side=side,
            order_type=order_type,
            requested_quantity=quantity,
            filled_quantity=quantity,
            average_price=fill_price,
            status="filled",
            fee_usd=fee_usd,
            raw={"paper": True},
        )

    def cancel_order(self, symbol: str, exchange_order_id: str) -> bool:
        # En modo paper todas las órdenes son "market" y se llenan al instante,
        # así que no hay nada pendiente que cancelar.
        return True

    def close_position(self, symbol: str) -> OrderResult:
        pos = self._positions.get(symbol)
        if pos is None:
            raise ValueError(f"No hay posición abierta en {symbol} para cerrar.")
        closing_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
        return self.place_order(
            symbol=symbol,
            side=closing_side,
            quantity=pos.quantity,
            order_type=OrderType.MARKET,
            reduce_only=True,
        )

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------
    def _open_or_increase_position(
        self, symbol, side, quantity, fill_price, leverage, fee_usd
    ) -> None:
        self.balance_usd -= fee_usd
        existing = self._positions.get(symbol)
        if existing is None:
            self._positions[symbol] = Position(
                symbol=symbol,
                side=side,
                quantity=quantity,
                entry_price=fill_price,
                leverage=leverage,
                unrealized_pnl_usd=0.0,
            )
        else:
            # Promedio ponderado de precio de entrada si se incrementa la misma dirección.
            total_qty = existing.quantity + quantity
            existing.entry_price = (
                existing.entry_price * existing.quantity + fill_price * quantity
            ) / total_qty
            existing.quantity = total_qty

    def _close_or_reduce_position(self, symbol, quantity, fill_price, fee_usd) -> None:
        pos = self._positions[symbol]
        direction = 1 if pos.side == OrderSide.BUY else -1
        realized_pnl = (fill_price - pos.entry_price) * direction * min(quantity, pos.quantity)
        self.balance_usd += realized_pnl - fee_usd

        pos.quantity -= quantity
        if pos.quantity <= 1e-9:
            del self._positions[symbol]
