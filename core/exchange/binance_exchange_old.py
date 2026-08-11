"""
Implementación de `ExecutionEngine` para Binance Futures (USDⓈ-M perpetuos),
vía ccxt. Misma estructura que `kucoin_exchange.py` -- es la prueba de que la
arquitectura exchange-agnostic funciona: cambiar de KuCoin a Binance no tocó
absolutamente nada en `core/strategy`, `core/risk`, `core/backtest` ni
`core/orchestrator`.

Soporta tanto Binance Futures real como el "demo trading" / testnet de
Binance (sandbox de ccxt) mediante el parámetro `sandbox`.
"""
from __future__ import annotations

import datetime as dt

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


class BinanceExecutionEngine(ExecutionEngine):
    name = "binance_futures"

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        sandbox: bool = True,
        dry_run: bool = True,
    ):
        if ccxt is None:
            raise ImportError("ccxt no está instalado. Ejecuta: pip install ccxt")

        self.dry_run = dry_run

        self._client = ccxt.binanceusdm(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
            }
        )

        if sandbox:
            # Binance Demo Trading
            self._client.enable_demo_trading(True)

            self.name = "binance_demo"

            logger.warning(
                "BinanceExecutionEngine corriendo en modo DEMO "
                "(demo-fapi.binance.com)."
            )
        else:
            self.name = "binance"

        if dry_run:
            logger.warning(
                "BinanceExecutionEngine en modo DRY_RUN: "
                "las órdenes se validan pero NO se envían."
            )

    # ------------------------------------------------------------------
    # Datos de mercado
    # ------------------------------------------------------------------
    def get_klines(
        self, symbol: str, timeframe: str, limit: int = 500, since: dt.datetime | None = None
    ) -> list[Kline]:
        since_ms = int(since.timestamp() * 1000) if since else None
        raw = self._client.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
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
        ticker = self._client.fetch_ticker(symbol)
        return float(ticker["last"])

    # ------------------------------------------------------------------
    # Cuenta
    # ------------------------------------------------------------------
    def get_balance(self) -> Balance:
        raw = self._client.fetch_balance()
        usdt = raw.get("USDT", {})
        return Balance(
            total_usd=float(usdt.get("total", 0.0) or 0.0),
            available_usd=float(usdt.get("free", 0.0) or 0.0),
            used_margin_usd=float(usdt.get("used", 0.0) or 0.0),
        )

    def get_positions(self) -> list[Position]:
        raw_positions = self._client.fetch_positions()
        positions = []
        for p in raw_positions:
            contracts = float(p.get("contracts") or 0)
            if contracts == 0:
                continue
            positions.append(
                Position(
                    symbol=p["symbol"],
                    side=OrderSide.BUY if p.get("side") == "long" else OrderSide.SELL,
                    quantity=contracts,
                    entry_price=float(p.get("entryPrice") or 0),
                    leverage=float(p.get("leverage") or 1),
                    unrealized_pnl_usd=float(p.get("unrealizedPnl") or 0),
                    liquidation_price=float(p["liquidationPrice"])
                    if p.get("liquidationPrice")
                    else None,
                )
            )
        return positions

    # ------------------------------------------------------------------
    # Ejecución de órdenes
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
        if self.dry_run:
            logger.info(
                f"[DRY_RUN] Orden simulada: {side.value} {quantity} {symbol} "
                f"@ {'market' if order_type == OrderType.MARKET else price} (leverage={leverage}x)"
            )
            last_price = price or self.get_latest_price(symbol)
            return OrderResult(
                exchange_order_id="dry-run-0",
                symbol=symbol,
                side=side,
                order_type=order_type,
                requested_quantity=quantity,
                filled_quantity=quantity,
                average_price=last_price,
                status="filled",
                fee_usd=0.0,
                raw={"dry_run": True},
            )

        try:
            self._client.set_leverage(leverage, symbol)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"No se pudo fijar leverage para {symbol}: {e}")

        params = {"reduceOnly": reduce_only}
        raw = self._client.create_order(
            symbol=symbol,
            type=order_type.value,
            side=side.value,
            amount=quantity,
            price=price,
            params=params,
        )
        return OrderResult(
            exchange_order_id=str(raw.get("id")),
            symbol=symbol,
            side=side,
            order_type=order_type,
            requested_quantity=quantity,
            filled_quantity=float(raw.get("filled") or quantity),
            average_price=float(raw.get("average") or raw.get("price") or 0),
            status=raw.get("status", "pending"),
            fee_usd=float((raw.get("fee") or {}).get("cost") or 0),
            raw=raw,
        )

    def cancel_order(self, symbol: str, exchange_order_id: str) -> bool:
        if self.dry_run:
            return True
        try:
            self._client.cancel_order(exchange_order_id, symbol)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error cancelando orden {exchange_order_id}: {e}")
            return False

    def close_position(self, symbol: str) -> OrderResult:
        positions = [p for p in self.get_positions() if p.symbol == symbol]
        if not positions:
            raise ValueError(f"No hay posición abierta en {symbol} para cerrar.")
        pos = positions[0]
        closing_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
        return self.place_order(
            symbol=symbol,
            side=closing_side,
            quantity=pos.quantity,
            order_type=OrderType.MARKET,
            reduce_only=True,
        )
