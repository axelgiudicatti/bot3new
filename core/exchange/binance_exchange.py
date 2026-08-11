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
        leverage: float = 20.0,
        reduce_only: bool = False,
    ) -> OrderResult:
        if self.dry_run:
            logger.info(
                f"[DRY_RUN] Orden simulada: {side.value} {quantity} {symbol} "
                f"@ {'market' if order_type == OrderType.MARKET else price} "
                f"(leverage={leverage}x)"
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

        # --------------------------------------------------------------
        # Leverage
        # --------------------------------------------------------------
        try:
            leverage_int = int(leverage)

            if leverage_int < 1:
                raise ValueError(f"Leverage inválido: {leverage}")

            self._client.set_leverage(leverage_int, symbol)

            logger.debug(
                f"[{symbol}] Leverage configurado: {leverage_int}x"
            )

        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"[{symbol}] No se pudo configurar leverage={leverage}: {e}"
            ) from e

        # --------------------------------------------------------------
        # Orden
        # --------------------------------------------------------------
        params = {
            "reduceOnly": reduce_only,
        }

        raw = self._client.create_order(
            symbol=symbol,
            type=order_type.value,
            side=side.value,
            amount=quantity,
            price=price,
            params=params,
        )

        order_id = str(raw.get("id"))
        filled_quantity = float(raw.get("filled") or 0.0)

        # --------------------------------------------------------------
        # Binance Futures puede devolver:
        #
        #   status = FILLED
        #   filled = 479
        #   average = None
        #   price = 0
        #
        # Para MARKET esto puede ser normal.
        # Reconciliamos el fill consultando los trades reales.
        # --------------------------------------------------------------
        average_price = float(
            raw.get("average")
            or raw.get("price")
            or 0.0
        )

        if filled_quantity > 0 and average_price <= 0:
            logger.info(
                f"[{symbol}] Orden {order_id} FILLED sin average_price. "
                f"Reconciliando trades..."
            )

            try:
                trades = self._client.fetch_my_trades(
                    symbol,
                    params={"orderId": order_id},
                )

                total_quantity = 0.0
                total_cost = 0.0

                for trade in trades:
                    trade_order_id = str(
                        trade.get("order")
                        or trade.get("info", {}).get("orderId", "")
                    )

                    if trade_order_id and trade_order_id != order_id:
                        continue

                    trade_quantity = float(
                        trade.get("amount")
                        or trade.get("info", {}).get("qty")
                        or 0.0
                    )

                    trade_price = float(
                        trade.get("price")
                        or trade.get("info", {}).get("price")
                        or 0.0
                    )

                    if trade_quantity <= 0 or trade_price <= 0:
                        continue

                    total_quantity += trade_quantity
                    total_cost += trade_quantity * trade_price

                if total_quantity > 0:
                    average_price = total_cost / total_quantity

                    logger.success(
                        f"💱 [{symbol}] Fill reconciliado: "
                        f"{total_quantity:.6f} @ {average_price:.6f}"
                    )

            except Exception as e:  # noqa: BLE001
                logger.error(
                    f"[{symbol}] Error reconciliando fill de orden "
                    f"{order_id}: {e}"
                )

        # --------------------------------------------------------------
        # Nunca devolver una orden FILLED con precio 0.
        # --------------------------------------------------------------
        if filled_quantity > 0 and average_price <= 0:
            raise RuntimeError(
                f"{symbol}: Binance reportó la orden {order_id} como "
                f"FILLED con {filled_quantity:.6f} contratos, pero no "
                f"se pudo determinar un precio medio de ejecución válido."
            )

        return OrderResult(
            exchange_order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            requested_quantity=quantity,
            filled_quantity=filled_quantity,
            average_price=average_price,
            status=raw.get("status", "pending"),
            fee_usd=float((raw.get("fee") or {}).get("cost") or 0),
            raw=raw,
        )

    def place_protection_orders(
        self,
        symbol: str,
        position_side: OrderSide,
        stop_loss_price: float,
        take_profit_price: float,
    ) -> dict:
        """Coloca SL/TP MARKET que cierran toda la posición.

        En Binance Futures usamos STOP_MARKET y TAKE_PROFIT_MARKET con
        closePosition=True. Esto hace que el trigger cierre la posición
        completa sin necesidad de conocer el tamaño exacto en el momento
        de colocar la orden.
        """
        if stop_loss_price <= 0 or take_profit_price <= 0:
            raise ValueError(
                f"Precios de protección inválidos: "
                f"SL={stop_loss_price}, TP={take_profit_price}"
            )

        if self.dry_run:
            logger.info(
                f"[DRY_RUN] Protección simulada {symbol}: "
                f"SL={stop_loss_price:.4f}, TP={take_profit_price:.4f}"
            )
            return {
                "stop_loss_id": f"dry-run-sl-{symbol}",
                "take_profit_id": f"dry-run-tp-{symbol}",
            }

        closing_side = (
            "sell" if position_side == OrderSide.BUY else "buy"
        )

        common_params = {
            "closePosition": True,
            "workingType": "MARK_PRICE",
        }

        try:
            sl_raw = self._client.create_order(
                symbol=symbol,
                type="STOP_MARKET",
                side=closing_side,
                amount=None,
                price=None,
                params={
                    **common_params,
                    "stopPrice": stop_loss_price,
                },
            )

            try:
                tp_raw = self._client.create_order(
                    symbol=symbol,
                    type="TAKE_PROFIT_MARKET",
                    side=closing_side,
                    amount=None,
                    price=None,
                    params={
                        **common_params,
                        "stopPrice": take_profit_price,
                    },
                )
            except Exception:
                # No dejamos un SL huérfano si el TP falla.
                try:
                    self._client.cancel_order(str(sl_raw["id"]), symbol)
                except Exception as cancel_error:  # noqa: BLE001
                    logger.error(
                        f"No se pudo cancelar SL huérfano en {symbol}: "
                        f"{cancel_error}"
                    )
                raise

            return {
                "stop_loss_id": str(sl_raw.get("id")),
                "take_profit_id": str(tp_raw.get("id")),
                "stop_loss_raw": sl_raw,
                "take_profit_raw": tp_raw,
            }

        except Exception as e:  # noqa: BLE001
            logger.error(
                f"Error colocando SL/TP en Binance para {symbol}: {e}"
            )
            raise

    def cancel_order(self, symbol: str, exchange_order_id: str) -> bool:
        if self.dry_run:
            return True
        try:
            self._client.cancel_order(exchange_order_id, symbol)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Error cancelando orden {exchange_order_id}: {e}")
            return False

    def cancel_protection_orders(self, symbol: str) -> int:
        """Cancela las órdenes condicionales abiertas del símbolo."""
        if self.dry_run:
            logger.info(f"[DRY_RUN] Cancelación de protección simulada: {symbol}")
            return 0

        open_orders = self._client.fetch_open_orders(symbol)
        cancelled = 0

        protection_types = {
            "STOP_MARKET",
            "TAKE_PROFIT_MARKET",
            "STOP",
            "TAKE_PROFIT",
        }

        for order in open_orders:
            order_type = str(order.get("type") or "").upper()
            if order_type not in protection_types:
                continue

            order_id = str(order.get("id"))
            try:
                self._client.cancel_order(order_id, symbol)
                cancelled += 1
                logger.info(
                    f"🧹 [{symbol}] Protección cancelada: "
                    f"{order_type} id={order_id}"
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"[{symbol}] No se pudo cancelar {order_type} "
                    f"id={order_id}: {e}"
                )

        return cancelled

    def close_position(self, symbol: str) -> OrderResult:
        positions = [p for p in self.get_positions() if p.symbol == symbol]
        if not positions:
            raise ValueError(f"No hay posición abierta en {symbol} para cerrar.")
        pos = positions[0]

        # Antes de cerrar manualmente/revertir, eliminamos SL/TP antiguos para
        # que no puedan dispararse sobre una posición que ya no existe o que
        # ha cambiado de dirección.
        self.cancel_protection_orders(symbol)

        closing_side = (
            OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
        )

        result = self.place_order(
            symbol=symbol,
            side=closing_side,
            quantity=pos.quantity,
            order_type=OrderType.MARKET,
            reduce_only=True,
        )

        logger.success(
            f"🔒 [{symbol}] Posición cerrada: "
            f"{pos.side.value} {pos.quantity:.6f} -> "
            f"{closing_side.value} @ {result.average_price:.4f}"
        )

        return result
