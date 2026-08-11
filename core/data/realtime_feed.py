"""
Feed de datos en tiempo real.

Implementación actual: **polling** vía REST (fetch_ohlcv cada N segundos), que
funciona sin ninguna dependencia adicional y es suficiente para timeframes de
1m en scalping moderado. Es intercambiable por un WebSocket real (ccxt.pro o el
SDK nativo de KuCoin) implementando la misma interfaz `RealtimeFeed` — el resto
del sistema (orquestador) solo llama a `.get_latest_candle()` / `.stream()`.

Para pasar a WebSocket real en el futuro:
    - Instalar `ccxtpro` o `kucoin-python`
    - Crear `WebSocketRealtimeFeed(RealtimeFeed)` con la misma interfaz
    - Cambiar la instanciación en `core/orchestrator/live_engine.py`
"""
from __future__ import annotations

import asyncio
import datetime as dt
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from loguru import logger

from core.exchange.base import ExecutionEngine, Kline


class RealtimeFeed(ABC):
    @abstractmethod
    async def stream(self, symbol: str, timeframe: str) -> AsyncIterator[Kline]:
        """Yield de velas nuevas conforme se van cerrando."""
        raise NotImplementedError


class PollingRealtimeFeed(RealtimeFeed):
    """Obtiene la última vela cerrada vía REST cada `poll_interval_seconds`."""

    def __init__(self, engine: ExecutionEngine, poll_interval_seconds: int = 5):
        self.engine = engine
        self.poll_interval_seconds = poll_interval_seconds

    async def stream(self, symbol: str, timeframe: str) -> AsyncIterator[Kline]:
        last_timestamp: dt.datetime | None = None
        while True:
            try:
                klines = self.engine.get_klines(symbol, timeframe, limit=2)
                if klines:
                    # La última vela puede seguir "en formación"; usamos la penúltima
                    # como última vela CERRADA para evitar señales sobre datos incompletos.
                    closed_candle = klines[-2] if len(klines) >= 2 else klines[-1]
                    if last_timestamp is None or closed_candle.timestamp > last_timestamp:
                        last_timestamp = closed_candle.timestamp
                        yield closed_candle
            except Exception as e:  # noqa: BLE001
                logger.error(f"Error obteniendo datos en tiempo real de {symbol}: {e}")

            await asyncio.sleep(self.poll_interval_seconds)


def build_realtime_feed(engine: ExecutionEngine, poll_interval_seconds: int = 5) -> RealtimeFeed:
    """Factory equivalente a `core.exchange.factory` pero para el feed en vivo."""
    return PollingRealtimeFeed(engine, poll_interval_seconds=poll_interval_seconds)
