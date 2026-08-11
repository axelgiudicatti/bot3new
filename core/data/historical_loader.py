"""
Descarga datos históricos OHLCV y los persiste en la base de datos.

Uso:
    python -m core.data.historical_loader download --symbol "BTC/USDT:USDT" --timeframe 1m --days 7
    python -m core.data.historical_loader download-all --days 180
"""
from __future__ import annotations

import datetime as dt

import typer
from loguru import logger
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.postgresql import insert as pg_insert

from config.settings import get_config, get_settings
from core.database.db import get_session, init_db
from core.database.models import Candle
from core.exchange.factory import get_market_data_id
from core.exchange.paper_exchange import PaperExchange

app = typer.Typer(add_completion=False)


def _upsert_candles(session, rows: list[dict]) -> int:
    """Inserta velas evitando duplicados (symbol, timeframe, timestamp)."""
    if not rows:
        return 0

    dialect = session.bind.dialect.name
    insert_fn = sqlite_insert if dialect == "sqlite" else pg_insert
    stmt = insert_fn(Candle).values(rows)
    stmt = stmt.on_conflict_do_nothing(index_elements=["symbol", "timeframe", "timestamp"])
    result = session.execute(stmt)
    return result.rowcount or 0


def download_candles(symbol: str, timeframe: str, days: int = 7, batch_limit: int = 500) -> int:
    """Lógica real de descarga, como función plana con valores por defecto
    normales de Python (NO `typer.Option(...)`).

    IMPORTANTE: esta función existe separada del comando CLI `download()` a
    propósito. Si `download_all()` (o cualquier otro código) llamara
    directamente a una función decorada cuyos parámetros usan
    `typer.Option(...)` como default, esos defaults NO se resuelven a su
    valor real cuando se invoca como función de Python normal (fuera del
    parseo de la CLI) -- quedan como el objeto interno `OptionInfo` de Typer
    en vez del valor (ej. `500`), lo que rompe más abajo en `ccxt` con un
    error como `'<' not supported between instances of 'int' and 'OptionInfo'`.
    """
    init_db()
    # Usamos PaperExchange únicamente como cliente de datos públicos (no requiere keys).
    source = PaperExchange(market_data_source=get_market_data_id())

    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    total_saved = 0

    with get_session() as session:
        cursor = since
        while cursor < dt.datetime.now(dt.timezone.utc):
            klines = source.get_klines(symbol, timeframe, limit=batch_limit, since=cursor)
            if not klines:
                break

            rows = [
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "timestamp": k.timestamp,
                    "open": k.open,
                    "high": k.high,
                    "low": k.low,
                    "close": k.close,
                    "volume": k.volume,
                }
                for k in klines
            ]
            saved = _upsert_candles(session, rows)
            total_saved += saved
            logger.info(
                f"{symbol} {timeframe}: {len(klines)} velas obtenidas, {saved} nuevas guardadas "
                f"(desde {klines[0].timestamp} hasta {klines[-1].timestamp})"
            )

            last_ts = klines[-1].timestamp
            if last_ts <= cursor:
                break
            cursor = last_ts

    logger.success(f"{symbol} {timeframe}: descarga completa. Total de velas nuevas guardadas: {total_saved}")
    return total_saved


@app.command()
def download(
    symbol: str = typer.Option(..., help="Símbolo, p.ej. 'BTC/USDT:USDT'"),
    timeframe: str = typer.Option("1m", help="Timeframe: 1m, 5m, 15m..."),
    days: int = typer.Option(7, help="Días de histórico a descargar hacia atrás"),
    batch_limit: int = typer.Option(500, help="Velas por request a la API"),
):
    """Descarga histórico OHLCV y lo guarda en la base de datos (evitando duplicados)."""
    download_candles(symbol=symbol, timeframe=timeframe, days=days, batch_limit=batch_limit)


@app.command()
def download_all(
    days: int = typer.Option(7, help="Días de histórico a descargar hacia atrás"),
):
    """Descarga histórico para todos los símbolos/timeframes definidos en config.yaml."""
    cfg = get_config()
    symbols = [s["symbol"] for s in cfg["symbols"]]
    timeframes = [cfg["timeframes"]["primary"], *cfg["timeframes"]["context"]]
    for symbol in symbols:
        for tf in timeframes:
            download_candles(symbol=symbol, timeframe=tf, days=days)


if __name__ == "__main__":
    app()
