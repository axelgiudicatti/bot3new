"""
CLI para probar la conexión REAL a un exchange (no el simulador de paper
trading) antes de arrancar el bot -- mucho más fácil de depurar problemas de
credenciales, URLs, o modo demo/sandbox sin tener que levantar el orquestador
completo.

Uso:
    python -m scheduler.check_connection --exchange-provider binance_demo
    python -m scheduler.check_connection --exchange-provider kucoin
    python -m scheduler.check_connection --exchange-provider bingx_futures

⚠️ IMPORTANTE: esto SIEMPRE se conecta de verdad al exchange (fuerza modo
live internamente solo para esta prueba, no ejecuta ninguna orden -- solo
lee el balance). Necesitás tener las API keys correspondientes ya cargadas
en tu `.env`. Si corrés el bot con `--mode paper`, el bot NUNCA usa esta
conexión real -- opera contra un simulador propio (`PaperExchange`), que
solo toma PRECIOS PÚBLICOS del proveedor elegido, no tu cuenta real/demo.
Para que el bot realmente opere sobre tu cuenta demo de Binance (y que las
operaciones se vean reflejadas en la web de Binance), tenés que usar
`--mode live` con `--exchange-provider binance_demo`, no `--mode paper`.
"""
from __future__ import annotations

import os

import typer
from loguru import logger

app = typer.Typer(add_completion=False)

_VALID_PROVIDERS = ("kucoin", "binance_demo", "binance_futures", "bingx_futures")


@app.command()
def main(
    exchange_provider: str = typer.Option(
        ..., "--exchange-provider", help=f"Uno de: {', '.join(_VALID_PROVIDERS)}"
    ),
):
    if exchange_provider not in _VALID_PROVIDERS:
        typer.echo(f"--exchange-provider debe ser uno de: {', '.join(_VALID_PROVIDERS)}")
        raise typer.Exit(1)

    # Fuerza modo live SOLO para esta prueba de conexión (no ejecuta órdenes,
    # solo lee balance) -- así probamos la conexión real, no el simulador.
    os.environ["TRADING_MODE"] = "live"
    os.environ["EXCHANGE_PROVIDER"] = exchange_provider

    from config.settings import get_settings
    from core.exchange.factory import build_execution_engine

    settings = get_settings()
    if not settings.has_credentials_for(exchange_provider):
        logger.error(
            f"❌ No hay API keys configuradas en .env para '{exchange_provider}'. "
            f"Revisá .env.example para ver qué variables necesitás (ej. BINANCE_API_KEY/SECRET "
            f"para binance_demo/binance_futures, BINGX_API_KEY/SECRET para bingx_futures, "
            f"KUCOIN_API_KEY/SECRET/PASSPHRASE para kucoin)."
        )
        raise typer.Exit(1)

    logger.info(f"Probando conexión REAL a: {exchange_provider}...")
    try:
        engine = build_execution_engine()
        balance = engine.get_balance()
        positions = engine.get_positions()
    except Exception as e:  # noqa: BLE001
        logger.error(f"❌ Falló la conexión a {exchange_provider}: {e}")
        logger.info(
            "Chequeá: (1) que las API keys sean correctas y del tipo correcto (demo vs real -- "
            "no se pueden mezclar), (2) que la IP esté permitida si configuraste restricciones, "
            "(3) que la cuenta tenga habilitado Futures trading."
        )
        raise typer.Exit(1)

    logger.success(f"✅ Conexión exitosa a {exchange_provider} ({engine.name})")
    logger.info(f"  Equity total     : {balance.total_usd:,.2f} USD")
    logger.info(f"  Disponible       : {balance.available_usd:,.2f} USD")
    logger.info(f"  Margen usado     : {balance.used_margin_usd:,.2f} USD")
    logger.info(f"  Posiciones abiertas: {len(positions)}")
    for p in positions:
        logger.info(f"    - {p.symbol}: {p.side.value} {p.quantity} @ {p.entry_price:.4f}")

    if exchange_provider in ("binance_demo",):
        logger.info(
            "ℹ️  Recordá: 'binance_demo' usa el servicio 'Futures Demo Trading' de Binance "
            "(demo-fapi.binance.com) -- el 'Futures Testnet' viejo fue descontinuado. Las API "
            "keys deben crearse específicamente desde la sección 'Binance Demo Trading' en tu "
            "cuenta, no sirven las keys de testnet viejas."
        )


if __name__ == "__main__":
    app()
