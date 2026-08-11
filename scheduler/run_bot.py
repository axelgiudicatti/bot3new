"""
Entrypoint principal del bot para correr 24/7 en un VPS.

Uso:
    python -m scheduler.run_bot --mode paper
    python -m scheduler.run_bot --mode paper --exchange-provider binance_demo
    python -m scheduler.run_bot --mode live      # requiere API keys + confirmación

Diseñado para correr bajo un supervisor de procesos (systemd, supervisord, o
Docker con `restart: unless-stopped`) que lo reinicie automáticamente si crashea.
"""
from __future__ import annotations

import os
import sys

import typer
from loguru import logger

app = typer.Typer(add_completion=False)

_VALID_PROVIDERS = ("kucoin", "binance_demo", "binance_futures", "bingx_futures")


def _configure_logging(log_level: str) -> None:
    logger.remove()
    logger.add(sys.stderr, level=log_level, colorize=True)
    logger.add(
        "data/logs/bot_{time:YYYY-MM-DD}.log",
        rotation="50 MB",
        retention="14 days",
        level=log_level,
        enqueue=True,
    )


@app.command()
def main(
    mode: str = typer.Option("paper", help="Modo de operación: 'paper' o 'live'"),
    exchange_provider: str = typer.Option(
        None,
        "--exchange-provider",
        help=f"Sobreescribe el exchange configurado en config.yaml. Valores: {', '.join(_VALID_PROVIDERS)}",
    ),
    log_level: str = typer.Option("INFO", help="Nivel de logging"),
):
    if mode not in ("paper", "live"):
        typer.echo("El modo debe ser 'paper' o 'live'.")
        raise typer.Exit(1)

    if exchange_provider is not None and exchange_provider not in _VALID_PROVIDERS:
        typer.echo(f"--exchange-provider debe ser uno de: {', '.join(_VALID_PROVIDERS)}")
        raise typer.Exit(1)

    # Forzamos el modo (y opcionalmente el proveedor de exchange) vía variable
    # de entorno ANTES de importar settings, para que get_settings() lo recoja.
    os.environ["TRADING_MODE"] = mode
    if exchange_provider is not None:
        os.environ["EXCHANGE_PROVIDER"] = exchange_provider

    _configure_logging(log_level)

    if mode == "live":
        logger.warning(
            "⚠️  Estás a punto de iniciar el bot en modo LIVE (dinero real). "
            "Asegúrate de haber validado la estrategia en paper trading durante "
            "varias semanas antes de continuar."
        )
        confirm = input("Escribe 'confirmo' para continuar en modo LIVE: ")
        if confirm.strip().lower() != "confirmo":
            typer.echo("Cancelado por el usuario.")
            raise typer.Exit(0)

    # Import diferido: así TRADING_MODE/EXCHANGE_PROVIDER ya están seteados en
    # el entorno cuando config.settings.get_settings() lea las variables.
    from core.orchestrator.live_engine import run

    logger.info(f"Iniciando bot en modo: {mode.upper()}")
    run()


if __name__ == "__main__":
    app()
