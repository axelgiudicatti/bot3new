"""
Factory: construye la implementación de `ExecutionEngine` correcta según la
configuración actual (paper vs live, y qué exchange real usar).

Este es el ÚNICO lugar del proyecto que decide "qué exchange concreto usar".
El orquestador, backtest, dashboard, etc. solo reciben un `ExecutionEngine` y
no les importa si por debajo es KuCoin, Binance, BingX o el simulador de
paper trading -- cambiar de exchange es una línea en `config.yaml`
(`exchange.provider`), nunca un cambio de código.
"""
from __future__ import annotations

from loguru import logger

from config.settings import get_config, get_settings
from core.exchange.base import ExecutionEngine
from core.exchange.bingx_exchange import BingXExecutionEngine
from core.exchange.binance_exchange import BinanceExecutionEngine
from core.exchange.kucoin_exchange import KuCoinExecutionEngine
from core.exchange.paper_exchange import PaperExchange

# Registro de proveedores soportados. Añadir uno nuevo es: implementar su
# `ExecutionEngine`, registrarlo aquí, y listo -- nada más en el proyecto
# necesita cambiar. `market_data_id` es el nombre de clase ccxt usado para
# obtener velas/precios públicos (incluso en modo paper trading, sin keys).
_PROVIDERS: dict[str, dict] = {
    "kucoin": {
        "engine_cls": KuCoinExecutionEngine,
        "market_data_id": "kucoinfutures",
        "sandbox": None,  # usa settings.kucoin_sandbox
        "credential_check": "kucoin",
    },
    "binance_demo": {
        "engine_cls": BinanceExecutionEngine,
        "market_data_id": "binanceusdm",
        "sandbox": True,
        "demo": True,
        "credential_check": "binance_demo",
    },
    "binance_futures": {
        "engine_cls": BinanceExecutionEngine,
        "market_data_id": "binanceusdm",
        "sandbox": False,
        "credential_check": "binance_futures",
    },
    "bingx_futures": {
        "engine_cls": BingXExecutionEngine,
        "market_data_id": "bingx",
        "sandbox": False,
        "credential_check": "bingx_futures",
    },
}


def get_active_provider() -> str:
    """Determina el proveedor activo: la variable de entorno EXCHANGE_PROVIDER
    tiene prioridad (para poder cambiar de exchange sin editar YAML), y si no
    está seteada, se usa `exchange.provider` de config.yaml."""
    settings = get_settings()
    cfg = get_config()
    provider = settings.exchange_provider or cfg["exchange"]["provider"]
    if provider not in _PROVIDERS:
        raise ValueError(
            f"Proveedor de exchange '{provider}' no soportado. Disponibles: {list(_PROVIDERS.keys())}"
        )
    return provider


def get_market_data_id(provider: str | None = None) -> str:
    """Nombre de clase ccxt usada para obtener datos públicos (histórico,
    precios) de ese proveedor -- funciona sin API keys."""
    provider = provider or get_active_provider()
    return _PROVIDERS[provider]["market_data_id"]


def build_execution_engine() -> ExecutionEngine:
    settings = get_settings()
    provider = get_active_provider()
    provider_cfg = _PROVIDERS[provider]

    if settings.trading_mode == "paper":
        cfg = get_config()
        logger.info(
            f"Construyendo PaperExchange (modo simulado, sin riesgo real). "
            f"Datos de mercado vía: {provider_cfg['market_data_id']} (proveedor activo: {provider})"
        )
        return PaperExchange(
            initial_balance_usd=cfg["backtest"]["initial_balance_usd"],
            fee_pct=cfg["backtest"]["fee_pct"],
            slippage_pct=cfg["backtest"]["slippage_pct"],
            market_data_source=provider_cfg["market_data_id"],
        )

    if not settings.has_credentials_for(provider):
        raise RuntimeError(
            f"TRADING_MODE=live pero no hay credenciales configuradas para '{provider}' en .env. "
            f"Añade las API keys correspondientes o usa TRADING_MODE=paper."
        )

    engine_cls = provider_cfg["engine_cls"]
    sandbox = provider_cfg["sandbox"] if provider_cfg["sandbox"] is not None else settings.kucoin_sandbox

    # Credenciales según el proveedor (cada exchange tiene su propio set en .env).
    if provider == "kucoin":
        api_key, api_secret, api_passphrase = (
            settings.kucoin_api_key,
            settings.kucoin_api_secret,
            settings.kucoin_api_passphrase,
        )
    elif provider in ("binance_demo", "binance_futures"):
        api_key, api_secret, api_passphrase = settings.binance_api_key, settings.binance_api_secret, ""
    else:  # bingx_futures
        api_key, api_secret, api_passphrase = settings.bingx_api_key, settings.bingx_api_secret, ""

    cfg = get_config()
    logger.warning(f"Construyendo exchange REAL: {provider} (sandbox={sandbox})")
    return engine_cls(
        api_key=api_key,
        api_secret=api_secret,
        api_passphrase=api_passphrase,
        sandbox=sandbox,
        dry_run=cfg["execution"]["dry_run"],
    )
