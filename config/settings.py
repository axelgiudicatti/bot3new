"""
Carga centralizada de configuración.

Combina:
  - Variables de entorno / .env (secretos, flags de entorno) -> clase Settings
  - config/config.yaml (parámetros de estrategia, riesgo, símbolos) -> get_config()

Cualquier módulo del sistema debe importar la config desde aquí, nunca leer
os.environ o el YAML directamente. Esto permite testear con configs distintas
inyectando un path de YAML alternativo.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class Settings(BaseSettings):
    """Configuración sensible / de entorno, cargada desde .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "production"] = "development"
    trading_mode: Literal["paper", "live"] = "paper"

    # Proveedor de exchange activo. Determina qué ExecutionEngine construye
    # `core/exchange/factory.py`. Ver también `exchange.provider` en config.yaml
    # (config.yaml es la fuente de verdad; esta variable de entorno es un
    # override rápido opcional, útil para cambiar de exchange sin editar YAML).
    exchange_provider: Literal[
        "kucoin", "binance_demo", "binance_futures", "bingx_futures"
    ] | None = None

    database_url: str = f"sqlite:///{PROJECT_ROOT}/data/trading_bot.db"

    kucoin_api_key: str = ""
    kucoin_api_secret: str = ""
    kucoin_api_passphrase: str = ""
    kucoin_sandbox: bool = True

    binance_api_key: str = ""
    binance_api_secret: str = ""

    bingx_api_key: str = ""
    bingx_api_secret: str = ""

    max_risk_per_trade_pct: float = 0.5
    max_daily_drawdown_pct: float = 3.0
    max_open_positions: int = 3
    default_leverage: int = 3

    dashboard_secret_key: str = "change-me-please"
    dashboard_port: int = 8000

    log_level: str = "INFO"

    @property
    def has_kucoin_credentials(self) -> bool:
        return bool(self.kucoin_api_key and self.kucoin_api_secret and self.kucoin_api_passphrase)

    @property
    def has_binance_credentials(self) -> bool:
        return bool(self.binance_api_key and self.binance_api_secret)

    @property
    def has_bingx_credentials(self) -> bool:
        return bool(self.bingx_api_key and self.bingx_api_secret)

    def has_credentials_for(self, provider: str) -> bool:
        return {
            "kucoin": self.has_kucoin_credentials,
            "binance_demo": self.has_binance_credentials,
            "binance_futures": self.has_binance_credentials,
            "bingx_futures": self.has_bingx_credentials,
        }.get(provider, False)


@functools.lru_cache
def get_settings() -> Settings:
    return Settings()


@functools.lru_cache
def get_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Carga config.yaml (parámetros de estrategia/riesgo/símbolos)."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_symbols() -> list[str]:
    """Devuelve la lista de símbolos configurados, p.ej. ['BTC/USDT:USDT', ...]."""
    return [s["symbol"] for s in get_config()["symbols"]]


if __name__ == "__main__":
    # Sanity check rápido: `python -m config.settings`
    settings = get_settings()
    cfg = get_config()
    print("Entorno:", settings.environment, "| Modo:", settings.trading_mode)
    print("Símbolos configurados:", get_symbols())
    print("¿Credenciales KuCoin presentes?", settings.has_kucoin_credentials)
