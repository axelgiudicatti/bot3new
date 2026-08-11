"""Factory: construye el `SignalGenerator` activo según config.yaml (strategy.name)."""
from __future__ import annotations

from pathlib import Path

from config.settings import get_config
from core.strategy.ai_model import AiLightGbmStrategy
from core.strategy.base import SignalGenerator
from core.strategy.baseline_strategy import BaselineEmaRsiStrategy

_STRATEGIES: dict[str, type[SignalGenerator]] = {
    "baseline_ema_rsi": BaselineEmaRsiStrategy,
    "ai_lightgbm": AiLightGbmStrategy,
}


def _sanitize_symbol(symbol: str) -> str:
    """Convierte un símbolo tipo 'BTC/USDT:USDT' en algo seguro para nombre de archivo."""
    return symbol.replace("/", "-").replace(":", "-")


def model_path_for_symbol(symbol: str, timeframe: str) -> Path:
    """Cada símbolo/timeframe tiene su propio modelo entrenado -- BTC y ETH no
    comparten el mismo archivo de modelo, ya que su dinámica de mercado difiere."""
    return Path("data/models") / f"lightgbm_{_sanitize_symbol(symbol)}_{timeframe}.txt"


def build_strategy(symbol: str | None = None, timeframe: str | None = None) -> SignalGenerator:
    """Construye la estrategia activa según `config.yaml -> strategy.name`.

    `symbol`/`timeframe` son opcionales pero necesarios para `ai_lightgbm`: sin
    ellos, esa estrategia no puede localizar su archivo de modelo entrenado
    específico (ver `model_path_for_symbol`) y arrancará sin modelo cargado
    (generando solo señales FLAT, de forma segura, hasta que se entrene)."""
    cfg = get_config()
    strategy_cfg = cfg["strategy"]
    name = strategy_cfg["name"]
    params = strategy_cfg.get("params", {})

    strategy_cls = _STRATEGIES.get(name)
    if strategy_cls is None:
        raise ValueError(f"Estrategia '{name}' no registrada. Disponibles: {list(_STRATEGIES.keys())}")

    if strategy_cls is BaselineEmaRsiStrategy:
        return strategy_cls(
            ema_fast=params.get("ema_fast", 9),
            ema_slow=params.get("ema_slow", 21),
            rsi_period=params.get("rsi_period", 14),
            rsi_overbought=params.get("rsi_overbought", 70),
            rsi_oversold=params.get("rsi_oversold", 30),
            atr_period=params.get("atr_period", 14),
            momentum_lookback=params.get("momentum_lookback", 5),
            trend_ema_period=params.get("trend_ema_period", 100),
            require_trend_alignment=params.get("require_trend_alignment", True),
            trend_context_timeframe=params.get("trend_context_timeframe", "15m"),
            trend_context_ema_period=params.get("trend_context_ema_period", 50),
            min_signal_confidence=params.get("min_signal_confidence", 0.40),
        )

    # AiLightGbmStrategy
    if symbol and timeframe:
        model_path = model_path_for_symbol(symbol, timeframe)
    else:
        model_path = params.get("model_path", "data/models/lightgbm_signal.txt")

    return strategy_cls(
        model_path=model_path,
        lookahead_bars=params.get("lookahead_bars", 5),
        target_move_pct=params.get("target_move_pct", 0.15),
        min_signal_confidence=params.get("min_signal_confidence", 0.40),
    )
