"""Fixtures compartidas para los tests."""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd
import pytest

# Forzamos una base de datos SQLite en memoria/temporal para tests, para no
# tocar nunca la base de datos real de desarrollo.
os.environ.setdefault("DATABASE_URL", "sqlite:///./data/test_trading_bot.db")
os.environ.setdefault("TRADING_MODE", "paper")


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Genera un DataFrame OHLCV sintético con una tendencia + ruido, suficiente
    para ejercitar indicadores técnicos y la estrategia baseline."""
    rng = np.random.default_rng(seed=42)
    n = 500
    timestamps = pd.date_range(
        end=dt.datetime.now(dt.timezone.utc), periods=n, freq="1min"
    )

    # Tendencia alcista suave + ruido, para generar cruces de EMA de forma realista.
    trend = np.linspace(100, 115, n)
    noise = rng.normal(0, 0.6, n).cumsum() * 0.05
    close = trend + noise

    high = close + rng.uniform(0.05, 0.3, n)
    low = close - rng.uniform(0.05, 0.3, n)
    open_ = close + rng.uniform(-0.2, 0.2, n)
    volume = rng.uniform(10, 100, n)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=timestamps,
    )
    return df


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    """Limpia el cache de `get_settings`/`get_config` entre tests para que
    los cambios de variables de entorno se reflejen correctamente."""
    from config.settings import get_config, get_settings

    get_settings.cache_clear()
    get_config.cache_clear()
    yield
    get_settings.cache_clear()
    get_config.cache_clear()
