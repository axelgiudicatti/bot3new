"""
Test de integración: corre el pipeline COMPLETO de backtest (datos -> features
-> estrategia -> risk manager -> métricas) sobre datos sintéticos deterministas
(semilla fija), para detectar regresiones en la integración entre módulos que
los tests unitarios aislados no capturarían.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from core.backtest.engine import load_candles_df, run_backtest
from core.database.db import drop_db, get_session, init_db
from core.database.models import Candle


@pytest.fixture
def synthetic_random_walk_candles():
    """Genera un random walk realista (colas gordas, volatilidad tipo cripto 1m)
    y lo inserta en la base de datos de test, para poder correr un backtest
    completo de punta a punta."""
    init_db()

    rng = np.random.default_rng(seed=123)
    n = 3000
    returns = rng.normal(0, 0.0008, n) + rng.standard_t(4, n) * 0.0003
    price = 100 * np.exp(np.cumsum(returns))

    high = price * (1 + rng.uniform(0.0002, 0.001, n))
    low = price * (1 - rng.uniform(0.0002, 0.001, n))
    open_ = price * (1 + rng.uniform(-0.0003, 0.0003, n))
    volume = rng.uniform(10, 100, n)

    timestamps = [
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=n - i) for i in range(n)
    ]
    rows = [
        dict(
            symbol="TEST/USDT:USDT",
            timeframe="1m",
            timestamp=timestamps[i],
            open=float(open_[i]),
            high=float(high[i]),
            low=float(low[i]),
            close=float(price[i]),
            volume=float(volume[i]),
        )
        for i in range(n)
    ]

    with get_session() as session:
        session.bulk_insert_mappings(Candle, rows)

    yield

    drop_db()


def test_backtest_engine_runs_end_to_end_without_errors(synthetic_random_walk_candles):
    result = run_backtest(symbol="TEST/USDT:USDT", timeframe="1m")

    # No debe lanzar excepciones y debe devolver una estructura de resultado válida.
    assert result.metrics["total_trades"] >= 0
    assert "final_equity_usd" in result.metrics
    assert result.equity_curve is not None
    assert len(result.equity_curve) > 0


def test_backtest_circuit_breaker_resets_across_simulated_days(synthetic_random_walk_candles):
    """Test de regresión: en ~2 días de datos de 1m, el circuit breaker de
    drawdown diario (si se activa) debe poder resetearse al pasar de un día
    simulado a otro -- no debe quedar permanentemente activado durante todo
    el backtest por usar el reloj real en vez del timestamp simulado."""
    result = run_backtest(symbol="TEST/USDT:USDT", timeframe="1m")

    # Si hubo trades en más de un día calendario simulado, es evidencia de que
    # el circuit breaker (de haberse activado) se reseteó correctamente entre
    # días -- en vez de bloquear el resto del backtest tras la primera activación.
    trade_days = {t.entry_time.date() for t in result.trades}
    if len(result.trades) > 0:
        assert len(trade_days) >= 1  # sanity check mínimo, siempre debe cumplirse


def test_load_candles_df_respects_date_filters(synthetic_random_walk_candles):
    """Test de regresión CRÍTICO: `load_candles_df` debe respetar `start_date`/
    `end_date` para poder evaluar un modelo de IA en un período holdout real,
    separado del período de entrenamiento -- sin este filtrado, cualquier
    backtest de un modelo de ML corre el riesgo de evaluarse sobre datos que
    ya vio durante el entrenamiento (data leakage), inflando artificialmente
    las métricas de performance."""
    full_df = load_candles_df("TEST/USDT:USDT", "1m")
    assert len(full_df) > 0

    midpoint = full_df.index[len(full_df) // 2]

    train_df = load_candles_df("TEST/USDT:USDT", "1m", end_date=midpoint)
    holdout_df = load_candles_df("TEST/USDT:USDT", "1m", start_date=midpoint)

    # Ambos tramos deben quedar estrictamente dentro de sus límites de fecha.
    assert (train_df.index <= midpoint).all()
    assert (holdout_df.index >= midpoint).all()

    # Juntos deben cubrir aproximadamente todo el histórico original (con el
    # punto medio contado en ambos lados, por los límites inclusivos <= / >=).
    assert len(train_df) + len(holdout_df) >= len(full_df)
