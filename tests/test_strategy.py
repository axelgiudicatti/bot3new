from __future__ import annotations

from core.strategy.baseline_strategy import BaselineEmaRsiStrategy
from core.strategy.base import SignalDirection
from core.strategy.features import FEATURE_COLUMNS, add_all_features, add_technical_features


def test_add_technical_features_creates_expected_columns(sample_ohlcv_df):
    features_df = add_technical_features(sample_ohlcv_df)
    for col in ["ema_fast", "ema_slow", "ema_diff_pct", "ema_trend", "rsi", "atr", "atr_pct"]:
        assert col in features_df.columns


def test_add_all_features_creates_full_feature_set(sample_ohlcv_df):
    """`add_all_features` (usado por el motor de IA) debe producir TODAS las
    columnas en `FEATURE_COLUMNS`, incluyendo money flow, divergencias y
    smart money concepts -- a diferencia de `add_technical_features` sola."""
    features_df = add_all_features(sample_ohlcv_df)
    for col in FEATURE_COLUMNS:
        assert col in features_df.columns, f"Falta la columna '{col}' en add_all_features"


def test_money_flow_features_are_bounded(sample_ohlcv_df):
    """CMF y MFI tienen rangos conocidos ([-1,1] y [0,100] respectivamente);
    si el cálculo estuviera mal, fácilmente se saldría de esos rangos."""
    from core.strategy.features import add_money_flow_features

    features_df = add_money_flow_features(sample_ohlcv_df)
    cmf_valid = features_df["cmf"].dropna()
    mfi_valid = features_df["mfi"].dropna()

    assert (cmf_valid.between(-1.01, 1.01)).all()
    assert (mfi_valid.between(-0.01, 100.01)).all()


def test_divergence_features_are_binary_flags(sample_ohlcv_df):
    from core.strategy.features import add_divergence_features

    features_df = add_divergence_features(sample_ohlcv_df)
    assert set(features_df["bullish_divergence"].dropna().unique()).issubset({0, 1})
    assert set(features_df["bearish_divergence"].dropna().unique()).issubset({0, 1})


def test_smart_money_swing_detection_has_no_lookahead():
    """Test de regresión (mismo principio que el filtro de contexto
    multi-timeframe): un swing high/low solo puede usarse como feature DESPUÉS
    de estar confirmado -- es decir, el valor de `last_swing_high` en la barra
    del propio swing (o antes) NO debe reflejar todavía ese swing, porque en
    ese momento aún no se sabe si las barras siguientes lo van a superar."""
    import numpy as np
    import pandas as pd
    import pytest

    from core.strategy.features import add_smart_money_features

    n = 60
    # Un pico claro en el medio de la serie (bar 30), rodeado de valores menores.
    close = np.concatenate([np.linspace(100, 105, 30), [110], np.linspace(105, 100, 29)])
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": [10] * n,
        },
        index=pd.date_range("2026-01-01", periods=n, freq="1min"),
    )

    swing_lookback = 5
    features_df = add_smart_money_features(df, swing_lookback=swing_lookback)

    # En la barra donde ocurre el pico (índice 30) y las siguientes hasta que
    # se confirma, el swing NO debería estar reflejado todavía (sería mirar
    # al futuro). Recién en la barra 30+swing_lookback debe aparecer.
    swing_bar_idx = 30
    for i in range(swing_bar_idx, swing_bar_idx + swing_lookback):
        val = features_df["last_swing_high"].iloc[i]
        assert pd.isna(val) or val < 110, (
            f"El swing high se reflejó antes de tiempo en la barra {i} (look-ahead bias)"
        )

    # Después de confirmado, sí debe propagarse hacia adelante.
    confirmed_val = features_df["last_swing_high"].iloc[swing_bar_idx + swing_lookback + 1]
    assert confirmed_val == pytest.approx(110.1, abs=0.01)


def test_fair_value_gap_detection():
    """Un FVG alcista clásico: vela 1 con high=100, vela 2 cualquiera, vela 3
    con low=105 (sin solapamiento entre vela 1 y vela 3)."""
    import pandas as pd

    from core.strategy.features import add_smart_money_features

    df = pd.DataFrame(
        {
            "open": [98, 102, 106, 107, 108],
            "high": [100, 104, 108, 109, 110],
            "low": [97, 101, 105, 106, 107],
            "close": [99, 103, 107, 108, 109],
            "volume": [10] * 5,
        },
        index=pd.date_range("2026-01-01", periods=5, freq="1min"),
    )
    features_df = add_smart_money_features(df, swing_lookback=1)
    # La vela en índice 2 (low=105) no se solapa con la vela en índice 0 (high=100).
    assert features_df["fvg_bullish"].iloc[2] == 1


def test_baseline_strategy_generates_signal_object(sample_ohlcv_df):
    strategy = BaselineEmaRsiStrategy()
    features_df = strategy.prepare_features(sample_ohlcv_df)
    signal = strategy.generate_signal(features_df)

    assert signal.direction in (SignalDirection.LONG, SignalDirection.SHORT, SignalDirection.FLAT)
    assert 0.0 <= signal.confidence <= 1.0


def test_baseline_strategy_batch_matches_single_signal_shape(sample_ohlcv_df):
    strategy = BaselineEmaRsiStrategy()
    features_df = strategy.prepare_features(sample_ohlcv_df)
    batch_df = strategy.generate_signals_batch(features_df)

    assert "signal_direction" in batch_df.columns
    assert "signal_confidence" in batch_df.columns
    assert len(batch_df) == len(features_df)

    valid_directions = {d.value for d in SignalDirection}
    assert set(batch_df["signal_direction"].unique()).issubset(valid_directions)


def test_insufficient_data_returns_flat_signal():
    import pandas as pd

    strategy = BaselineEmaRsiStrategy()
    tiny_df = pd.DataFrame(
        {"open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [1, 2], "volume": [1, 2]}
    )
    features_df = strategy.prepare_features(tiny_df)
    signal = strategy.generate_signal(features_df)
    assert signal.direction == SignalDirection.FLAT
    assert signal.confidence == 0.0


def test_add_context_trend_feature_aligns_without_lookahead():
    """Verifica que `add_context_trend_feature` alinea velas de un timeframe
    superior (ej. 15m) con el timeframe primario (ej. 1m) usando solo
    información YA CERRADA del contexto -- nunca debe "mirar hacia adelante"
    (ej. una vela de 1m a las 10:05 no puede usar el EMA de contexto de la
    vela de 15m de las 10:15, que todavía no existe en ese momento)."""
    import numpy as np
    import pandas as pd

    from core.strategy.features import add_context_trend_feature

    # Contexto (15m): 4 velas -> cubren 60 minutos, con precios crecientes.
    context_timestamps = pd.date_range("2026-01-01 10:00", periods=4, freq="15min")
    context_df = pd.DataFrame(
        {"open": [100, 110, 120, 130], "high": [101, 111, 121, 131],
         "low": [99, 109, 119, 129], "close": [100, 110, 120, 130],
         "volume": [10, 10, 10, 10]},
        index=context_timestamps,
    )

    # Primario (1m): una vela justo ANTES de que exista la 2da vela de contexto.
    primary_timestamps = pd.date_range("2026-01-01 10:00", periods=20, freq="1min")
    primary_df = pd.DataFrame(
        {"open": np.linspace(100, 103, 20), "high": np.linspace(100, 103, 20) + 0.5,
         "low": np.linspace(100, 103, 20) - 0.5, "close": np.linspace(100, 103, 20),
         "volume": [5] * 20},
        index=primary_timestamps,
    )

    merged = add_context_trend_feature(primary_df, context_df, trend_ema_period=2, column_name="ema_trend_context")

    # Una vela de 1m a las 10:14 (antes de la vela de contexto de las 10:15)
    # solo debe tener disponible el EMA calculado con la vela de contexto de
    # las 10:00 -- NUNCA con la de las 10:15, que en ese momento no existía.
    row_10_14 = merged.loc["2026-01-01 10:14:00"]
    row_10_15 = merged.loc["2026-01-01 10:15:00"]

    assert row_10_14["ema_trend_context"] != row_10_15["ema_trend_context"], (
        "La vela de las 10:14 no debería usar el mismo EMA de contexto que la "
        "de las 10:15 -- eso indicaría look-ahead bias."
    )
    # La vela de las 10:15 en adelante SÍ debe reflejar ya el valor actualizado.
    assert pd.notna(row_10_15["ema_trend_context"])


def test_baseline_strategy_uses_context_trend_when_available():
    """Confirma que la estrategia usa el EMA de contexto (timeframe superior)
    en vez del fallback local cuando se le provee `context_candles`."""
    import numpy as np
    import pandas as pd

    strategy = BaselineEmaRsiStrategy(trend_context_timeframe="15m", trend_context_ema_period=5)

    primary_timestamps = pd.date_range("2026-01-01", periods=200, freq="1min")
    rng = np.random.default_rng(3)
    close = 100 + rng.normal(0, 0.1, 200).cumsum()
    primary_df = pd.DataFrame(
        {"open": close, "high": close + 0.2, "low": close - 0.2, "close": close, "volume": [5] * 200},
        index=primary_timestamps,
    )

    context_timestamps = pd.date_range("2026-01-01", periods=20, freq="15min")
    context_close = 100 + rng.normal(0, 0.5, 20).cumsum()
    context_df = pd.DataFrame(
        {"open": context_close, "high": context_close + 0.5, "low": context_close - 0.5,
         "close": context_close, "volume": [20] * 20},
        index=context_timestamps,
    )

    features_df = strategy.prepare_features(primary_df, context_candles={"15m": context_df})
    assert "ema_trend_context" in features_df.columns
    assert strategy._using_context_trend is True


def test_trend_filter_blocks_longs_in_strong_downtrend():
    """Test de regresión: en una tendencia bajista fuerte y sostenida, el
    filtro de tendencia de fondo (`ema_trend`) debe bloquear las señales LONG
    que puedan surgir de rebotes técnicos de corto plazo (cruces de EMA en
    contra de la tendencia dominante) -- este era exactamente el problema
    detectado en el backtest con datos reales (win rate de longs muy inferior
    al de shorts durante un tramo bajista)."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 400
    # Tendencia bajista fuerte y consistente, con oscilaciones de periodo largo
    # superpuestas (rebotes técnicos sostenidos) que generan cruces alcistas
    # de EMA9/21 pese a la tendencia bajista de fondo.
    trend = np.linspace(200, 100, n)
    oscillation = 15 * np.sin(np.linspace(0, 6 * np.pi, n))
    noise = rng.normal(0, 0.2, n)
    close = trend + oscillation + noise
    high = close + rng.uniform(0.05, 0.2, n)
    low = close - rng.uniform(0.05, 0.2, n)
    open_ = close + rng.uniform(-0.1, 0.1, n)
    volume = rng.uniform(10, 100, n)

    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})

    strategy_with_filter = BaselineEmaRsiStrategy(
        require_trend_alignment=True, trend_ema_period=50, min_signal_confidence=0.0
    )
    features_df = strategy_with_filter.prepare_features(df)
    signals_df = strategy_with_filter.generate_signals_batch(features_df)

    long_signals = (signals_df["signal_direction"] == SignalDirection.LONG.value).sum()
    assert long_signals == 0, "El filtro de tendencia no debería permitir longs en una tendencia bajista fuerte"

    # Sin el filtro, sí deberían poder aparecer longs (confirma que el test no es trivial).
    strategy_without_filter = BaselineEmaRsiStrategy(
        require_trend_alignment=False, trend_ema_period=50, min_signal_confidence=0.0
    )
    features_df_2 = strategy_without_filter.prepare_features(df)
    signals_df_2 = strategy_without_filter.generate_signals_batch(features_df_2)
    long_signals_unfiltered = (signals_df_2["signal_direction"] == SignalDirection.LONG.value).sum()
    assert long_signals_unfiltered > 0, "El escenario de prueba debería producir cruces alcistas sin el filtro"
