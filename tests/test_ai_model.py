"""Tests del motor de IA (`AiLightGbmStrategy`): entrenamiento y generación de señales."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.strategy.ai_model import AiLightGbmStrategy
from core.strategy.base import SignalDirection


@pytest.fixture
def sample_multi_tf_data():
    """Genera datos sintéticos de 1m suficientemente largos (~6000 velas, ~4
    días) para que el warmup de los features multi-timeframe (EMA200 sobre
    15m necesita ~200 velas de 15m = ~3000 velas de 1m) tenga margen real, y
    deriva el contexto de 5m/15m por resampling OHLC correcto -- igual que se
    haría con datos reales del exchange."""
    rng = np.random.default_rng(21)
    n = 6000
    timestamps = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=n, freq="1min")

    returns = rng.normal(0, 0.0005, n)
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.uniform(0.0001, 0.0008, n))
    low = close * (1 - rng.uniform(0.0001, 0.0008, n))
    open_ = close * (1 + rng.uniform(-0.0003, 0.0003, n))
    volume = rng.uniform(10, 100, n)

    df_1m = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=timestamps,
    )

    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    df_5m = df_1m.resample("5min").agg(agg).dropna()
    df_15m = df_1m.resample("15min").agg(agg).dropna()

    return df_1m, df_5m, df_15m


@pytest.fixture
def trained_strategy(sample_multi_tf_data, tmp_path):
    """Entrena una instancia de `AiLightGbmStrategy` sobre datos sintéticos
    (con contexto 5m/15m real) y la devuelve lista para generar señales --
    valida que el pipeline completo de entrenamiento (features multi-timeframe
    -> labels -> LightGBM -> guardado) no crashea."""
    df_1m, df_5m, df_15m = sample_multi_tf_data
    model_path = tmp_path / "test_model.txt"
    strategy = AiLightGbmStrategy(
        model_path=model_path, lookahead_bars=5, target_move_pct=0.1, min_signal_confidence=0.3
    )
    metrics = strategy.train(df_1m, context_candles={"5m": df_5m, "15m": df_15m}, save=True)
    return strategy, metrics


def test_training_produces_valid_metrics(trained_strategy):
    strategy, metrics = trained_strategy
    assert "validation_accuracy" in metrics
    assert 0.0 <= metrics["validation_accuracy"] <= 1.0
    assert metrics["n_train"] > 0
    assert metrics["n_val"] > 0


def test_training_reports_class_balance(trained_strategy):
    """El reporte de balance de clases (flat/long/short) es clave para
    diagnosticar por qué un modelo termina 'indeciso' -- si 'flat' domina de
    forma aplastante, el modelo tiene pocos ejemplos reales de los que
    aprender long/short."""
    strategy, metrics = trained_strategy
    assert "class_balance" in metrics
    assert "class_balance_pct" in metrics
    assert "flat" in metrics["class_balance"]
    # Los porcentajes de las clases presentes deben sumar ~100%.
    assert sum(metrics["class_balance_pct"].values()) == pytest.approx(100.0, abs=0.5)


def test_training_reports_naive_baseline_comparison(trained_strategy):
    """Test de regresión: el accuracy crudo es engañoso con clases
    desbalanceadas (un modelo que siempre predice la clase mayoritaria ya
    acierta ese % sin haber aprendido nada). Las métricas deben incluir
    explícitamente la comparación contra ese baseline trivial."""
    strategy, metrics = trained_strategy
    assert "naive_baseline_accuracy" in metrics
    assert "accuracy_vs_naive_baseline" in metrics
    assert 0.0 <= metrics["naive_baseline_accuracy"] <= 1.0
    # La diferencia debe ser consistente con accuracy - baseline.
    expected_diff = round(metrics["validation_accuracy"] - metrics["naive_baseline_accuracy"], 4)
    assert metrics["accuracy_vs_naive_baseline"] == pytest.approx(expected_diff, abs=1e-3)


def test_training_reports_per_class_precision_recall(trained_strategy):
    """Precision/recall por clase deben estar presentes para las 3 clases
    (flat/long/short) y en rango [0,1] -- mucho más informativos que el
    accuracy global para saber si el modelo identifica oportunidades reales
    de long/short o solo predice la clase mayoritaria."""
    strategy, metrics = trained_strategy
    assert "per_class_metrics" in metrics
    for class_name in ("flat", "long", "short"):
        assert class_name in metrics["per_class_metrics"]
        class_metrics = metrics["per_class_metrics"][class_name]
        assert 0.0 <= class_metrics["precision"] <= 1.0
        assert 0.0 <= class_metrics["recall"] <= 1.0
        assert 0.0 <= class_metrics["f1"] <= 1.0


def test_training_saves_model_to_disk(trained_strategy):
    strategy, _ = trained_strategy
    assert strategy.model_path.exists()


def test_trained_model_generates_valid_signal(trained_strategy, sample_multi_tf_data):
    strategy, _ = trained_strategy
    df_1m, df_5m, df_15m = sample_multi_tf_data
    features_df = strategy.prepare_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})
    signal = strategy.generate_signal(features_df)

    assert signal.direction in (SignalDirection.LONG, SignalDirection.SHORT, SignalDirection.FLAT)
    assert 0.0 <= signal.confidence <= 1.0


def test_untrained_model_returns_flat_signal(sample_multi_tf_data, tmp_path):
    """Sin modelo entrenado (archivo inexistente), debe fallar de forma segura
    a FLAT en vez de lanzar una excepción -- importante para que el bot no se
    caiga si alguien activa `ai_lightgbm` antes de entrenar el modelo."""
    df_1m, df_5m, df_15m = sample_multi_tf_data
    strategy = AiLightGbmStrategy(model_path=tmp_path / "no_existe.txt")
    features_df = strategy.prepare_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})
    signal = strategy.generate_signal(features_df)

    assert signal.direction == SignalDirection.FLAT
    assert signal.confidence == 0.0


def test_loading_saved_model_reproduces_predictions(trained_strategy, sample_multi_tf_data):
    """Verifica que un modelo guardado y luego recargado desde disco produce
    la misma señal que la instancia original -- valida el ciclo completo de
    persistencia (importante porque el bot en vivo carga modelos ya entrenados
    en sesiones anteriores, no los reentrena en cada arranque)."""
    strategy, _ = trained_strategy
    df_1m, df_5m, df_15m = sample_multi_tf_data
    features_df = strategy.prepare_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})
    original_signal = strategy.generate_signal(features_df)

    reloaded_strategy = AiLightGbmStrategy(model_path=strategy.model_path)
    reloaded_signal = reloaded_strategy.generate_signal(features_df)

    assert reloaded_signal.direction == original_signal.direction
    assert reloaded_signal.confidence == pytest.approx(original_signal.confidence, abs=1e-6)


def test_generate_signals_batch_matches_row_by_row(trained_strategy, sample_multi_tf_data):
    """La versión vectorizada de `generate_signals_batch` debe producir
    exactamente la misma señal que llamar `generate_signal` fila por fila
    (que es lo que hace el backtest de forma implícita) -- si no coinciden,
    el backtest y la ejecución en vivo divergirían silenciosamente."""
    strategy, _ = trained_strategy
    df_1m, df_5m, df_15m = sample_multi_tf_data
    features_df = strategy.prepare_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})
    batch_result = strategy.generate_signals_batch(features_df)

    # Comparamos unas cuantas filas al azar, ya avanzada la ventana de warmup.
    for i in [3200, 3800, 4500, 5500]:
        window = features_df.iloc[: i + 1]
        single_signal = strategy.generate_signal(window)
        assert batch_result["signal_direction"].iloc[i] == single_signal.direction.value
        assert batch_result["signal_confidence"].iloc[i] == pytest.approx(single_signal.confidence, abs=1e-4)


def test_diagnose_reports_warmup_issue_on_short_period(trained_strategy, sample_multi_tf_data):
    """Con muy pocas velas (menos que el warmup necesario), `diagnose` debe
    reportar explícitamente el problema de calentamiento en vez de fallar
    silenciosamente o confundirse con "el modelo no tiene confianza"."""
    strategy, _ = trained_strategy
    df_1m, df_5m, df_15m = sample_multi_tf_data
    tiny_df = df_1m.iloc[:20]  # muy por debajo del warmup necesario
    features_df = strategy.prepare_features(tiny_df, context_candles={"5m": df_5m, "15m": df_15m})
    diagnosis = strategy.diagnose(features_df)

    assert diagnosis["valid_rows"] == 0
    assert diagnosis["invalid_rows_warmup"] == 20
    assert "warmup" in diagnosis["note"].lower() or "corto" in diagnosis["note"].lower()


def test_diagnose_reports_confidence_distribution_with_enough_data(trained_strategy, sample_multi_tf_data):
    strategy, _ = trained_strategy
    df_1m, df_5m, df_15m = sample_multi_tf_data
    features_df = strategy.prepare_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})
    diagnosis = strategy.diagnose(features_df)

    assert diagnosis["valid_rows"] > 0
    assert "predicted_class_counts" in diagnosis
    assert "rows_that_would_trade" in diagnosis
    assert 0 <= diagnosis["rows_that_would_trade"] <= diagnosis["valid_rows"]


def test_multi_timeframe_features_present_when_context_provided(sample_multi_tf_data):
    from core.strategy.features import MULTI_TIMEFRAME_FEATURE_COLUMNS, add_all_features

    df_1m, df_5m, df_15m = sample_multi_tf_data
    features_df = add_all_features(df_1m, context_candles={"5m": df_5m, "15m": df_15m})

    for col in MULTI_TIMEFRAME_FEATURE_COLUMNS:
        assert col in features_df.columns
    # Después del warmup, deben existir valores no-nulos (no todo NaN).
    assert features_df["tf15m_trend_bullish"].notna().sum() > 0
    assert features_df["tf5m_rsi"].notna().sum() > 0


def test_multi_timeframe_features_absent_context_yields_nan(sample_multi_tf_data):
    """Sin contexto, las columnas multi-timeframe deben existir pero en NaN
    -- así el modelo las trata como 'información insuficiente' de forma
    segura (ver el chequeo de NaN en `AiLightGbmStrategy.generate_signal`),
    en vez de lanzar un KeyError."""
    from core.strategy.features import add_all_features

    df_1m, _, _ = sample_multi_tf_data
    features_df = add_all_features(df_1m, context_candles=None)

    assert features_df["tf15m_trend_bullish"].isna().all()
    assert features_df["tf5m_rsi"].isna().all()
