from __future__ import annotations

from core.risk.risk_manager import RiskManager
from core.strategy.base import SignalDirection


def make_risk_manager(**overrides) -> RiskManager:
    defaults = dict(
        max_risk_per_trade_pct=1.0,
        max_daily_drawdown_pct=3.0,
        max_open_positions=3,
        default_leverage=3.0,
        stop_loss_atr_multiplier=1.5,
        take_profit_atr_multiplier=2.5,
    )
    defaults.update(overrides)
    return RiskManager(**defaults)


def test_flat_signal_is_rejected():
    rm = make_risk_manager()
    decision = rm.evaluate_signal(
        direction=SignalDirection.FLAT,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=10_000,
        open_positions_count=0,
    )
    assert decision.approved is False


def test_low_confidence_signal_is_rejected():
    rm = make_risk_manager()
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.1,
        entry_price=100,
        atr=1.0,
        current_equity=10_000,
        open_positions_count=0,
        min_confidence=0.55,
    )
    assert decision.approved is False


def test_valid_long_signal_is_approved_with_correct_sl_tp():
    rm = make_risk_manager()
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.8,
        entry_price=100,
        atr=2.0,
        current_equity=10_000,
        open_positions_count=0,
        min_confidence=0.55,
    )
    assert decision.approved is True
    assert decision.stop_loss_price == 100 - 2.0 * 1.5
    assert decision.take_profit_price == 100 + 2.0 * 2.5
    assert decision.quantity > 0


def test_valid_short_signal_has_inverted_sl_tp():
    rm = make_risk_manager()
    decision = rm.evaluate_signal(
        direction=SignalDirection.SHORT,
        confidence=0.8,
        entry_price=100,
        atr=2.0,
        current_equity=10_000,
        open_positions_count=0,
        min_confidence=0.55,
    )
    assert decision.approved is True
    assert decision.stop_loss_price == 100 + 2.0 * 1.5
    assert decision.take_profit_price == 100 - 2.0 * 2.5


def test_max_open_positions_blocks_new_trades():
    rm = make_risk_manager(max_open_positions=2)
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=10_000,
        open_positions_count=2,
    )
    assert decision.approved is False
    assert "posiciones abiertas" in decision.reason.lower()


def test_daily_drawdown_circuit_breaker_halts_trading():
    rm = make_risk_manager(max_daily_drawdown_pct=2.0)

    # Primera llamada establece el equity de referencia del día.
    decision_ok = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=10_000,
        open_positions_count=0,
    )
    assert decision_ok.approved is True

    # Simulamos una caída de equity por encima del umbral de drawdown diario.
    decision_halted = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=9_700,  # -3% >= max_daily_drawdown_pct=2.0%
        open_positions_count=0,
    )
    assert decision_halted.approved is False
    assert rm.is_trading_halted() is True


def test_position_sizing_respects_risk_percentage():
    rm = make_risk_manager(max_risk_per_trade_pct=1.0)
    equity = 10_000
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.8,
        entry_price=100,
        atr=2.0,
        current_equity=equity,
        open_positions_count=0,
    )
    risk_amount = equity * 0.01  # 1%
    stop_distance = 2.0 * 1.5
    expected_quantity = risk_amount / stop_distance
    assert abs(decision.quantity - expected_quantity) < 1e-6


def test_tiny_atr_does_not_produce_unbounded_position_size():
    """Test de regresión CRÍTICO: con un ATR muy chico (mercado tranquilo,
    común en velas de 1 minuto), la fórmula de sizing por riesgo fijo puede
    pedir una cantidad desproporcionada para mantener el mismo riesgo en
    dólares -- eso dispara un notional (precio × cantidad) enorme, y como las
    comisiones son proporcionales al notional (no al riesgo), pueden comerse
    por completo la ganancia esperada. El tamaño debe quedar acotado por
    `default_leverage × equity`, sin importar cuán chico sea el ATR."""
    rm = make_risk_manager(max_risk_per_trade_pct=0.5, default_leverage=3.0)
    equity = 10_000
    entry_price = 100

    # ATR extremadamente chico: sin tope, esto pediría una cantidad enorme.
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.8,
        entry_price=entry_price,
        atr=0.0001,  # ATR casi nulo
        current_equity=equity,
        open_positions_count=0,
    )

    assert decision.approved is True
    notional = entry_price * decision.quantity
    max_allowed_notional = equity * rm.default_leverage
    assert notional <= max_allowed_notional * 1.0001, (
        f"El notional ({notional:.2f}) supera el máximo permitido por leverage "
        f"({max_allowed_notional:.2f}) -- el tope de tamaño de posición no se está aplicando."
    )
    assert "leverage" in decision.reason.lower()


def test_normal_atr_position_sizing_is_not_capped():
    """Con un ATR normal (no extremo), el tope de leverage no debería activarse
    -- el sizing por riesgo debe seguir siendo el que determina la cantidad."""
    rm = make_risk_manager(max_risk_per_trade_pct=0.5, default_leverage=3.0)
    equity = 10_000
    decision = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.8,
        entry_price=100,
        atr=2.0,  # ATR razonable
        current_equity=equity,
        open_positions_count=0,
    )
    assert decision.approved is True
    assert decision.reason == "OK"  # no debería decir "limitado por leverage"
    notional = 100 * decision.quantity
    assert notional < equity * rm.default_leverage


def test_circuit_breaker_uses_simulated_time_not_wall_clock():
    """Test de regresión para un bug encontrado durante la calibración: el
    circuit breaker de drawdown diario debe basarse en el timestamp de la
    vela simulada (parámetro `current_time`) en backtesting, NO en la fecha
    real del sistema -- de lo contrario, una vez activado, se queda activado
    durante TODO el backtest (semanas/meses de datos), ya que el reloj real
    no avanza mientras el backtest corre en segundos."""
    import datetime as dt

    rm = make_risk_manager(max_daily_drawdown_pct=2.0)
    day_1 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    day_2 = dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)

    # Día 1: el equity cae más del umbral -> circuit breaker se activa.
    decision_day1 = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=10_000,
        open_positions_count=0,
        current_time=day_1,
    )
    assert decision_day1.approved is True  # equity de referencia recién fijado

    decision_day1_halted = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=9_700,  # -3% >= 2.0% umbral
        open_positions_count=0,
        current_time=day_1,
    )
    assert decision_day1_halted.approved is False
    assert rm.is_trading_halted() is True

    # Día 2 (simulado): el circuit breaker debe resetearse aunque el reloj
    # REAL del sistema siga siendo "hoy" -- lo único que debe importar es
    # el `current_time` simulado que se pasa explícitamente.
    decision_day2 = rm.evaluate_signal(
        direction=SignalDirection.LONG,
        confidence=0.9,
        entry_price=100,
        atr=1.0,
        current_equity=9_700,
        open_positions_count=0,
        current_time=day_2,
    )
    assert decision_day2.approved is True
    assert rm.is_trading_halted() is False
