"""
Gestión avanzada de riesgo. Este módulo es el "guardián" del sistema: ninguna
señal de la estrategia se convierte en orden sin pasar primero por aquí.

Responsabilidades:
  - Position sizing basado en % de riesgo del equity y distancia al stop loss.
  - Cálculo de stop loss / take profit dinámicos basados en ATR (volatilidad).
  - Límite de posiciones abiertas simultáneas.
  - Circuit breaker de drawdown diario: si se supera, el bot deja de abrir
    posiciones nuevas hasta el siguiente día.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from loguru import logger

from core.strategy.base import SignalDirection


@dataclass
class RiskDecision:
    approved: bool
    reason: str
    quantity: float = 0.0
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    leverage: float = 1.0


@dataclass
class TradeRiskParams:
    entry_price: float
    atr: float
    direction: SignalDirection


class RiskManager:
    def __init__(
        self,
        max_risk_per_trade_pct: float = 0.5,
        max_daily_drawdown_pct: float = 3.0,
        max_open_positions: int = 3,
        default_leverage: float = 3.0,
        stop_loss_atr_multiplier: float = 1.5,
        take_profit_atr_multiplier: float = 2.5,
    ):
        self.max_risk_per_trade_pct = max_risk_per_trade_pct
        self.max_daily_drawdown_pct = max_daily_drawdown_pct
        self.max_open_positions = max_open_positions
        self.default_leverage = default_leverage
        self.stop_loss_atr_multiplier = stop_loss_atr_multiplier
        self.take_profit_atr_multiplier = take_profit_atr_multiplier

        # Estado interno para el circuit breaker diario.
        self._day_start_equity: float | None = None
        self._current_day: dt.date | None = None
        self._trading_halted: bool = False

    # ------------------------------------------------------------------
    def _refresh_daily_tracking(self, current_equity: float, current_time: dt.datetime | None = None) -> None:
        today = (current_time or dt.datetime.now(dt.timezone.utc)).date()
        if self._current_day != today:
            self._current_day = today
            self._day_start_equity = current_equity
            self._trading_halted = False
            logger.info(f"Nuevo día de trading iniciado ({today}). Equity de referencia: {current_equity:.2f} USD")

    def _check_circuit_breaker(self, current_equity: float) -> bool:
        """Devuelve True si el trading debe detenerse por drawdown diario excesivo."""
        if self._day_start_equity is None or self._day_start_equity <= 0:
            return False

        drawdown_pct = (self._day_start_equity - current_equity) / self._day_start_equity * 100
        if drawdown_pct >= self.max_daily_drawdown_pct and not self._trading_halted:
            self._trading_halted = True
            logger.critical(
                f"🛑 CIRCUIT BREAKER activado: drawdown diario de {drawdown_pct:.2f}% "
                f">= límite de {self.max_daily_drawdown_pct}%. Trading pausado hasta mañana."
            )
        return self._trading_halted

    # ------------------------------------------------------------------
    def evaluate_signal(
        self,
        direction: SignalDirection,
        confidence: float,
        entry_price: float,
        atr: float,
        current_equity: float,
        open_positions_count: int,
        min_confidence: float = 0.55,
        current_time: dt.datetime | None = None,
    ) -> RiskDecision:
        """Punto de entrada principal: decide si una señal se convierte en orden,
        y con qué tamaño/SL/TP.

        `current_time` debe pasarse explícitamente en backtesting (el timestamp
        de la vela simulada), para que el circuit breaker de drawdown diario
        avance correctamente "día a día" dentro de la simulación en vez de
        quedarse anclado al día real del sistema (que no avanza durante un
        backtest, ya que este corre en segundos sobre datos de semanas/meses)."""

        self._refresh_daily_tracking(current_equity, current_time=current_time)

        if direction == SignalDirection.FLAT:
            return RiskDecision(approved=False, reason="Señal FLAT, no hay dirección de trade.")

        if confidence < min_confidence:
            return RiskDecision(
                approved=False,
                reason=f"Confianza {confidence:.2f} por debajo del mínimo {min_confidence:.2f}.",
            )

        if self._check_circuit_breaker(current_equity):
            return RiskDecision(
                approved=False,
                reason="Circuit breaker de drawdown diario activo. No se abren nuevas posiciones.",
            )

        if open_positions_count >= self.max_open_positions:
            return RiskDecision(
                approved=False,
                reason=f"Máximo de posiciones abiertas alcanzado ({self.max_open_positions}).",
            )

        if atr <= 0 or entry_price <= 0:
            return RiskDecision(approved=False, reason="ATR o precio de entrada inválidos.")

        # --- Cálculo de stop loss / take profit dinámicos basados en ATR ---
        stop_distance = atr * self.stop_loss_atr_multiplier
        take_profit_distance = atr * self.take_profit_atr_multiplier

        if direction == SignalDirection.LONG:
            stop_loss_price = entry_price - stop_distance
            take_profit_price = entry_price + take_profit_distance
        else:  # SHORT
            stop_loss_price = entry_price + stop_distance
            take_profit_price = entry_price - take_profit_distance

        # --- Position sizing: arriesgar solo max_risk_per_trade_pct del equity ---
        risk_amount_usd = current_equity * (self.max_risk_per_trade_pct / 100)
        risk_per_unit = abs(entry_price - stop_loss_price)
        if risk_per_unit <= 0:
            return RiskDecision(approved=False, reason="Distancia de stop loss inválida (0).")

        quantity = risk_amount_usd / risk_per_unit

        # --- Tope de notional/leverage (CRÍTICO) ---
        # Cuando el ATR es muy chico (mercado tranquilo, común en velas de 1
        # minuto), la fórmula de arriba puede pedir una cantidad enorme para
        # mantener el mismo riesgo nominal en dólares -- eso dispara un
        # notional (precio × cantidad) desproporcionado. Las comisiones son
        # proporcionales al NOTIONAL, no al riesgo, así que sin este tope, en
        # momentos de baja volatilidad las comisiones pueden comerse (o
        # superar) por completo la ganancia esperada del trade, e incluso
        # hacer que el retorno total del backtest no cuadre con la suma de
        # PnL de los trades individuales (las comisiones de entrada se
        # descuentan del equity pero no se reflejan en `trade.pnl_usd`).
        # Se limita el notional a `equity actual × leverage por defecto`,
        # el mismo criterio que ya se usa para reportar el leverage nominal.
        max_notional = current_equity * self.default_leverage
        notional = entry_price * quantity
        capped_by_leverage = False
        if notional > max_notional:
            quantity = max_notional / entry_price
            capped_by_leverage = True

        return RiskDecision(
            approved=True,
            reason="OK" if not capped_by_leverage else "OK (tamaño limitado por leverage máximo, ATR muy chico)",
            quantity=round(quantity, 6),
            stop_loss_price=round(stop_loss_price, 6),
            take_profit_price=round(take_profit_price, 6),
            leverage=self.default_leverage,
        )

    def is_trading_halted(self) -> bool:
        return self._trading_halted
