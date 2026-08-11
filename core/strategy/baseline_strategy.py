"""
Estrategia baseline basada en reglas técnicas: cruce de EMAs + filtro RSI +
confirmación de momentum normalizado por volatilidad (ATR) + filtro de
tendencia de fondo. No es "IA" todavía, pero:

  1. Implementa el mismo contrato `SignalGenerator` que usará el motor de IA,
     así que sirve para validar TODO el pipeline (datos -> features -> señal ->
     riesgo -> ejecución -> backtest) de punta a punta desde el día 1.
  2. Es un baseline honesto contra el que comparar el modelo de ML más adelante
     (si el modelo de IA no le gana a este baseline simple, no aporta valor).

Notas de diseño encontradas durante la calibración con datos reales:

  a) La separación entre EMA rápida/lenta (`ema_diff_pct`) es, por definición,
     casi cero en el mismo bar en que ocurre el cruce -- así que usarla como
     medida de "fuerza de la señal" en ese instante subestima sistemáticamente
     la confianza. En su lugar, medimos el MOMENTUM reciente del precio
     (retorno de los últimos N bars) normalizado por el ATR% actual.

  b) Sin ningún filtro de tendencia de fondo, un cruce de EMA rápido puede
     disparar señales EN CONTRA de la tendencia dominante del mercado (ej.
     longs durante una tendencia bajista fuerte), lo que en backtesting real
     mostró una asimetría marcada: win rate de longs muy por debajo del de
     shorts durante un tramo bajista. Se añadió `ema_trend` (EMA de periodo
     largo, por defecto 100) como filtro de régimen: solo se toman longs si
     el precio está por encima de esa tendencia, y shorts si está por debajo.
"""
from __future__ import annotations

import pandas as pd

from core.strategy.base import Signal, SignalDirection, SignalGenerator
from core.strategy.features import add_context_trend_feature, add_technical_features


class BaselineEmaRsiStrategy(SignalGenerator):
    name = "baseline_ema_rsi"

    def __init__(
        self,
        ema_fast: int = 9,
        ema_slow: int = 21,
        rsi_period: int = 14,
        rsi_overbought: float = 70,
        rsi_oversold: float = 30,
        atr_period: int = 14,
        momentum_lookback: int = 5,
        trend_ema_period: int = 100,
        require_trend_alignment: bool = True,
        trend_context_timeframe: str | None = "15m",
        trend_context_ema_period: int = 50,
        min_signal_confidence: float = 0.40,
    ):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.atr_period = atr_period
        # Número de barras usadas para medir el momentum reciente (return_N),
        # que luego se normaliza por el ATR% actual para obtener una medida
        # de "fuerza del movimiento" independiente del régimen de volatilidad.
        self.momentum_lookback = momentum_lookback
        # EMA de tendencia de fondo (fallback, sobre el mismo timeframe
        # primario) y si se exige que la dirección de la señal esté alineada
        # con ella. Se usa solo si NO hay contexto real de timeframe superior
        # disponible (ver `trend_context_timeframe`).
        self.trend_ema_period = trend_ema_period
        self.require_trend_alignment = require_trend_alignment
        # Si se provee `context_candles` con este timeframe (ej. "15m") en
        # `prepare_features`, se usa un EMA calculado sobre ESE timeframe real
        # como filtro de tendencia macro, en vez del EMA largo aproximado
        # sobre el timeframe primario -- mucho más fiel a la tendencia real.
        self.trend_context_timeframe = trend_context_timeframe
        self.trend_context_ema_period = trend_context_ema_period
        self.min_signal_confidence = min_signal_confidence

    def prepare_features(
        self, candles_df: pd.DataFrame, context_candles: dict[str, pd.DataFrame] | None = None
    ) -> pd.DataFrame:
        out = add_technical_features(
            candles_df,
            ema_fast=self.ema_fast,
            ema_slow=self.ema_slow,
            rsi_period=self.rsi_period,
            atr_period=self.atr_period,
            trend_ema_period=self.trend_ema_period,
        )

        # Si hay contexto real de timeframe superior disponible, lo usamos en
        # vez (o además) del EMA largo aproximado sobre el timeframe primario.
        self._using_context_trend = False
        if (
            context_candles
            and self.trend_context_timeframe
            and self.trend_context_timeframe in context_candles
            and not context_candles[self.trend_context_timeframe].empty
        ):
            out = add_context_trend_feature(
                out,
                context_candles[self.trend_context_timeframe],
                trend_ema_period=self.trend_context_ema_period,
                column_name="ema_trend_context",
            )
            self._using_context_trend = True

        return out

    def _trend_column(self, df_or_row) -> str:
        """Devuelve qué columna usar como filtro de tendencia: la de contexto
        real (timeframe superior) si está disponible, o el EMA largo local
        como fallback."""
        has_context_col = (
            "ema_trend_context" in (df_or_row.index if hasattr(df_or_row, "index") else df_or_row.columns)
        )
        return "ema_trend_context" if has_context_col else "ema_trend"

    def _momentum_column(self) -> str:
        # `add_technical_features` ya calcula return_1 y return_5 por defecto;
        # si momentum_lookback no es 5, reutilizamos return_5 como aproximación
        # razonable en vez de recalcular una columna nueva.
        return "return_5" if self.momentum_lookback == 5 else "return_1"

    def generate_signal(self, features_df: pd.DataFrame) -> Signal:
        if len(features_df) < max(self.ema_slow, self.rsi_period, self.trend_ema_period) + 2:
            return Signal(direction=SignalDirection.FLAT, confidence=0.0, features={})

        last = features_df.iloc[-1]
        prev = features_df.iloc[-2]

        if pd.isna(last["ema_fast"]) or pd.isna(last["ema_slow"]) or pd.isna(last["rsi"]):
            return Signal(direction=SignalDirection.FLAT, confidence=0.0, features={})

        bullish_cross = prev["ema_fast"] <= prev["ema_slow"] and last["ema_fast"] > last["ema_slow"]
        bearish_cross = prev["ema_fast"] >= prev["ema_slow"] and last["ema_fast"] < last["ema_slow"]

        # Filtro de tendencia de fondo: usa el contexto real de timeframe
        # superior si está disponible (columna `ema_trend_context`), o el EMA
        # largo local como fallback (`ema_trend`).
        trend_col = self._trend_column(last)
        trend_ok_long = True
        trend_ok_short = True
        if self.require_trend_alignment and pd.notna(last.get(trend_col)):
            trend_ok_long = last["close"] > last[trend_col]
            trend_ok_short = last["close"] < last[trend_col]

        momentum_col = self._momentum_column()
        atr_pct = last["atr_pct"] if pd.notna(last["atr_pct"]) and last["atr_pct"] > 0 else None
        momentum_raw = last[momentum_col] if pd.notna(last[momentum_col]) else 0.0

        # Fuerza del movimiento = |retorno reciente en %| / ATR% actual, capada a 1.0.
        if atr_pct:
            momentum_strength = min(abs(momentum_raw * 100) / atr_pct, 1.0)
        else:
            momentum_strength = 0.0

        direction = SignalDirection.FLAT
        confidence = 0.0

        if bullish_cross and last["rsi"] < self.rsi_overbought and trend_ok_long:
            direction = SignalDirection.LONG
            rsi_margin = max(0.0, (self.rsi_overbought - last["rsi"]) / self.rsi_overbought)
            confidence = 0.65 * momentum_strength + 0.35 * rsi_margin

        elif bearish_cross and last["rsi"] > self.rsi_oversold and trend_ok_short:
            direction = SignalDirection.SHORT
            rsi_margin = max(0.0, (last["rsi"] - self.rsi_oversold) / (100 - self.rsi_oversold))
            confidence = 0.65 * momentum_strength + 0.35 * rsi_margin

        if confidence < self.min_signal_confidence:
            direction = SignalDirection.FLAT

        return Signal(
            direction=direction,
            confidence=round(float(confidence), 4),
            features={
                "ema_fast": float(last["ema_fast"]),
                "ema_slow": float(last["ema_slow"]),
                "ema_trend": float(last[trend_col]) if pd.notna(last.get(trend_col)) else None,
                "trend_source": "context_15m" if getattr(self, "_using_context_trend", False) else "local_ema",
                "rsi": float(last["rsi"]),
                "atr_pct": float(atr_pct) if atr_pct else None,
                "momentum_strength": round(float(momentum_strength), 4),
            },
        )

    def generate_signals_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Versión vectorizada (mucho más rápida para backtesting)."""
        df = features_df.copy()
        momentum_col = self._momentum_column()

        bullish_cross = (df["ema_fast"].shift(1) <= df["ema_slow"].shift(1)) & (
            df["ema_fast"] > df["ema_slow"]
        )
        bearish_cross = (df["ema_fast"].shift(1) >= df["ema_slow"].shift(1)) & (
            df["ema_fast"] < df["ema_slow"]
        )

        trend_col = self._trend_column(df)
        if self.require_trend_alignment and trend_col in df.columns:
            trend_ok_long = (df["close"] > df[trend_col]).fillna(True)
            trend_ok_short = (df["close"] < df[trend_col]).fillna(True)
        else:
            trend_ok_long = pd.Series(True, index=df.index)
            trend_ok_short = pd.Series(True, index=df.index)

        safe_atr_pct = df["atr_pct"].replace(0, pd.NA)
        momentum_strength = ((df[momentum_col] * 100).abs() / safe_atr_pct).clip(upper=1.0).fillna(0.0)

        rsi_margin_long = ((self.rsi_overbought - df["rsi"]) / self.rsi_overbought).clip(lower=0)
        rsi_margin_short = ((df["rsi"] - self.rsi_oversold) / (100 - self.rsi_oversold)).clip(lower=0)

        long_confidence = 0.65 * momentum_strength + 0.35 * rsi_margin_long
        short_confidence = 0.65 * momentum_strength + 0.35 * rsi_margin_short

        direction = pd.Series(SignalDirection.FLAT.value, index=df.index)
        confidence = pd.Series(0.0, index=df.index)

        long_mask = (
            bullish_cross
            & (df["rsi"] < self.rsi_overbought)
            & trend_ok_long
            & (long_confidence >= self.min_signal_confidence)
        )
        short_mask = (
            bearish_cross
            & (df["rsi"] > self.rsi_oversold)
            & trend_ok_short
            & (short_confidence >= self.min_signal_confidence)
        )

        direction[long_mask] = SignalDirection.LONG.value
        confidence[long_mask] = long_confidence[long_mask]
        direction[short_mask] = SignalDirection.SHORT.value
        confidence[short_mask] = short_confidence[short_mask]

        df["signal_direction"] = direction
        df["signal_confidence"] = confidence.round(4)
        return df
