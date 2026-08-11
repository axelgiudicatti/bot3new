"""
Interfaz abstracta para el motor de IA / generación de señales.

Igual que con `ExecutionEngine`, aquí definimos el contrato que cualquier
estrategia (basada en reglas, ML clásico, o deep learning) debe cumplir.
Esto permite evolucionar de una estrategia baseline simple a un modelo LSTM/
Transformer sin tocar el orquestador, el risk manager ni el backtester.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import pandas as pd


class SignalDirection(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass
class Signal:
    direction: SignalDirection
    confidence: float  # 0.0 - 1.0
    features: dict


class SignalGenerator(ABC):
    """Contrato para cualquier estrategia/motor de IA generador de señales."""

    name: str = "base"

    @abstractmethod
    def prepare_features(
        self, candles_df: pd.DataFrame, context_candles: dict[str, pd.DataFrame] | None = None
    ) -> pd.DataFrame:
        """Recibe un DataFrame OHLCV (timeframe primario) y devuelve un
        DataFrame con features añadidos.

        `context_candles` es un diccionario opcional {timeframe: DataFrame}
        con velas de timeframes SUPERIORES (ej. {"15m": df_15m}), usado por
        estrategias que implementan filtros de tendencia macro reales en vez
        de aproximarla con un EMA largo sobre el timeframe primario. Las
        estrategias que no lo necesiten pueden ignorarlo (default None)."""
        raise NotImplementedError

    @abstractmethod
    def generate_signal(self, features_df: pd.DataFrame) -> Signal:
        """Recibe el DataFrame de features (ya calculado) y devuelve la señal
        correspondiente a la ÚLTIMA fila (vela más reciente)."""
        raise NotImplementedError

    def generate_signals_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Versión vectorizada para backtesting: genera una señal por cada fila.
        La implementación por defecto es ingenua (loop); las estrategias pueden
        sobrescribir esto con una versión vectorizada más rápida."""
        directions = []
        confidences = []
        for i in range(len(features_df)):
            row_window = features_df.iloc[: i + 1]
            if len(row_window) < 2:
                directions.append(SignalDirection.FLAT.value)
                confidences.append(0.0)
                continue
            signal = self.generate_signal(row_window)
            directions.append(signal.direction.value)
            confidences.append(signal.confidence)

        out = features_df.copy()
        out["signal_direction"] = directions
        out["signal_confidence"] = confidences
        return out
