"""
Motor de IA basado en ML (LightGBM) para generación de señales.

Este módulo implementa el mismo contrato `SignalGenerator` que la estrategia
baseline, así que es un reemplazo directo (drop-in) en el orquestador y el
backtester: cambia `strategy.name: baseline_ema_rsi` por `strategy.name: ai_lightgbm`
en `config.yaml` y todo el sistema empieza a usar el modelo entrenado.

Estado actual: esqueleto funcional con:
  - `prepare_features()` reutiliza los mismos indicadores técnicos.
  - `train()` entrena un clasificador LightGBM sobre un target de "¿subirá el
    precio más de X% en los próximos N minutos?" (clasificación 3 clases:
    long / short / flat).
  - `generate_signal()` / `predict_batch()` usan el modelo entrenado.

Falta (próxima fase): feature selection más avanzado, walk-forward retraining,
y validación de que el modelo supera al baseline en backtesting real antes de
promoverlo a producción.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.strategy.base import Signal, SignalDirection, SignalGenerator
from core.strategy.features import FEATURE_COLUMNS, add_all_features

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


class AiLightGbmStrategy(SignalGenerator):
    name = "ai_lightgbm"

    def __init__(
        self,
        model_path: str | Path = "data/models/lightgbm_signal.txt",
        lookahead_bars: int = 5,
        target_move_pct: float = 0.15,
        min_signal_confidence: float = 0.40,
    ):
        self.model_path = Path(model_path)
        self.lookahead_bars = lookahead_bars
        self.target_move_pct = target_move_pct
        self.min_signal_confidence = min_signal_confidence
        self._model: "lgb.Booster | None" = None

        if self.model_path.exists():
            self._load_model()

    # ------------------------------------------------------------------
    def prepare_features(
        self, candles_df: pd.DataFrame, context_candles: dict[str, pd.DataFrame] | None = None
    ) -> pd.DataFrame:
        # El modelo de IA usa el set completo de features: indicadores
        # técnicos + money flow (OBV/CMF/MFI/VWAP) + divergencias + smart
        # money concepts (BOS, barridos de liquidez, fair value gaps) + el
        # contexto multi-timeframe real (5m confirmación, 15m dirección de
        # tendencia) si se provee `context_candles`. Arquitectura: 15m marca
        # la dirección, 5m confirma el impulso, el timeframe primario (1m)
        # ejecuta el timing de entrada.
        return add_all_features(candles_df, context_candles=context_candles)

    def _build_labels(self, df: pd.DataFrame) -> pd.Series:
        """Etiqueta cada vela según el movimiento futuro (solo para entrenamiento).
        0 = flat, 1 = long, 2 = short."""
        future_return = (
            df["close"].shift(-self.lookahead_bars) - df["close"]
        ) / df["close"] * 100

        labels = pd.Series(0, index=df.index)  # flat por defecto
        labels[future_return > self.target_move_pct] = 1  # long
        labels[future_return < -self.target_move_pct] = 2  # short
        return labels

    def train(
        self,
        candles_df: pd.DataFrame,
        context_candles: dict[str, pd.DataFrame] | None = None,
        save: bool = True,
    ) -> dict:
        if lgb is None:
            raise ImportError("lightgbm no está instalado. Ejecuta: pip install lightgbm")

        features_df = self.prepare_features(candles_df, context_candles=context_candles)
        labels = self._build_labels(features_df)

        dataset = features_df.copy()
        dataset["label"] = labels
        dataset = dataset.dropna(subset=FEATURE_COLUMNS + ["label"])

        X = dataset[FEATURE_COLUMNS]
        y = dataset["label"]

        # Balance de clases ANTES del split -- si "flat" domina de forma
        # aplastante, el modelo tiene muy pocos ejemplos reales de long/short
        # de los que aprender, y tiende a quedarse "indeciso" (probabilidades
        # bajas y parejas) en vez de aprender un patrón fuerte. Esto es la
        # causa más común de un modelo que nunca alcanza el umbral de confianza.
        label_counts = y.value_counts().to_dict()
        label_names = {0: "flat", 1: "long", 2: "short"}
        class_balance = {label_names[k]: int(v) for k, v in label_counts.items()}
        class_balance_pct = {k: round(v / len(y) * 100, 2) for k, v in class_balance.items()}

        # Split temporal simple (80/20), NUNCA aleatorio en series temporales.
        split_idx = int(len(dataset) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "verbosity": -1,
            "learning_rate": 0.05,
            "num_leaves": 31,
        }

        self._model = lgb.train(
            params,
            train_data,
            num_boost_round=200,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=20), lgb.log_evaluation(period=0)],
        )

        if save:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model.save_model(str(self.model_path))

        val_pred = np.argmax(self._model.predict(X_val), axis=1)
        accuracy = float((val_pred == y_val.values).mean())

        # El accuracy crudo es engañoso con clases desbalanceadas: si "flat"
        # domina el set de validación, un modelo que SIEMPRE prediga "flat"
        # (sin aprender nada) ya acertaría ese % solo por casualidad. Comparar
        # contra ese baseline trivial es la única forma de saber si el modelo
        # realmente aprendió algo, o si el accuracy alto es un espejismo del
        # desbalance.
        val_label_counts = y_val.value_counts()
        naive_baseline_accuracy = float(val_label_counts.max() / len(y_val))
        accuracy_vs_naive_baseline = round(accuracy - naive_baseline_accuracy, 4)

        # Precision/recall POR CLASE: mucho más informativo que el accuracy
        # global para saber si el modelo identifica de verdad oportunidades
        # de long/short, o si simplemente predice "flat" casi siempre y
        # acierta por inercia estadística.
        per_class_metrics = {}
        for class_id, class_name in label_names.items():
            true_positives = int(((val_pred == class_id) & (y_val.values == class_id)).sum())
            predicted_positives = int((val_pred == class_id).sum())
            actual_positives = int((y_val.values == class_id).sum())

            precision = round(true_positives / predicted_positives, 4) if predicted_positives > 0 else 0.0
            recall = round(true_positives / actual_positives, 4) if actual_positives > 0 else 0.0
            f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0

            per_class_metrics[class_name] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "predicted_count": predicted_positives,
                "actual_count": actual_positives,
            }

        return {
            "validation_accuracy": round(accuracy, 4),
            "naive_baseline_accuracy": round(naive_baseline_accuracy, 4),
            "accuracy_vs_naive_baseline": accuracy_vs_naive_baseline,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "class_balance": class_balance,
            "class_balance_pct": class_balance_pct,
            "per_class_metrics": per_class_metrics,
        }

    def _load_model(self) -> None:
        if lgb is None:
            raise ImportError("lightgbm no está instalado. Ejecuta: pip install lightgbm")
        self._model = lgb.Booster(model_file=str(self.model_path))

    # ------------------------------------------------------------------
    def generate_signal(self, features_df: pd.DataFrame) -> Signal:
        if self._model is None:
            # Modelo aún no entrenado: no genera señales (falla de forma segura a FLAT).
            return Signal(direction=SignalDirection.FLAT, confidence=0.0, features={})

        last_row = features_df[FEATURE_COLUMNS].iloc[[-1]]
        if last_row.isna().any(axis=None):
            return Signal(direction=SignalDirection.FLAT, confidence=0.0, features={})

        probs = self._model.predict(last_row)[0]  # [p_flat, p_long, p_short]
        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])

        direction_map = {0: SignalDirection.FLAT, 1: SignalDirection.LONG, 2: SignalDirection.SHORT}
        direction = direction_map[pred_class]

        if direction != SignalDirection.FLAT and confidence < self.min_signal_confidence:
            direction = SignalDirection.FLAT

        return Signal(
            direction=direction,
            confidence=round(confidence, 4),
            features={"p_flat": float(probs[0]), "p_long": float(probs[1]), "p_short": float(probs[2])},
        )

    def generate_signals_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Versión vectorizada: predice sobre todas las filas válidas de una
        sola vez, en vez del loop fila-por-fila del `SignalGenerator` base
        (mucho más rápido para backtesting)."""
        df = features_df.copy()
        direction = pd.Series(SignalDirection.FLAT.value, index=df.index)
        confidence = pd.Series(0.0, index=df.index)

        if self._model is None:
            df["signal_direction"] = direction
            df["signal_confidence"] = confidence
            return df

        valid_mask = df[FEATURE_COLUMNS].notna().all(axis=1)
        if valid_mask.sum() == 0:
            df["signal_direction"] = direction
            df["signal_confidence"] = confidence
            return df

        X_valid = df.loc[valid_mask, FEATURE_COLUMNS]
        probs = self._model.predict(X_valid)  # shape (n_valid, 3): [p_flat, p_long, p_short]
        pred_class = np.argmax(probs, axis=1)
        pred_confidence = probs[np.arange(len(probs)), pred_class]

        direction_map = {0: SignalDirection.FLAT.value, 1: SignalDirection.LONG.value, 2: SignalDirection.SHORT.value}
        pred_direction = pd.Series(pred_class, index=X_valid.index).map(direction_map)

        below_threshold = (pred_direction != SignalDirection.FLAT.value) & (pred_confidence < self.min_signal_confidence)
        pred_direction[below_threshold] = SignalDirection.FLAT.value

        direction.loc[valid_mask] = pred_direction
        confidence.loc[valid_mask] = pred_confidence.round(4)

        df["signal_direction"] = direction
        df["signal_confidence"] = confidence
        return df

    def diagnose(self, features_df: pd.DataFrame) -> dict:
        """Diagnóstico para entender POR QUÉ el modelo genera (o no genera)
        señales: separa cuántas filas quedan inválidas por falta de warmup
        (features en NaN) de cuántas filas válidas el modelo simplemente
        predice con baja confianza (por debajo de `min_signal_confidence`)."""
        if self._model is None:
            return {"error": "Modelo no cargado (no se encontró el archivo de modelo entrenado)."}

        total_rows = len(features_df)
        valid_mask = features_df[FEATURE_COLUMNS].notna().all(axis=1)
        n_valid = int(valid_mask.sum())
        n_invalid_warmup = total_rows - n_valid

        if n_valid == 0:
            return {
                "total_rows": total_rows,
                "valid_rows": 0,
                "invalid_rows_warmup": n_invalid_warmup,
                "note": "Ninguna fila tiene todas las features calculadas -- el período "
                "es demasiado corto para el warmup de los indicadores (el más largo "
                "necesita ~100 velas). Prueba con un holdout más largo.",
            }

        X_valid = features_df.loc[valid_mask, FEATURE_COLUMNS]
        probs = self._model.predict(X_valid)
        pred_class = np.argmax(probs, axis=1)
        pred_confidence = probs[np.arange(len(probs)), pred_class]

        class_counts = pd.Series(pred_class).value_counts().to_dict()
        class_names = {0: "flat", 1: "long", 2: "short"}

        n_above_threshold = int(
            ((pred_class != 0) & (pred_confidence >= self.min_signal_confidence)).sum()
        )

        return {
            "total_rows": total_rows,
            "valid_rows": n_valid,
            "invalid_rows_warmup": n_invalid_warmup,
            "predicted_class_counts": {class_names[k]: int(v) for k, v in class_counts.items()},
            "avg_confidence_flat": round(float(probs[:, 0].mean()), 4),
            "avg_confidence_long": round(float(probs[:, 1].mean()), 4),
            "avg_confidence_short": round(float(probs[:, 2].mean()), 4),
            "max_confidence_long": round(float(probs[:, 1].max()), 4),
            "max_confidence_short": round(float(probs[:, 2].max()), 4),
            "min_signal_confidence_threshold": self.min_signal_confidence,
            "rows_that_would_trade": n_above_threshold,
        }
