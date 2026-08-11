"""
CLI de diagnóstico: explica POR QUÉ el modelo de IA genera (o no genera)
señales sobre un período dado -- separa "no hay suficiente historial para
calcular los indicadores" (warmup) de "el modelo predice con baja confianza"
(que puede ser un resultado legítimo, no un bug).

Uso:
    python -m core.strategy.diagnose_ai_model --symbol "BTC/USDT:USDT" --timeframe 15m --start-date 2026-07-28
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import typer
from loguru import logger

from core.backtest.engine import load_candles_df
from core.strategy.ai_model import AiLightGbmStrategy
from core.strategy.factory import model_path_for_symbol

app = typer.Typer(add_completion=False)


@app.command()
def main(
    symbol: str = typer.Option(..., help="Símbolo, p.ej. 'BTC/USDT:USDT'"),
    timeframe: str = typer.Option("1m", help="Timeframe primario"),
    start_date: str = typer.Option(None, "--start-date", help="Filtra velas desde esta fecha (YYYY-MM-DD)"),
    end_date: str = typer.Option(None, "--end-date", help="Filtra velas hasta esta fecha (YYYY-MM-DD)"),
    min_signal_confidence: float = typer.Option(0.40, help="Umbral de confianza configurado"),
):
    parsed_start = dt.datetime.fromisoformat(start_date).replace(tzinfo=dt.timezone.utc) if start_date else None
    parsed_end = dt.datetime.fromisoformat(end_date).replace(tzinfo=dt.timezone.utc) if end_date else None

    candles_df = load_candles_df(symbol, timeframe, start_date=parsed_start, end_date=parsed_end)
    logger.info(f"Cargadas {len(candles_df)} velas de {symbol}/{timeframe} para diagnóstico.")

    # Mismo contexto multi-timeframe (5m/15m) que se usó en el entrenamiento
    # -- sin esto, todas las filas saldrían inválidas por falta de esas
    # columnas, y el diagnóstico confundiría "falta contexto" con "warmup".
    context_candles: dict[str, "pd.DataFrame"] = {}
    for ctx_tf in ("5m", "15m"):
        try:
            context_candles[ctx_tf] = load_candles_df(symbol, ctx_tf, start_date=parsed_start, end_date=parsed_end)
        except ValueError:
            logger.warning(f"No hay velas de {ctx_tf} para {symbol} -- el diagnóstico correrá sin ese contexto.")

    model_path = model_path_for_symbol(symbol, timeframe)
    strategy = AiLightGbmStrategy(model_path=model_path, min_signal_confidence=min_signal_confidence)

    if strategy._model is None:
        logger.error(
            f"No se encontró un modelo entrenado en {model_path}. "
            f"Entrena primero con: python -m core.strategy.train_ai_model --symbol \"{symbol}\" --timeframe {timeframe}"
        )
        raise typer.Exit(1)

    features_df = strategy.prepare_features(candles_df, context_candles=context_candles)
    diagnosis = strategy.diagnose(features_df)

    logger.info("=== Diagnóstico del modelo de IA ===")
    for k, v in diagnosis.items():
        logger.info(f"  {k}: {v}")

    if diagnosis.get("invalid_rows_warmup", 0) > diagnosis.get("valid_rows", 1):
        logger.warning(
            "⚠️  La mayoría de las velas no tienen features completas (problema de warmup). "
            "El indicador más exigente necesita ~100 velas de historial ANTES del período "
            "evaluado. Si estás testeando un holdout corto, considera un holdout más largo, "
            "o revisa que haya suficientes velas antes de --start-date en la base de datos."
        )
    elif diagnosis.get("rows_that_would_trade", 0) == 0 and diagnosis.get("valid_rows", 0) > 0:
        logger.warning(
            "⚠️  El modelo tiene suficientes features válidas, pero NUNCA predice long/short "
            "con confianza suficiente en este período -- esto es un resultado legítimo (el "
            "modelo prefiere no operar antes que arriesgar con baja confianza), no "
            "necesariamente un bug. Revisa 'max_confidence_long'/'max_confidence_short': si "
            "están cerca de min_signal_confidence, bajar el umbral un poco podría generar "
            "algunas señales -- pero hazlo con cautela, ya que reduce el filtro de calidad."
        )


if __name__ == "__main__":
    app()
