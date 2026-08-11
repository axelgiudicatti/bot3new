"""
CLI para entrenar el modelo de IA (`AiLightGbmStrategy`) sobre datos históricos
ya descargados en la base de datos.

Uso:
    python -m core.strategy.train_ai_model --symbol "BTC/USDT:USDT" --timeframe 15m --end-date 2026-07-28

Cada símbolo entrena y guarda su PROPIO modelo (ver
`core/strategy/factory.py::model_path_for_symbol`) -- BTC, ETH y SOL no
comparten el mismo archivo, ya que su dinámica de mercado difiere.

⚠️ CRÍTICO -- evitar fuga de datos (data leakage): si entrenas con TODO el
histórico y luego corres el backtest sobre ese mismo período completo, el
modelo se está evaluando sobre datos que ya vio durante el entrenamiento --
los resultados van a verse artificialmente excelentes (profit factor >2,
Sharpe >20) sin que eso signifique nada sobre su capacidad predictiva real.
SIEMPRE usa `--end-date` para dejar un tramo final de tu histórico SIN TOCAR
durante el entrenamiento, y luego evalúa el backtest SOLO en ese tramo con
`--start-date` en `core.backtest.engine` (ver instrucciones al final).

Después de entrenar, para comparar contra el baseline en backtesting SOBRE EL
PERÍODO HOLDOUT (el único resultado que puedes confiar que es honesto):
    1. Cambia `strategy.name: ai_lightgbm` en config/config.yaml
    2. Corre: python -m core.backtest.engine --symbol "BTC/USDT:USDT" --timeframe 15m --start-date 2026-07-28
    3. Compara profit_factor/win_rate/total_return contra el baseline corrido
       en ESE MISMO tramo (--start-date 2026-07-28), no contra el período completo.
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
    timeframe: str = typer.Option("1m", help="Timeframe primario a usar para entrenar (debe tener datos en la BD)"),
    context_5m: bool = typer.Option(
        True, help="Incluir contexto de 5m (confirmación de momentum) -- requiere velas de 5m en la BD"
    ),
    context_15m: bool = typer.Option(
        True, help="Incluir contexto de 15m (dirección de tendencia) -- requiere velas de 15m en la BD"
    ),
    end_date: str = typer.Option(
        None,
        "--end-date",
        help="CRÍTICO para evitar data leakage: entrena SOLO con velas hasta esta fecha "
        "(YYYY-MM-DD), dejando el resto de tu histórico como holdout real para el backtest. "
        "Si no se especifica, se usa TODO el histórico disponible -- el backtest posterior "
        "sobre el mismo período completo NO será una evaluación honesta del modelo.",
    ),
    lookahead_bars: int = typer.Option(5, help="Barras hacia adelante para definir el target"),
    target_move_pct: float = typer.Option(0.15, help="% de movimiento mínimo para etiquetar long/short"),
    min_signal_confidence: float = typer.Option(0.40, help="Umbral de confianza para producir señales"),
):
    parsed_end_date = dt.datetime.fromisoformat(end_date).replace(tzinfo=dt.timezone.utc) if end_date else None

    if parsed_end_date is None:
        logger.warning(
            "No se especificó --end-date: se entrenará con TODO el histórico disponible. "
            "Si luego corres el backtest sobre este mismo período completo, el resultado "
            "tendrá fuga de datos (data leakage) y no será confiable. Usa --end-date para "
            "dejar un tramo holdout real."
        )

    candles_df = load_candles_df(symbol, timeframe, end_date=parsed_end_date)
    logger.info(
        f"Cargadas {len(candles_df)} velas de {symbol}/{timeframe} para entrenamiento"
        + (f" (hasta {end_date})" if end_date else " (histórico completo)")
    )

    # Arquitectura multi-timeframe: 15m marca la dirección de la tendencia,
    # 5m confirma el impulso -- ambos se cargan de la base de datos (deben
    # descargarse previamente con core.data.historical_loader) y se alinean
    # con el timeframe primario sin look-ahead bias (ver
    # core/strategy/features.py::add_multi_timeframe_context_features).
    context_candles: dict[str, pd.DataFrame] = {}
    if context_5m:
        try:
            context_candles["5m"] = load_candles_df(symbol, "5m", end_date=parsed_end_date)
            logger.info(f"Contexto 5m cargado: {len(context_candles['5m'])} velas.")
        except ValueError:
            logger.warning(
                f"No hay velas de 5m para {symbol} en la base de datos -- el modelo entrenará "
                f"SIN el contexto de confirmación de 5m. Descárgalas con: "
                f"python -m core.data.historical_loader download --symbol \"{symbol}\" --timeframe 5m --days 30"
            )
    if context_15m:
        try:
            context_candles["15m"] = load_candles_df(symbol, "15m", end_date=parsed_end_date)
            logger.info(f"Contexto 15m cargado: {len(context_candles['15m'])} velas.")
        except ValueError:
            logger.warning(
                f"No hay velas de 15m para {symbol} en la base de datos -- el modelo entrenará "
                f"SIN el contexto de dirección de 15m. Descárgalas con: "
                f"python -m core.data.historical_loader download --symbol \"{symbol}\" --timeframe 15m --days 30"
            )

    if len(candles_df) < 500:
        logger.warning(
            f"Solo hay {len(candles_df)} velas disponibles -- el modelo puede quedar "
            f"pobremente entrenado con tan pocos datos. Considera descargar más histórico."
        )

    model_path = model_path_for_symbol(symbol, timeframe)
    strategy = AiLightGbmStrategy(
        model_path=model_path,
        lookahead_bars=lookahead_bars,
        target_move_pct=target_move_pct,
        min_signal_confidence=min_signal_confidence,
    )

    metrics = strategy.train(candles_df, context_candles=context_candles, save=True)

    logger.success(f"Modelo entrenado y guardado en: {model_path}")
    logger.info("=== Métricas de entrenamiento (validación temporal 80/20 DENTRO del set de entrenamiento) ===")
    logger.info(f"  validation_accuracy: {metrics['validation_accuracy']}")
    logger.info(f"  naive_baseline_accuracy (predecir siempre la clase mayoritaria): {metrics['naive_baseline_accuracy']}")
    logger.info(f"  accuracy_vs_naive_baseline: {metrics['accuracy_vs_naive_baseline']:+.4f}")
    logger.info(f"  n_train: {metrics['n_train']}  |  n_val: {metrics['n_val']}")
    logger.info(f"  class_balance: {metrics['class_balance']}")
    logger.info(f"  class_balance_pct: {metrics['class_balance_pct']}")
    logger.info("  Métricas por clase (precision/recall/f1):")
    for class_name, class_metrics in metrics["per_class_metrics"].items():
        logger.info(f"    {class_name}: {class_metrics}")

    if metrics["accuracy_vs_naive_baseline"] <= 0:
        logger.error(
            f"🚨 El modelo NO supera (o empata con) la estrategia trivial de predecir siempre "
            f"la clase mayoritaria (accuracy_vs_naive_baseline = {metrics['accuracy_vs_naive_baseline']:+.4f}). "
            f"Esto es una señal fuerte de que el modelo NO está aprendiendo un patrón real -- "
            f"antes de correr el backtest, considera: revisar `recall` de 'long'/'short' en las "
            f"métricas por clase (si son ~0, el modelo casi nunca predice esas clases), simplificar "
            f"el modelo (menos features, más regularización), o que el objetivo de predicción sea "
            f"demasiado difícil a este timeframe."
        )
    elif metrics["accuracy_vs_naive_baseline"] < 0.02:
        logger.warning(
            f"⚠️  El modelo supera al baseline trivial por muy poco "
            f"({metrics['accuracy_vs_naive_baseline']:+.4f}) -- revisa el recall de long/short antes "
            f"de asumir que aprendió algo útil; podría estar dentro del margen de ruido."
        )

    flat_pct = metrics.get("class_balance_pct", {}).get("flat", 0)
    if flat_pct >= 85:
        logger.warning(
            f"⚠️  Desbalance de clases severo: {flat_pct}% de las velas quedaron etiquetadas "
            f"como 'flat' (movimiento menor a target_move_pct={target_move_pct}%). El modelo "
            f"tiene muy pocos ejemplos reales de long/short de los que aprender, lo cual suele "
            f"producir un modelo 'indeciso' que nunca alcanza el umbral de confianza. Prueba "
            f"bajando --target-move-pct (ej. 0.08 o 0.05) para tener más ejemplos balanceados, "
            f"y reentrena."
        )

    logger.info(
        "Nota: esta 'validation_accuracy' es solo una señal preliminar sobre datos que el "
        "modelo igual vio de forma indirecta (viven en el mismo período de entrenamiento). "
        "La única evaluación honesta es el backtest sobre el período HOLDOUT (posterior a "
        "--end-date), nunca sobre el período usado para entrenar."
    )
    holdout_hint = f'--start-date {end_date}' if end_date else '<sin end_date, no hay holdout real>'
    logger.info(
        f"Siguiente paso: cambia 'strategy.name' a 'ai_lightgbm' en config.yaml, luego corre "
        f"el backtest SOLO sobre el holdout: python -m core.backtest.engine --symbol \"{symbol}\" "
        f"--timeframe {timeframe} {holdout_hint}"
    )


if __name__ == "__main__":
    app()
