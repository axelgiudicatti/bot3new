"""
Feature engineering compartido: indicadores técnicos usados tanto por la
estrategia baseline (basada en reglas) como por el futuro modelo de ML.
"""
from __future__ import annotations

import pandas as pd
import pandas_ta as ta


def add_technical_features(
    df: pd.DataFrame,
    ema_fast: int = 9,
    ema_slow: int = 21,
    rsi_period: int = 14,
    atr_period: int = 14,
    trend_ema_period: int = 100,
) -> pd.DataFrame:
    """Añade EMA rápida/lenta, RSI, ATR, MACD, un EMA de tendencia de fondo
    (`trend_ema_period`, más largo) y features de volatilidad/retorno.

    Espera un DataFrame con columnas: open, high, low, close, volume.
    """
    out = df.copy()

    out["ema_fast"] = ta.ema(out["close"], length=ema_fast)
    out["ema_slow"] = ta.ema(out["close"], length=ema_slow)
    out["ema_diff_pct"] = (out["ema_fast"] - out["ema_slow"]) / out["ema_slow"] * 100

    # EMA de tendencia de fondo: se usa como filtro de régimen para no operar
    # cruces de EMA rápidos en contra de la tendencia dominante del mercado.
    out["ema_trend"] = ta.ema(out["close"], length=trend_ema_period)

    out["rsi"] = ta.rsi(out["close"], length=rsi_period)

    atr = ta.atr(out["high"], out["low"], out["close"], length=atr_period)
    out["atr"] = atr
    out["atr_pct"] = out["atr"] / out["close"] * 100

    macd = ta.macd(out["close"])
    if macd is not None:
        out = pd.concat([out, macd], axis=1)

    out["return_1"] = out["close"].pct_change(1)
    out["return_5"] = out["close"].pct_change(5)
    out["volatility_20"] = out["return_1"].rolling(20).std()
    out["volume_zscore_20"] = (
        (out["volume"] - out["volume"].rolling(20).mean()) / out["volume"].rolling(20).std()
    )

    return out


FEATURE_COLUMNS = [
    "ema_fast",
    "ema_slow",
    "ema_diff_pct",
    "ema_trend",
    "rsi",
    "atr",
    "atr_pct",
    "return_1",
    "return_5",
    "volatility_20",
    "volume_zscore_20",
    # Money flow (precio + volumen)
    "obv_slope",
    "cmf",
    "mfi",
    "vwap_deviation_pct",
    # Divergencias precio/RSI
    "bullish_divergence",
    "bearish_divergence",
    # Smart Money Concepts (proxy de price action, no son datos institucionales reales)
    "bos_bullish",
    "bos_bearish",
    "liquidity_sweep_high",
    "liquidity_sweep_low",
    "fvg_bullish",
    "fvg_bearish",
]


def add_money_flow_features(
    df: pd.DataFrame, mfi_period: int = 14, cmf_period: int = 20, vwap_period: int = 20
) -> pd.DataFrame:
    """Añade indicadores de "flujo de dinero" derivados de precio+volumen:

    - OBV (On-Balance Volume): acumula el volumen con signo según la dirección
      del precio -- una subida de OBV sugiere que el volumen está entrando
      en la dirección alcista (y viceversa). Se usa `obv_slope` (momentum del
      OBV) en vez del nivel absoluto, que no es comparable entre distintos
      períodos de histórico.
    - CMF (Chaikin Money Flow): presión compradora/vendedora ponderada por
      volumen dentro del rango de cada vela.
    - MFI (Money Flow Index): un "RSI ponderado por volumen".
    - Desviación del VWAP móvil: qué tan lejos está el precio de su "precio
      promedio ponderado por volumen" reciente -- una desviación grande puede
      señalar una zona de sobre-extensión.

    Nota: esto son proxies de actividad de mercado agregada a partir de
    precio y volumen público, NO datos reales de flujo institucional (eso
    requeriría un feed de order book histórico o servicios on-chain de
    terceros, fuera del alcance de la API pública de KuCoin).
    """
    out = df.copy()

    out["obv"] = ta.obv(out["close"], out["volume"])
    out["obv_slope"] = out["obv"] - out["obv"].shift(5)

    cmf = ta.cmf(out["high"], out["low"], out["close"], out["volume"], length=cmf_period)
    out["cmf"] = cmf

    mfi = ta.mfi(out["high"], out["low"], out["close"], out["volume"], length=mfi_period)
    out["mfi"] = mfi

    typical_price = (out["high"] + out["low"] + out["close"]) / 3
    rolling_vwap = (
        (typical_price * out["volume"]).rolling(vwap_period).sum()
        / out["volume"].rolling(vwap_period).sum()
    )
    out["vwap"] = rolling_vwap
    out["vwap_deviation_pct"] = (out["close"] - out["vwap"]) / out["vwap"] * 100

    return out


def add_divergence_features(df: pd.DataFrame, rsi_period: int = 14, lookback: int = 20) -> pd.DataFrame:
    """Detecta divergencias simples entre precio y RSI dentro de una ventana
    móvil: el precio hace un nuevo extremo del período (`lookback` velas) pero
    el RSI NO lo confirma -- una señal clásica de agotamiento de la tendencia.

    Nota de diseño: esta es una aproximación por "no confirmación en ventana
    móvil", no una comparación rigurosa punto-a-punto entre swings de precio y
    swings de RSI (que requeriría detección de picos con `scipy.signal`). Es
    intencionalmente simple para no añadir dependencias nuevas; funciona razo-
    nablemente bien como feature para que el modelo de ML aprenda su relevancia
    real, en vez de usarse como señal binaria definitiva por sí sola.
    """
    out = df.copy()
    if "rsi" not in out.columns:
        out["rsi"] = ta.rsi(out["close"], length=rsi_period)

    price_roll_max = out["close"].rolling(lookback).max()
    price_roll_min = out["close"].rolling(lookback).min()
    rsi_roll_max = out["rsi"].rolling(lookback).max()
    rsi_roll_min = out["rsi"].rolling(lookback).min()

    # Divergencia bajista: precio en máximo del período, pero RSI se queda corto.
    out["bearish_divergence"] = (
        (out["close"] >= price_roll_max) & (out["rsi"] < rsi_roll_max)
    ).astype(int)

    # Divergencia alcista: precio en mínimo del período, pero RSI se queda corto.
    out["bullish_divergence"] = (
        (out["close"] <= price_roll_min) & (out["rsi"] > rsi_roll_min)
    ).astype(int)

    return out


def add_smart_money_features(df: pd.DataFrame, swing_lookback: int = 5) -> pd.DataFrame:
    """Añade proxies de "Smart Money Concepts" (SMC/ICT) derivados puramente
    de price action -- swing highs/lows, Break of Structure, barridos de
    liquidez (stop hunts) y Fair Value Gaps.

    IMPORTANTE -- sin look-ahead bias: un swing high/low solo se puede
    confirmar `swing_lookback` velas DESPUÉS de que ocurre (se necesita ver
    que las velas siguientes no lo superaron). Por eso el valor crudo se
    desplaza (`shift`) esa cantidad de velas antes de usarse como "lo último
    conocido hasta este momento" -- igual que se hizo con el filtro de
    tendencia de contexto en `add_context_trend_feature`.
    """
    out = df.copy()
    window = swing_lookback * 2 + 1

    rolling_max = out["high"].rolling(window, center=True).max()
    rolling_min = out["low"].rolling(window, center=True).min()

    raw_swing_high = out["high"].where(out["high"] == rolling_max)
    raw_swing_low = out["low"].where(out["low"] == rolling_min)

    confirmed_swing_high = raw_swing_high.shift(swing_lookback)
    confirmed_swing_low = raw_swing_low.shift(swing_lookback)

    out["last_swing_high"] = confirmed_swing_high.ffill()
    out["last_swing_low"] = confirmed_swing_low.ffill()

    # Break of Structure (BOS): el cierre perfora el último swing confirmado
    # en la dirección correspondiente -- señal de continuación de tendencia.
    out["bos_bullish"] = (out["close"] > out["last_swing_high"]).astype(int)
    out["bos_bearish"] = (out["close"] < out["last_swing_low"]).astype(int)

    # Barrido de liquidez (stop hunt): la mecha perfora el swing, pero el
    # CIERRE vuelve dentro del rango -- interpretado como "cazar" stops antes
    # de revertir, un patrón asociado a actividad de grandes operadores.
    out["liquidity_sweep_high"] = (
        (out["high"] > out["last_swing_high"]) & (out["close"] < out["last_swing_high"])
    ).astype(int)
    out["liquidity_sweep_low"] = (
        (out["low"] < out["last_swing_low"]) & (out["close"] > out["last_swing_low"])
    ).astype(int)

    # Fair Value Gap (FVG): hueco de 3 velas sin solapamiento entre la vela 1
    # y la vela 3 -- zona de "imbalance" que el precio tiende a revisitar.
    out["fvg_bullish"] = (out["low"] > out["high"].shift(2)).astype(int)
    out["fvg_bearish"] = (out["high"] < out["low"].shift(2)).astype(int)

    return out


def _merge_context_columns(
    primary_df: pd.DataFrame, context_df: pd.DataFrame, columns: list[str], prefix: str
) -> pd.DataFrame:
    """Alinea columnas YA CALCULADAS de un DataFrame de contexto (timeframe
    superior) sobre el DataFrame primario, usando `merge_asof` hacia atrás --
    misma lógica anti-look-ahead que `add_context_trend_feature`: cada vela
    primaria solo puede usar el último valor YA CERRADO del contexto (nunca
    uno que en ese momento todavía no existía).

    IMPORTANTE: el renombrado con `prefix` ocurre ANTES del merge, no después
    -- si el DataFrame primario ya tiene una columna con el mismo nombre (ej.
    "rsi" calculado en 1m, y también pedimos "rsi" del contexto de 5m),
    `merge_asof` las renombraría automáticamente a "rsi_x"/"rsi_y" al
    detectar la colisión, dejando el prefijo deseado sin aplicar.
    """
    ctx = context_df[columns].copy().rename(columns={col: f"{prefix}{col}" for col in columns})
    ctx_idx_name = ctx.index.name if ctx.index.name else "index"
    ctx = ctx.reset_index().rename(columns={ctx_idx_name: "timestamp"}).sort_values("timestamp")

    primary_idx_name = primary_df.index.name if primary_df.index.name else "index"
    primary = primary_df.reset_index().rename(columns={primary_idx_name: "timestamp"}).sort_values("timestamp")

    merged = pd.merge_asof(primary, ctx, on="timestamp", direction="backward")
    return merged.set_index("timestamp")


MULTI_TIMEFRAME_FEATURE_COLUMNS = [
    # Confirmación de 5m: EMA50/200, RSI, pendiente de tendencia, extremos recientes
    "tf5m_ema50",
    "tf5m_ema200",
    "tf5m_rsi",
    "tf5m_trend_slope",
    "tf5m_recent_high",
    "tf5m_recent_low",
    "volume_rel_5m",
    # Dirección de 15m: tendencia (EMA50>EMA200), ADX, ATR, extremos recientes
    "tf15m_ema50",
    "tf15m_ema200",
    "tf15m_trend_bullish",
    "tf15m_adx",
    "tf15m_atr",
    "tf15m_recent_high",
    "tf15m_recent_low",
    "volume_rel_15m",
    "price_dist_to_ema200_15m_pct",
]

# FEATURE_COLUMNS (definida arriba con los indicadores base) se extiende aquí
# con las columnas multi-timeframe -- el orden de definición en el archivo
# importa en Python a nivel de módulo, por eso esto va después de ambas listas.
FEATURE_COLUMNS = FEATURE_COLUMNS + MULTI_TIMEFRAME_FEATURE_COLUMNS


def add_multi_timeframe_context_features(
    primary_df: pd.DataFrame,
    context_5m_df: pd.DataFrame | None = None,
    context_15m_df: pd.DataFrame | None = None,
    ema_fast_ctx: int = 50,
    ema_slow_ctx: int = 200,
    rsi_period_ctx: int = 14,
    adx_period: int = 14,
    atr_period_ctx: int = 14,
    slope_lookback: int = 5,
    extremes_lookback: int = 20,
) -> pd.DataFrame:
    """Arquitectura multi-timeframe: 15m para la DIRECCIÓN de la tendencia,
    5m para la CONFIRMACIÓN del movimiento, 1m (`primary_df`) para el TIMING
    de la entrada -- así el modelo sabe si la tendencia de 15m es alcista, el
    impulso de 5m acompaña, y en 1m aparece una buena oportunidad de entrada.

    Todas las columnas de contexto se alinean con `merge_asof` hacia atrás
    (ver `_merge_context_columns`), sin look-ahead bias. Si no se provee un
    DataFrame de contexto, las columnas correspondientes quedan en NaN (el
    modelo de IA trata cualquier feature faltante como señal insuficiente
    para operar, de forma segura -- ver `AiLightGbmStrategy.generate_signal`).
    """
    out = primary_df.copy()

    # --- 5m: confirmación de momentum ---
    if context_5m_df is not None and not context_5m_df.empty:
        ctx5 = context_5m_df.copy()
        ctx5["ema50"] = ta.ema(ctx5["close"], length=ema_fast_ctx)
        ctx5["ema200"] = ta.ema(ctx5["close"], length=ema_slow_ctx)
        ctx5["rsi"] = ta.rsi(ctx5["close"], length=rsi_period_ctx)
        # Pendiente de la tendencia: variación % del EMA50 en las últimas
        # `slope_lookback` velas -- positiva = tendencia acelerando al alza.
        ctx5["trend_slope"] = (
            (ctx5["ema50"] - ctx5["ema50"].shift(slope_lookback)) / ctx5["ema50"].shift(slope_lookback) * 100
        )
        ctx5["recent_high"] = ctx5["high"].rolling(extremes_lookback).max()
        ctx5["recent_low"] = ctx5["low"].rolling(extremes_lookback).min()
        ctx5["avg_volume"] = ctx5["volume"].rolling(extremes_lookback).mean()

        out = _merge_context_columns(
            out, ctx5,
            ["ema50", "ema200", "rsi", "trend_slope", "recent_high", "recent_low", "avg_volume"],
            prefix="tf5m_",
        )
        # Volumen de la vela actual (1m) relativo al volumen promedio de 5m.
        out["volume_rel_5m"] = out["volume"] / out["tf5m_avg_volume"]
        out = out.drop(columns=["tf5m_avg_volume"])
    else:
        for col in ["tf5m_ema50", "tf5m_ema200", "tf5m_rsi", "tf5m_trend_slope",
                    "tf5m_recent_high", "tf5m_recent_low", "volume_rel_5m"]:
            out[col] = pd.NA

    # --- 15m: dirección de la tendencia ---
    if context_15m_df is not None and not context_15m_df.empty:
        ctx15 = context_15m_df.copy()
        ctx15["ema50"] = ta.ema(ctx15["close"], length=ema_fast_ctx)
        ctx15["ema200"] = ta.ema(ctx15["close"], length=ema_slow_ctx)
        adx_df = ta.adx(ctx15["high"], ctx15["low"], ctx15["close"], length=adx_period)
        ctx15["adx"] = adx_df[f"ADX_{adx_period}"] if adx_df is not None else pd.NA
        ctx15["atr"] = ta.atr(ctx15["high"], ctx15["low"], ctx15["close"], length=atr_period_ctx)
        # Tendencia binaria: EMA50 > EMA200 en 15m = régimen alcista de fondo.
        ctx15["trend_bullish"] = (ctx15["ema50"] > ctx15["ema200"]).astype(int)
        ctx15["recent_high"] = ctx15["high"].rolling(extremes_lookback).max()
        ctx15["recent_low"] = ctx15["low"].rolling(extremes_lookback).min()
        ctx15["avg_volume"] = ctx15["volume"].rolling(extremes_lookback).mean()

        out = _merge_context_columns(
            out, ctx15,
            ["ema50", "ema200", "adx", "atr", "trend_bullish", "recent_high", "recent_low", "avg_volume"],
            prefix="tf15m_",
        )
        # Distancia del precio actual a la EMA200 de 15m (%) -- qué tan lejos
        # está de la referencia de tendencia macro.
        out["price_dist_to_ema200_15m_pct"] = (
            (out["close"] - out["tf15m_ema200"]) / out["tf15m_ema200"] * 100
        )
        out["volume_rel_15m"] = out["volume"] / out["tf15m_avg_volume"]
        out = out.drop(columns=["tf15m_avg_volume"])
    else:
        for col in ["tf15m_ema50", "tf15m_ema200", "tf15m_trend_bullish", "tf15m_adx", "tf15m_atr",
                    "tf15m_recent_high", "tf15m_recent_low", "volume_rel_15m", "price_dist_to_ema200_15m_pct"]:
            out[col] = pd.NA

    return out


def add_all_features(
    df: pd.DataFrame,
    ema_fast: int = 9,
    ema_slow: int = 21,
    rsi_period: int = 14,
    atr_period: int = 14,
    trend_ema_period: int = 100,
    swing_lookback: int = 5,
    divergence_lookback: int = 20,
    context_candles: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Conveniencia: aplica todos los grupos de features (técnicos, money
    flow, divergencias, smart money concepts, y multi-timeframe 5m/15m si se
    provee `context_candles`) en un solo llamado. Usado por el motor de IA
    (`AiLightGbmStrategy`)."""
    out = add_technical_features(
        df,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        rsi_period=rsi_period,
        atr_period=atr_period,
        trend_ema_period=trend_ema_period,
    )
    out = add_money_flow_features(out)
    out = add_divergence_features(out, rsi_period=rsi_period, lookback=divergence_lookback)
    out = add_smart_money_features(out, swing_lookback=swing_lookback)

    context_candles = context_candles or {}
    out = add_multi_timeframe_context_features(
        out,
        context_5m_df=context_candles.get("5m"),
        context_15m_df=context_candles.get("15m"),
    )
    return out


def add_context_trend_feature(
    primary_df: pd.DataFrame,
    context_df: pd.DataFrame,
    trend_ema_period: int = 50,
    column_name: str = "ema_trend_context",
) -> pd.DataFrame:
    """Añade al DataFrame de velas primario (ej. 1m) un EMA de tendencia
    calculado sobre un timeframe SUPERIOR real (ej. 15m), en vez de aproximarlo
    con un EMA largo sobre el mismo timeframe primario.

    Esto captura la tendencia "macro" de forma mucho más fiel: un EMA de
    periodo 50 sobre velas de 15m representa ~12.5 horas de mercado, algo que
    un EMA sobre 1m tendría que promediar sobre 750 velas para igualar (y aun
    así reaccionaría distinto, por el ruido intrabar de 1m).

    Usa `merge_asof` para alinear cada vela de 1m con el último valor CERRADO
    conocido del EMA de contexto (nunca mira hacia adelante -- evita look-ahead
    bias: la vela de contexto de las 10:15 solo puede usarse desde las 10:15
    en adelante, no antes).
    """
    if context_df.empty:
        out = primary_df.copy()
        out[column_name] = pd.NA
        return out

    ctx = context_df.copy()
    ctx["ema_trend_context_value"] = ta.ema(ctx["close"], length=trend_ema_period)
    ctx_idx_name = ctx.index.name if ctx.index.name else "index"
    ctx = ctx.reset_index().rename(columns={ctx_idx_name: "timestamp"})
    ctx = ctx[["timestamp", "ema_trend_context_value"]].sort_values("timestamp")

    primary_idx_name = primary_df.index.name if primary_df.index.name else "index"
    primary = primary_df.reset_index().rename(columns={primary_idx_name: "timestamp"})
    primary = primary.sort_values("timestamp")

    merged = pd.merge_asof(
        primary, ctx, on="timestamp", direction="backward"  # solo datos ya "cerrados" del contexto
    )
    merged = merged.set_index("timestamp").rename(
        columns={"ema_trend_context_value": column_name}
    )
    return merged
