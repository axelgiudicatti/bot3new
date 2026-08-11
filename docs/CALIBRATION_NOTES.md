# Notas de calibración y bugs encontrados durante la validación

Este documento registra problemas reales encontrados al validar el sistema
de punta a punta con datos sintéticos, y cómo se corrigieron. Vale la pena
leerlo antes de calibrar la estrategia contra datos reales de KuCoin.

## 1. Fórmula de confianza de `BaselineEmaRsiStrategy` (corregido)

**Síntoma**: el backtest generaba 0 trades pese a haber cruces de EMA claros
en los datos.

**Causa raíz**: la confianza combinaba `ema_diff_pct` (separación entre EMA
rápida y lenta) con el margen de RSI. El problema es que, en el mismo bar en
que ocurre un cruce, la separación entre EMAs es, por definición, cercana a
cero — así que la fórmula original penalizaba sistemáticamente la señal justo
en el momento en que se dispara.

**Corrección**: se reemplazó la medida de "fuerza de la señal" por el
*momentum reciente* (`return_5`, retorno de las últimas 5 velas) normalizado
por el ATR% actual (`core/strategy/baseline_strategy.py`). Esto:
- Es informativo en el mismo bar del cruce (a diferencia de `ema_diff_pct`).
- Se adapta automáticamente al régimen de volatilidad de cada par/timeframe,
  sin necesitar un valor mágico fijo calibrado a mano.

Parámetro nuevo en `config.yaml`: `strategy.params.momentum_lookback` (por
defecto 5). El umbral `min_signal_confidence` bajó de 0.55 a 0.40 como punto
de partida más realista, pero **debe recalibrarse con datos reales**.

## 2. Circuit breaker usaba el reloj real en vez del tiempo simulado (corregido)

**Síntoma**: en un backtest de varios días de datos, una vez que se activaba
el circuit breaker de drawdown diario, quedaba activado para el **resto de
todo el backtest** (días o semanas de datos), en vez de resetearse al día
siguiente.

**Causa raíz**: `RiskManager._refresh_daily_tracking()` comparaba contra
`datetime.now(timezone.utc).date()` — la fecha real del sistema. En
producción esto es correcto (el reloj real SÍ avanza un día a la vez), pero
en backtesting el reloj real no avanza mientras se procesan miles de velas
históricas en segundos, así que "hoy" nunca cambiaba y el bloqueo persistía
indefinidamente.

**Corrección**: `RiskManager.evaluate_signal()` ahora acepta un parámetro
opcional `current_time`. El motor de backtest (`core/backtest/engine.py`)
pasa el timestamp de cada vela simulada; el orquestador en vivo
(`core/orchestrator/live_engine.py`) puede omitirlo y usar el reloj real por
defecto. Se añadió un test de regresión específico:
`tests/test_risk_manager.py::test_circuit_breaker_uses_simulated_time_not_wall_clock`.

## 3. Validación honesta con random walk sintético

Para las pruebas de integración se generaron datos sintéticos como un
**random walk con colas gordas** (distribución t de Student), que se parece
más a retornos reales de cripto en 1 minuto que una tendencia suave. Al
correr el backtest sobre este random walk puro, la estrategia baseline dio
resultado **negativo** (retorno total ~ -11%, profit factor < 1).

Esto es el resultado **correcto y esperado**, no un bug: un random walk puro
no tiene ninguna ineficiencia real que una estrategia técnica pueda explotar,
así que el valor esperado después de comisiones y slippage debe ser negativo
o neutro. Que el backtest lo refleje así (en vez de mostrar ganancias
"mágicas") es evidencia de que **no hay look-ahead bias ni fugas de
información** en el pipeline backtest ↔ estrategia ↔ riesgo.

> Esto NO significa que la estrategia vaya a perder dinero con datos reales
> de mercado — el mercado real sí tiene estructura explotable (momentum,
> mean-reversion, microestructura) que un random walk sintético no tiene por
> construcción. Es exactamente la razón por la que el siguiente paso
> obligatorio es descargar histórico real de KuCoin y recalibrar contra eso.

## 4. Sesgo direccional (long vs short) por falta de filtro de tendencia (corregido)

**Síntoma**: al correr el backtest sobre histórico real de KuCoin, el
diagnóstico (`compute_diagnostic_breakdown`) mostró una asimetría fuerte:
win rate de longs ~20% vs win rate de shorts ~41%, con 65.7% de las salidas
por stop loss (por debajo del ~37.5% de win rate necesario para breakeven
dado el ratio TP:SL de 1.67:1).

**Causa raíz**: la estrategia baseline original solo miraba el cruce de EMA
9/21 en el mismo timeframe de 1 minuto, sin ningún contexto de hacia dónde
iba el mercado en un horizonte mayor. Durante un tramo con tendencia bajista
dominante, esto hace que los rebotes técnicos de corto plazo disparen señales
LONG justo antes de que la tendencia bajista continúe — el peor momento
posible para comprar.

**Corrección**: se añadió un EMA de tendencia de fondo (`ema_trend`, periodo
configurable vía `trend_ema_period`, por defecto 100) como filtro de régimen
en `core/strategy/baseline_strategy.py` y `core/strategy/features.py`. Con
`require_trend_alignment: true` (activado por defecto en `config.yaml`), la
estrategia:
- Solo abre **LONG** si el precio de cierre está por encima del EMA de tendencia.
- Solo abre **SHORT** si el precio de cierre está por debajo del EMA de tendencia.

Se añadió un test de regresión
(`tests/test_strategy.py::test_trend_filter_blocks_longs_in_strong_downtrend`)
que verifica, con una tendencia bajista sintética con rebotes técnicos
superpuestos, que el filtro efectivamente bloquea los longs a contratendencia
que sin filtro sí se generarían.

**Qué hacer ahora**: vuelve a correr el backtest sobre tu histórico real con
esta corrección y compara el diagnóstico (win rate long vs short, % de
salidas por stop loss) contra los números de esta sección. Si la asimetría
se reduce sustancialmente, confirma que el filtro de tendencia era la causa
principal. Si persiste, puede ser necesario:
- Ampliar el período de `trend_ema_period` (ej. 200) si 100 no captura bien
  la tendencia macro en el timeframe de 1m.
- Añadir un filtro de tendencia en un timeframe superior real (5m/15m, ya
  contemplado en `config.yaml` bajo `timeframes.context` pero aún sin usar
  por el motor de backtest) en vez de un EMA largo sobre el mismo 1m.

## 5. Implementación de contexto real multi-timeframe (15m) — validado

Tras confirmar en los 3 símbolos (BTC/ETH/SOL) que el EMA largo local
(`trend_ema_period: 100`, ~1.7h sobre velas de 1m) no era suficiente para
capturar la tendencia macro, se implementó soporte real para usar un
timeframe superior (por defecto **15m**, ya declarado en
`config.yaml -> timeframes.context`) como filtro de tendencia:

- `core/strategy/features.py::add_context_trend_feature()`: calcula un EMA
  sobre las velas de 15m y las alinea con las velas de 1m usando
  `pd.merge_asof(..., direction="backward")` — **sin look-ahead bias**: una
  vela de 1m a las 10:14 solo puede usar la última vela de 15m ya cerrada
  (la de las 10:00), nunca la de las 10:15 que en ese momento no existe.
  Cubierto por
  `tests/test_strategy.py::test_add_context_trend_feature_aligns_without_lookahead`.
- `core/backtest/engine.py` y `core/orchestrator/live_engine.py` ahora cargan
  automáticamente las velas de los timeframes en `timeframes.context` (si
  existen en la base de datos) y se las pasan a la estrategia. Si no existen,
  se cae de vuelta al EMA largo local con una advertencia clara en el log.

**Validación**: sobre un escenario sintético con sesgo bajista claro (~-60%
en el periodo, comparable al `-68%` de drawdown visto en el backtest real de
BTC), el filtro con contexto de 15m bloqueó correctamente los longs
a-contratendencia (solo 3 de 6000 velas, durante el calentamiento inicial
antes de tener suficiente historial de 15m) y capturó los shorts con **68.7%
de win rate, +4.7% de retorno total, profit factor 1.86**. Esto confirma que
el mecanismo funciona correctamente cuando hay una tendencia real que seguir.

**Qué necesitas hacer**: descargar también el histórico de 15m para
BTC/ETH/SOL (si usaste `download_all` ya lo tienes; si usaste `download`
símbolo por símbolo, solo para 1m, hace falta correrlo también para 15m):

```bash
python -m core.data.historical_loader download --symbol "BTC/USDT:USDT" --timeframe 15m --days 30
python -m core.data.historical_loader download --symbol "ETH/USDT:USDT" --timeframe 15m --days 30
python -m core.data.historical_loader download --symbol "SOL/USDT:USDT" --timeframe 15m --days 30
```

Luego vuelve a correr el backtest de los 3 símbolos y compara el diagnóstico
(long/short win rate) contra los números de la sección 4 de este documento.

## 6. Cambio de timeframe primario: 1m → 15m (validado con datos reales)

**Contexto**: con el filtro de tendencia de 15m activo, el baseline seguía
mostrando resultados muy negativos en 1m (retorno -68% a -69% en BTC/ETH/SOL),
y desactivar el circuit breaker (diagnóstico) los empeoró aún más — lo que
confirmó que el problema no era el sesgo de selección del circuit breaker,
sino que la estrategia tenía **edge negativo real en 1m**.

**Cambio**: se pasó `timeframes.primary` de `1m` a `15m` en `config.yaml`, y
el contexto de tendencia de `15m` a `1h`/`4h` (aprovechando que ya eran
timeframes descargados). Todos los parámetros de la estrategia
(`ema_fast`, `ema_slow`, `atr_period`, etc.) están en unidades de "barras", así
que se re-escalan automáticamente al cambiar el timeframe primario sin tocar
código.

**Resultado real** (mismo período de ~30 días, mismos 3 símbolos):

| Símbolo | Timeframe | Profit factor | Retorno total | Circuit breaker |
|---|---|---|---|---|
| BTC | 1m  | 0.132 | -69.1% | activado los 30/30 días |
| BTC | 15m | 0.652 | -14.2% | activado en pocos días |
| ETH | 1m  | 0.311 | -67.7% | activado los 30/30 días |
| ETH | 15m | **1.040** | **-3.1%** | prácticamente no se activó |
| SOL | 1m  | 0.264 | -68.2% | activado los 30/30 días |
| SOL | 15m | 0.736 | -11.3% | prácticamente no se activó |

Además, al pasar a 15m, `avg_win_usd` y `avg_loss_usd` quedaron casi
simétricos (ej. BTC: 62.5 vs -59.0, ratio ~1.06), en vez de la asimetría de
4.3x vista en 1m — confirma que gran parte de esa asimetría en 1m era el
sesgo de selección del circuit breaker (que en 1m se activaba casi todos los
días; en 15m casi nunca).

**Conclusión honesta**: 15m es un punto de partida muchísimo mejor que 1m
para esta estrategia baseline, pero BTC y SOL siguen siendo negativos
(profit factor < 1). ETH quedó cerca de breakeven. Con solo 55-70 trades por
símbolo en 15m, la muestra es chica — no hay que sobre-interpretar las
diferencias direccionales entre símbolos (ej. en SOL los shorts pierden más,
en BTC los longs pierden más) como patrones estables sin más datos.

## 7. Primera versión operativa del motor de IA (`ai_lightgbm`)

Se añadió `core/strategy/train_ai_model.py`, un CLI para entrenar el modelo
LightGBM sobre datos reales ya descargados:

```bash
python -m core.strategy.train_ai_model --symbol "BTC/USDT:USDT" --timeframe 15m
```

Cada símbolo entrena y guarda su propio modelo
(`data/models/lightgbm_{symbol}_{timeframe}.txt` vía
`core/strategy/factory.py::model_path_for_symbol`) — BTC, ETH y SOL no
comparten modelo. También se corrigió el orquestador en vivo
(`core/orchestrator/live_engine.py`) para mantener una instancia de estrategia
**por símbolo** en vez de una compartida, necesario para que el modelo de IA
específico de cada par se cargue correctamente.

**Qué hacer ahora**: entrenar el modelo para los 3 símbolos en 15m, cambiar
`strategy.name: ai_lightgbm` en `config.yaml`, y correr el mismo backtest de
15m para comparar profit_factor/win_rate/retorno contra la tabla de la
sección 6. El modelo de IA solo vale la pena promoverlo si le gana al
baseline de forma consistente en los 3 símbolos, no solo en uno.

## 8. Money flow, divergencias y "Smart Money Concepts" (añadido al motor de IA)

A pedido explícito, se añadieron tres grupos nuevos de features a
`core/strategy/features.py`, usados por `AiLightGbmStrategy` (el modelo de
reglas baseline no cambió su lógica, para no invalidar los resultados ya
validados de las secciones 6-7):

- **Money flow** (`add_money_flow_features`): OBV (y su momentum/`obv_slope`),
  Chaikin Money Flow (CMF), Money Flow Index (MFI), y desviación del VWAP
  móvil respecto al precio.
- **Divergencias precio/RSI** (`add_divergence_features`): detección de
  "no confirmación" en ventana móvil (precio hace nuevo extremo del período
  pero el RSI no) -- una aproximación intencionalmente simple, no una
  comparación rigurosa de swings punto-a-punto.
- **Smart Money Concepts / ICT** (`add_smart_money_features`): swing
  highs/lows confirmados, Break of Structure (BOS), barridos de liquidez
  (stop hunts) y Fair Value Gaps (FVG) -- todo derivado de price action
  (OHLC), sin acceso a datos institucionales reales.

**Aviso honesto e importante**: estos son proxies de comportamiento de
mercado calculados sobre datos públicos de precio/volumen de KuCoin. NO son
datos reales de flujo institucional, order book profundo, ni tracking
on-chain de ballenas -- eso requeriría infraestructura adicional (feed de
order book histórico, o servicios de terceros como Glassnode/Nansen/
CryptoQuant) fuera del alcance de este proyecto tal como está montado hoy.

**Cuidado especial con look-ahead bias**: la detección de swing highs/lows
usa una ventana centrada (`rolling(center=True)`) para identificarlos, lo cual
por construcción "sabe" el resultado antes de tiempo -- por eso el valor se
desplaza (`shift(swing_lookback)`) antes de usarse como feature, exactamente
el mismo principio aplicado al filtro de contexto multi-timeframe (sección 5).
Cubierto por
`tests/test_strategy.py::test_smart_money_swing_detection_has_no_lookahead`.

**Qué hacer ahora**: reentrenar el modelo de IA (`python -m
core.strategy.train_ai_model ...`) para que use las nuevas 23 features (antes
10) y volver a correr el backtest. Si el modelo no mejora con estas features
extra, no asumas que "no sirven" sin más -- LightGBM en principio ignora
features irrelevantes solas, así que lo más probable es que el dataset
(~30 días, 55-70 trades) sea demasiado chico para que el modelo aprenda
patrones robustos con 23 dimensiones de entrada.

## 9. 🚨 Data leakage al evaluar el modelo de IA (corregido — crítico)

**Síntoma**: al entrenar `ai_lightgbm` con todo el histórico disponible y
correr el backtest sobre ese mismo período completo, los resultados fueron
sorprendentemente excelentes en los 3 símbolos: profit factor 1.76-3.34,
Sharpe anualizado 16-49, win rate 58-75%. Estos números están muy por encima
de lo que cualquier estrategia real de scalping suele lograr de forma
sostenida (Sharpe >20 es una señal de alerta casi segura, no un hallazgo para
celebrar).

**Causa raíz**: `train_ai_model.py` entrenaba con el 100% del histórico
descargado. El backtest posterior, sobre ese mismo símbolo/timeframe, volvía
a cargar exactamente ese mismo período -- es decir, se evaluaba el modelo
sobre datos que **ya había visto durante el entrenamiento**. Un modelo de
ML evaluado sobre su propio set de entrenamiento va a parecer mucho mejor de
lo que realmente es, sin que eso implique ninguna capacidad predictiva real
sobre datos nuevos. Esto es el error más clásico y más grave en backtesting
de estrategias con machine learning.

**Corrección**: se añadió filtrado por fecha de punta a punta:
- `core/backtest/engine.py::load_candles_df()` ahora acepta `start_date`/
  `end_date` opcionales.
- `core/backtest/engine.py::run_backtest()` los propaga (incluyendo a las
  velas de contexto, para que tampoco se filtre información futura del
  período de prueba hacia el filtro de tendencia).
- El CLI del backtest expone `--start-date`/`--end-date`.
- `core/strategy/train_ai_model.py` expone `--end-date`: entrena SOLO con
  velas hasta esa fecha, dejando el resto del histórico como **holdout real**
  sin tocar.

**Validación**: sobre datos sintéticos, entrenar con el 80% inicial del
período y evaluar honestamente solo sobre el 20% final (holdout) dio
resultados muy distintos (y mucho peores) que evaluar sobre el período
completo -- confirmando que el patrón "resultados sospechosamente buenos" era
en efecto data leakage. Cubierto por
`tests/test_backtest_integration.py::test_load_candles_df_respects_date_filters`.

**Flujo correcto a partir de ahora, SIEMPRE**:

```bash
# 1. Entrenar dejando ~15-20% del histórico como holdout (ej. si tienes datos
#    del 4 de julio al 3 de agosto, entrena solo hasta el 28 de julio)
python -m core.strategy.train_ai_model --symbol "BTC/USDT:USDT" --timeframe 15m --end-date 2026-07-28

# 2. Backtest SOLO sobre el holdout (nunca sobre el período completo)
python -m core.backtest.engine --symbol "BTC/USDT:USDT" --timeframe 15m --start-date 2026-07-28

# 3. Para comparación justa, correr también el BASELINE sobre el mismo holdout
#    (cambiar strategy.name de vuelta a baseline_ema_rsi primero)
python -m core.backtest.engine --symbol "BTC/USDT:USDT" --timeframe 15m --start-date 2026-07-28
```

Cualquier resultado de `ai_lightgbm` reportado SIN `--start-date` posterior a
un `--end-date` de entrenamiento debe considerarse no confiable a partir de
ahora.

## 10. Conclusión: el modelo de IA no encuentra señal con ~24 días de datos

Tras descartar sistemáticamente warmup insuficiente, desbalance de clases y
umbral de confianza mal calibrado (ver `diagnose_ai_model.py` y el reporte de
`class_balance` en el entrenamiento), la causa raíz quedó confirmada con dos
datos concluyentes sobre BTC/ETH/SOL en 15m:

- **Balance de clases correcto** en los 3 símbolos (~30-35% cada clase,
  prácticamente ideal) -- descarta el desbalance como causa.
- **`validation_accuracy` en o por debajo del azar**: SOL dio 0.332 (el azar
  con 3 clases balanceadas es exactamente 0.333); ETH dio 0.395, apenas por
  encima del azar y dentro del margen de ruido con solo ~425 muestras de
  validación. El modelo no está aprendiendo ningún patrón predictivo real.

**Conclusión**: con ~24 días de histórico y 23 features, LightGBM no
encuentra señal explotable para predecir movimientos de 15m en ninguno de
los 3 símbolos. Esto es un resultado honesto del proceso de validación, no
un fallo del pipeline -- es exactamente lo que este tipo de testing riguroso
debe detectar antes de arriesgar capital.

**Plan mientras no haya más histórico**:
1. Probar cuánto historial realmente ofrece la API pública de KuCoin más allá
   de los ~30 días usados hasta ahora (`--days 180` o más al descargar). Si
   hay varios meses disponibles, reentrenar con ese volumen antes de concluir
   nada definitivo sobre el enfoque de IA.
2. Mientras tanto, `baseline_ema_rsi` (con el filtro de tendencia de 15m/1h)
   sigue siendo el plan A -- correrlo también sobre el mismo tramo holdout
   (`--start-date` posterior al `--end-date` usado para entrenar el modelo de
   IA) en los 3 símbolos, para una comparación limpia contra los mismos días.
3. Si con más histórico el modelo de IA sigue sin superar el azar, hay que
   reconsiderar el objetivo de predicción en sí (predecir la dirección exacta
   a N barras vista es un problema muy difícil/ruidoso a 15m) antes de seguir
   invirtiendo esfuerzo en features o hiperparámetros.

## 11. Multi-exchange (KuCoin/Binance/BingX) y features multi-timeframe (1m/5m/15m)

A pedido explícito, se implementaron dos cambios estructurales grandes:

### Switch de exchange

Se añadieron `core/exchange/binance_exchange.py` (Binance Futures USDⓈ-M,
real y demo/testnet) y `core/exchange/bingx_exchange.py` (BingX Futures
USDT-M), siguiendo exactamente el mismo patrón que `kucoin_exchange.py`. El
factory (`core/exchange/factory.py`) ahora resuelve el exchange activo por
`exchange.provider` en `config.yaml` (o `EXCHANGE_PROVIDER` en `.env`, o
`--exchange-provider` en `scheduler.run_bot`) contra un registro
`_PROVIDERS`. Cambiar de exchange sigue sin tocar `core/strategy`,
`core/risk`, `core/backtest` ni `core/orchestrator` -- exactamente la
validación de la arquitectura que se buscaba desde el diseño inicial.

**Motivación principal**: Binance suele ofrecer histórico público mucho más
profundo que KuCoin (potencialmente meses o años, no solo ~30 días), lo cual
ataca directamente la causa raíz de la sección 10 (el modelo de IA no
encontraba señal con solo ~24 días de datos).

### Features multi-timeframe (1m ejecución / 5m confirmación / 15m tendencia)

`core/strategy/features.py::add_multi_timeframe_context_features` implementa
la arquitectura solicitada:

- **15m** (dirección): EMA50, EMA200, `trend_bullish` (EMA50>EMA200), ADX, ATR.
- **5m** (confirmación): EMA50, EMA200, RSI, pendiente de tendencia
  (`trend_slope`, variación % del EMA50 en N velas).
- **1m** (ejecución, ya cubierto por `add_technical_features`): OHLCV, RSI,
  ATR, MACD, EMAs, volumen.
- **Cruzadas**: distancia del precio a la EMA200 de 15m, máximos/mínimos
  recientes de 5m/15m, volumen de la vela de 1m relativo al promedio de 5m/15m.

**Anti-look-ahead bias**: igual que con el filtro de tendencia de contexto
(sección 5), todo el alineado usa `pd.merge_asof(..., direction="backward")`
vía el helper `_merge_context_columns` -- cada vela de 1m solo puede usar el
último valor YA CERRADO del timeframe superior.

**Bug encontrado y corregido durante la implementación**: al mezclar
columnas de contexto que tenían el MISMO NOMBRE que columnas ya existentes en
el DataFrame primario (ej. "rsi", "atr" -- calculados tanto en 1m como en el
contexto de 5m/15m), `pd.merge_asof` las renombraba automáticamente a
`rsi_x`/`rsi_y` ANTES de que el código alcanzara a aplicarles el prefijo
deseado (`tf5m_rsi`). La corrección: renombrar las columnas de contexto con
su prefijo final ANTES del merge, no después. Cubierto por
`tests/test_ai_model.py::test_multi_timeframe_features_present_when_context_provided`.

### ⚠️ Aviso importante sobre el volumen de features

Con este cambio, `FEATURE_COLUMNS` pasó de 23 a **39 features** (16 nuevas
columnas multi-timeframe). Dado que la sección 10 ya identificó que el
modelo no encontraba señal ni siquiera con 23 features y ~24 días de datos,
añadir 16 features más **sin también aumentar el volumen de histórico**
probablemente empeore el problema de "muy pocos datos para tantas
dimensiones", no lo mejore. Por eso este cambio va de la mano con el switch
a Binance: la esperanza es que el histórico más profundo compense el
aumento de dimensionalidad. Si tras conseguir más historial el modelo sigue
sin superar el azar, el siguiente paso lógico es reducir features (selección
de features, o quitar todo un grupo como smart money concepts) antes de
seguir agregando más.

### Timeframe primario: de vuelta a 1m (para el modelo de IA)

`config.yaml -> timeframes.primary` volvió a `"1m"` (con `context: ["5m",
"15m"]`), siguiendo la arquitectura explícitamente solicitada para el motor
de IA. **Esto es un experimento nuevo, separado de los resultados ya
validados del baseline con `primary=15m`** (sección 6, con contexto 1h/4h) --
esos siguen siendo válidos y reproducibles pasando `--timeframe 15m`
explícitamente al backtest, independientemente del valor por defecto en
`config.yaml`. El baseline (`baseline_ema_rsi`) usa ahora
`trend_context_timeframe: "15m"` en vez de `"1h"`, para aprovechar el mismo
contexto que ya se descarga para el motor de IA.

### Banner de arranque con info de conexión

`core/orchestrator/live_engine.py::TradingOrchestrator._log_startup_banner`
imprime, al iniciar el bot: exchange conectado, modo (paper/live), saldo
disponible/usado, posiciones abiertas, símbolos configurados, timeframes,
estrategia activa por símbolo, y parámetros de riesgo -- para poder
confirmar de un vistazo que la conexión fue exitosa antes de dejar el bot
corriendo desatendido. Maneja el caso de fallo de conexión sin tumbar el
arranque (loguea el error y continúa).

### Múltiples pares vía config.yaml

Ya funcionaba (no requería cambios): `config.yaml -> symbols` es una lista,
agregar un par nuevo (ej. XRP) es agregar una entrada más con el mismo
formato. Se agregó un comentario de ejemplo en el archivo y un test de
regresión (`tests/test_orchestrator.py::test_orchestrator_builds_one_strategy_per_symbol`)
que confirma que cada símbolo obtiene su propia instancia de estrategia
(importante para que los modelos de IA por símbolo no se mezclen).

## 12. 🚨 Position sizing sin tope de notional/leverage (corregido — crítico)

**Síntoma**: en el backtest de BTC 1m con el modelo de IA, `long_pnl_usd +
short_pnl_usd = +759.94` pero `total_return_pct: -23.75%` (≈ -$2,375). La
suma de PnL de los trades individuales no cuadraba con el retorno total del
backtest -- una discrepancia de ~$3,100 sin explicación aparente.

**Causa raíz**: `RiskManager.evaluate_signal()` calculaba la cantidad a
operar como `riesgo_$ / distancia_stop_loss`, SIN ningún tope de tamaño. En
velas de 1 minuto con volatilidad muy baja (ATR chico), esta fórmula puede
pedir una cantidad desproporcionadamente grande para mantener el mismo
riesgo nominal en dólares. El problema: las comisiones de entrada y salida
son proporcionales al **notional** (precio × cantidad), no al riesgo -- así
que en esos momentos de ATR chico, las comisiones (que se descuentan del
equity pero NO se reflejan en `trade.pnl_usd`, solo en el equity real) podían
comerse por completo la ganancia esperada, e incluso hacer que operaciones
que cerraron en take-profit terminaran con PnL neto negativo.

**Corrección**: se añadió un tope de notional en
`core/risk/risk_manager.py::evaluate_signal()`: `notional ≤ equity_actual ×
default_leverage`. Si el sizing por riesgo pediría más que eso, se recorta la
cantidad (aceptando arriesgar MENOS que el `max_risk_per_trade_pct`
configurado en esos casos extremos, en vez de sobre-exponerse). Cubierto por
`tests/test_risk_manager.py::test_tiny_atr_does_not_produce_unbounded_position_size`.

**Qué hacer ahora**: volvé a correr los backtests del modelo de IA (BTC/ETH/SOL,
holdout) con esta corrección -- los números de retorno total ahora deberían
ser consistentes con la suma de PnL de los trades individuales.

## 13. 🚨 Binance descontinuó su "Futures Testnet" viejo (corregido)

**Síntoma**: `python -m scheduler.run_bot --exchange-provider binance_demo`
no lograba conectarse de verdad a la cuenta demo de Binance.

**Causa raíz**: Binance migró su "Futures Testnet"
(`testnet.binancefuture.com`) a un nuevo servicio llamado **"Futures Demo
Trading"**, con dominio propio: REST `https://demo-fapi.binance.com`, 
WebSocket `wss://demo-fstream.binance.com`. La librería `ccxt` (verificado
hasta la versión 4.5.71, la más reciente al momento de este hallazgo)
todavía no actualizó su `set_sandbox_mode()` para `binanceusdm` -- sigue
apuntando al dominio viejo descontinuado.

**Corrección**: `core/exchange/binance_exchange.py` ya NO usa
`client.set_sandbox_mode(True)`. En su lugar, sobreescribe manualmente todas
las URLs `fapi*` al dominio correcto (`demo-fapi.binance.com`) cuando
`sandbox=True`. Cubierto por
`tests/test_exchange_engines.py::test_binance_demo_uses_correct_domain_not_deprecated_testnet`.

**Importante**: las API keys para modo demo deben generarse específicamente
desde la sección **"Binance Demo Trading"** en tu cuenta (Binance → API
Management → Demo Trading), NO sirven keys del testnet viejo (que ya no
existe).

**También aclarado**: `TRADING_MODE=paper` (el modo por defecto) usa
**nuestro propio simulador interno** (`PaperExchange`), nunca se conecta de
verdad a ninguna cuenta demo/real del exchange -- el `exchange.provider`
elegido en ese modo solo determina de dónde vienen los PRECIOS PÚBLICOS. Para
que las operaciones se reflejen de verdad en la cuenta demo de Binance (o
cualquier otro exchange), hay que usar `TRADING_MODE=live` (o `--mode live`)
junto con el proveedor correspondiente y sus API keys reales de demo trading.

**Nueva herramienta**: `python -m scheduler.check_connection
--exchange-provider <proveedor>` prueba la conexión real (balance, posiciones)
sin arrancar el bot completo -- mucho más rápido para depurar credenciales/URLs.

## 14. 🚨 Contexto multi-timeframe con muy poco margen de warmup en vivo (corregido)

**Síntoma**: el bot arrancaba y conectaba bien (banner de arranque
correcto), pero nunca generaba ninguna señal ni operación, sin ningún error
visible en el log.

**Causa raíz**: `core/orchestrator/live_engine.py::process_symbol_once()`
pedía exactamente `limit=200` velas tanto del timeframe primario como de cada
timeframe de contexto (5m/15m). El EMA200 usado en
`add_multi_timeframe_context_features` necesita **al menos 200 velas
válidas** para producir un solo valor no nulo -- pedir exactamente 200 deja
el sistema al borde de fallar: cualquier vela faltante, o el warmup en
paralelo de ADX/RSI/`rolling(20)`, hace que todo el contexto quede en NaN, y
el modelo de IA cae de forma segura a FLAT siempre (por diseño, ver sección
10) -- pero sin ningún error visible que lo delate.

**Corrección**: se subió el límite a 300 velas (primario y contexto), con
margen real por encima del mínimo de 200 que exige el EMA200. Se agregó
además una advertencia explícita en el log si algún timeframe de contexto
trae menos de 200 velas disponibles.

**Cómo confirmar que ya no pasa**: correr el bot y revisar la tabla `signals`
de la base de datos (o el log) después de unos minutos -- debería empezar a
ver señales con `features` no vacíos, incluso si la mayoría siguen siendo
`flat` (eso sí sería el comportamiento esperado del modelo, no un bug).

## Checklist para la próxima sesión de calibración

- [ ] Entrenar `ai_lightgbm` para BTC/ETH/SOL en 15m y comparar contra la
      tabla de resultados baseline de la sección 6.
- [ ] Si el modelo de IA no supera al baseline, probar con más histórico
      (más de 30 días) antes de descartarlo -- el dataset actual es pequeño
      para un modelo de ML.
- [ ] Considerar bajar `target_move_pct` en `train_ai_model.py` si el modelo
      predice "flat" casi siempre (indica que el umbral de movimiento es
      demasiado exigente para la volatilidad real del par en 15m).
- [ ] Descargar un período histórico más largo o distinto (idealmente con
      algún tramo alcista) para confirmar si el sesgo direccional visto hasta
      ahora es específico del régimen de mercado de este mes o más estructural.
- [ ] Ajustar `momentum_lookback`, `trend_context_ema_period`,
      `min_signal_confidence`, `stop_loss_atr_multiplier` y
      `take_profit_atr_multiplier` con una búsqueda de grilla simple sobre
      datos reales (walk-forward, nunca optimizando sobre el mismo tramo que
      luego se reporta como resultado).
