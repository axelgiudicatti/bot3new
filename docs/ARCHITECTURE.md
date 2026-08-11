# Arquitectura del sistema

## Principio rector: intercambiabilidad

Dos interfaces abstractas concentran toda la variabilidad del sistema:

| Interfaz | Ubicación | Qué resuelve |
|---|---|---|
| `ExecutionEngine` | `core/exchange/base.py` | Qué exchange se usa (KuCoin, Binance, Bybit, OKX, o el simulador de paper trading) |
| `SignalGenerator` | `core/strategy/base.py` | Qué motor de decisión se usa (reglas técnicas, LightGBM, LSTM, etc.) |

**Regla de oro**: ningún módulo fuera de `core/exchange/` o `core/strategy/`
debe importar una implementación concreta (`KuCoinExecutionEngine`,
`BaselineEmaRsiStrategy`, etc.). Todo el resto del sistema —
`core/risk`, `core/backtest`, `core/orchestrator`, `dashboard` — programa
exclusivamente contra las clases abstractas, obtenidas vía las factories
(`core/exchange/factory.py`, `core/strategy/factory.py`).

## Flujo de datos (modo live/paper)

```
┌─────────────────┐     ┌──────────────┐     ┌───────────────────┐
│  ExecutionEngine │────▶│  Features    │────▶│  SignalGenerator   │
│  .get_klines()   │     │  (pandas_ta) │     │  .generate_signal()│
└─────────────────┘     └──────────────┘     └─────────┬──────────┘
                                                        │ Signal(direction, confidence)
                                                        ▼
                                              ┌───────────────────┐
                                              │   RiskManager      │
                                              │ .evaluate_signal() │
                                              └─────────┬──────────┘
                                                        │ RiskDecision(qty, SL, TP)
                                                        ▼
                                              ┌───────────────────┐
                                              │  ExecutionEngine   │
                                              │  .place_order()    │
                                              └─────────┬──────────┘
                                                        │
                                                        ▼
                                              ┌───────────────────┐
                                              │  Base de datos      │
                                              │  (Trade, Order,     │
                                              │   Signal, Equity)   │
                                              └─────────┬──────────┘
                                                        │
                                                        ▼
                                              ┌───────────────────┐
                                              │   Dashboard (FastAPI)│
                                              └───────────────────┘
```

Este mismo flujo, con datos históricos en vez de en vivo, es exactamente lo
que ejecuta `core/backtest/engine.py` — la estrategia y el risk manager son
**el mismo código** en backtest y en producción, lo cual evita la típica
discrepancia "funcionaba en el backtest pero no en vivo" causada por lógica
duplicada.

## Exchanges soportados y cómo añadir uno nuevo

Actualmente implementados en `core/exchange/`: `kucoin_exchange.py`,
`binance_exchange.py` (Binance Futures USDⓈ-M, real y demo/testnet),
`bingx_exchange.py` (BingX Futures USDT-M), y `paper_exchange.py`
(simulado). El switch entre ellos es `exchange.provider` en
`config/config.yaml` (valores: `kucoin`, `binance_demo`, `binance_futures`,
`bingx_futures`), o el flag `--exchange-provider` al arrancar el bot
(`scheduler/run_bot.py`) -- ambos sin tocar código.

Para añadir un exchange nuevo (ej. Bybit, OKX):

1. Crear `core/exchange/<nombre>_exchange.py` con una clase
   `<Nombre>ExecutionEngine(ExecutionEngine)` que implemente los 7 métodos
   abstractos (`get_klines`, `get_latest_price`, `get_balance`,
   `get_positions`, `place_order`, `cancel_order`, `close_position`),
   normalmente envolviendo el cliente ccxt correspondiente (patrón idéntico
   a `kucoin_exchange.py`/`binance_exchange.py`/`bingx_exchange.py`).
2. Registrar la clase en `_PROVIDERS` dentro de `core/exchange/factory.py`,
   junto con su `market_data_id` (nombre de la clase ccxt usada para datos
   públicos) y si soporta modo sandbox/demo.
3. Añadir las credenciales correspondientes a `Settings` en
   `config/settings.py` y a `.env.example`.
4. Usar el nuevo `provider` en `config/config.yaml`.

Nada en `core/strategy`, `core/risk`, `core/backtest`, `core/orchestrator` ni
`dashboard` necesita cambiar.

## Cómo añadir una estrategia/modelo de IA nuevo

1. Crear una clase que implemente `SignalGenerator`
   (`prepare_features`, `generate_signal`, opcionalmente
   `generate_signals_batch` vectorizado para backtests rápidos).
2. Registrarla en `_STRATEGIES` dentro de `core/strategy/factory.py`.
3. Cambiar `strategy.name` en `config/config.yaml`.

## Base de datos

`core/database/models.py` define el esquema (SQLAlchemy ORM), que funciona
igual sobre SQLite (desarrollo, por defecto) que sobre PostgreSQL
(producción/VPS) — solo cambia `DATABASE_URL` en `.env`. Tablas principales:

- `candles`: histórico OHLCV por símbolo/timeframe.
- `signals`: cada señal generada por la estrategia (se dispare o no una orden).
- `trades` / `orders`: operaciones y órdenes individuales, reales o de paper.
- `equity_snapshots`: serie temporal de equity para la curva del dashboard.
- `bot_events`: log estructurado de eventos (arranques, circuit breakers, errores).

## Gestión de riesgo

`core/risk/risk_manager.py` centraliza TODA la lógica de riesgo:

- **Position sizing**: el tamaño de cada posición se calcula para que, si se
  toca el stop loss, la pérdida sea exactamente `max_risk_per_trade_pct` % del
  equity actual — nunca un tamaño fijo arbitrario.
- **SL/TP dinámicos basados en ATR**: se adaptan a la volatilidad real del
  mercado en cada momento, en vez de usar un porcentaje fijo.
- **Circuit breaker de drawdown diario**: si el equity cae más de
  `max_daily_drawdown_pct` % en el día, el bot deja de abrir posiciones nuevas
  hasta el día siguiente (las posiciones abiertas se siguen gestionando).
- **Límite de posiciones simultáneas**: evita sobre-exposición.

## Backtesting

`core/backtest/engine.py` reutiliza literalmente la misma estrategia y el
mismo risk manager que se usarían en producción, aplicados sobre velas
históricas almacenadas en la base de datos, incluyendo simulación de
comisiones y slippage. `core/backtest/metrics.py` calcula win rate, profit
factor, retorno total, máximo drawdown, Sharpe y Sortino anualizados.

> ⚠️ Importante: el backtesting actual es "vela a vela" sobre datos de 1
> símbolo/timeframe y no captura fenómenos de microestructura (order book,
> latencia real de ejecución, partial fills). Es una herramienta de validación
> de la lógica de la estrategia, no una garantía de resultados en vivo — por
> eso el siguiente paso obligatorio siempre es paper trading extendido antes
> de capital real.
