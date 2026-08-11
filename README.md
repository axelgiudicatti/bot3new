# Crypto Scalper Bot 🤖📈

Bot de trading algorítmico autónomo para **scalping de futuros** (BTC, ETH,
SOL y cualquier par adicional que agregues) con arquitectura multi-timeframe
(1m/5m/15m), motor de IA para generación de señales, gestión avanzada de
riesgo, backtesting profesional y dashboard web.

Diseñado con **arquitectura modular y desacoplada del exchange**: soporta
KuCoin, Binance Futures (real y demo/testnet) y BingX Futures — cambiar de uno
a otro es una línea en `config.yaml` (`exchange.provider`), sin tocar código.

> ⚠️ **Estado actual**: modo *paper trading* (simulación) por defecto. Todo
> corre contra el `PaperExchange` simulado hasta que decidas conectar
> credenciales reales de alguno de los exchanges soportados.

---

## 🏗️ Arquitectura

```
crypto-scalper-bot/
├── config/                  # Configuración (YAML + settings con pydantic)
│   ├── config.yaml
│   └── settings.py
├── core/
│   ├── database/            # Modelos SQLAlchemy + gestión de sesión (SQLite/Postgres)
│   ├── exchange/             # Interfaz abstracta + implementaciones (KuCoin, Binance, BingX, Paper)
│   ├── data/                 # Descarga histórica + feed en tiempo real
│   ├── strategy/              # Feature engineering multi-timeframe + generador de señales (IA)
│   ├── risk/                  # Position sizing, SL/TP, circuit breakers
│   ├── backtest/               # Motor de backtesting + métricas de performance
│   └── orchestrator/           # Loop principal que conecta todos los módulos
├── dashboard/                 # API FastAPI + UI web (equity curve, trades, posiciones)
├── scheduler/                  # Entrypoint para correr el bot 24/7
├── tests/                       # pytest (unit + integración)
├── docker/                      # Dockerfile + docker-compose (para VPS)
└── docs/                         # Documentación de arquitectura y roadmap
```

### Principio de diseño clave: intercambiabilidad

- **`core/exchange/base.py`** define `ExecutionEngine`. Añadir un exchange
  nuevo = crear una subclase nueva y registrarla en
  `core/exchange/factory.py`. Actualmente soportados: `kucoin`,
  `binance_demo`, `binance_futures`, `bingx_futures` — switch vía
  `exchange.provider` en `config.yaml`, o `--exchange-provider` al arrancar
  el bot.
- **`core/strategy/base.py`** define `SignalGenerator`, igual de intercambiable.
- Todo el orquestador (`core/orchestrator/live_engine.py`) programa contra
  estas interfaces abstractas, nunca contra implementaciones concretas.

### Arquitectura multi-timeframe del motor de IA

El motor de IA (`ai_lightgbm`) combina tres timeframes, siguiendo el patrón
"dirección → confirmación → entrada":

- **15m**: dirección de la tendencia macro (EMA50 vs EMA200, ADX, ATR).
- **5m**: confirmación del impulso (EMA50/200, RSI, pendiente de tendencia).
- **1m**: timing de entrada (OHLCV, RSI, ATR, MACD, EMAs, volumen).

Ver `core/strategy/features.py::add_multi_timeframe_context_features` y
`docs/CALIBRATION_NOTES.md` para el detalle y las precauciones de look-ahead
bias en el alineado entre timeframes.

---

## 🚀 Quickstart

```bash
# 1. Clonar / entrar al proyecto
cd crypto-scalper-bot

# 2. Crear entorno virtual e instalar dependencias
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Configurar variables de entorno
cp .env.example .env
# Elige tu exchange en config/config.yaml (exchange.provider) y, si vas a
# operar en modo live, añade las API keys correspondientes en .env

# 4. Inicializar la base de datos (SQLite por defecto)
python3 -m core.database.db init

# 5. Descargar datos históricos (timeframe primario 1m + contexto 5m/15m)
python -m core.data.historical_loader --symbol BTC/USDT:USDT --timeframe 1m --days 30
python -m core.data.historical_loader --symbol BTC/USDT:USDT --timeframe 5m --days 30
python -m core.data.historical_loader --symbol BTC/USDT:USDT --timeframe 15m --days 30
python3 -m core.data.historical_loader download-all --days 180

# 6. Correr un backtest con la estrategia baseline
python3 -m core.backtest.engine --symbol BTC/USDT:USDT --timeframe 15m

# 6b. (Opcional) Entrenar el motor de IA multi-timeframe y comparar
python3 -m core.strategy.train_ai_model --symbol "BTC/USDT:USDT" --timeframe 1m --end-date 2026-07-10
python3 -m core.strategy.train_ai_model --symbol "ETH/USDT:USDT" --timeframe 1m --end-date 2026-07-10
python3 -m core.strategy.train_ai_model --symbol "SOL/USDT:USDT" --timeframe 1m --end-date 2026-07-10
# Luego cambia strategy.name a "ai_lightgbm" en config.yaml y corre el backtest
# SOLO sobre el holdout (--start-date <fecha-de-corte>) para una evaluación honesta.

python3 -m core.backtest.engine --symbol "BTC/USDT:USDT" --timeframe 1m --start-date 2026-07-10
python3 -m core.backtest.engine --symbol "ETH/USDT:USDT" --timeframe 1m --start-date 2026-07-10
python3 -m core.backtest.engine --symbol "SOL/USDT:USDT" --timeframe 1m --start-date 2026-07-10

# 7. (Recomendado) Probar la conexión real al exchange ANTES de arrancar el bot
python3 -m scheduler.check_connection --exchange-provider binance_demo

# 8. Levantar el bot en modo PAPER TRADING (simulado, sin dinero real)
python3 -m scheduler.run_bot --mode paper
# o especificando el exchange directamente:
python3 -m scheduler.run_bot --mode live --exchange-provider binance_demo

# 9. Levantar el dashboard web
uvicorn dashboard.app:app --reload --port 8000
# abre http://localhost:8000
```

### ⚠️ Modo paper vs. cuenta demo real del exchange

`TRADING_MODE=paper` (el modo por defecto) usa **nuestro propio simulador
interno** (`PaperExchange`) -- nunca se conecta de verdad a ninguna cuenta
demo/real del exchange. El `exchange.provider` elegido en ese modo solo
determina de dónde vienen los precios públicos usados para simular. Para que
las operaciones se reflejen de verdad en tu cuenta demo de Binance/BingX/
KuCoin, hay que usar `TRADING_MODE=live` (o `--mode live`) junto con las API
keys reales de esa cuenta demo. Usá `python -m scheduler.check_connection
--exchange-provider <proveedor>` para confirmar la conexión real antes de
arrancar el bot en modo live.

### Agregar más pares de criptomonedas

Edita `config/config.yaml` -> `symbols`: agrega otra entrada con el mismo
formato. Se analizan y operan exactamente igual que los pares existentes, sin
tocar código:

```yaml
symbols:
  - symbol: "BTC/USDT:USDT"
    max_leverage: 5
    min_notional_usd: 5
  - symbol: "XRP/USDT:USDT"
    max_leverage: 5
    min_notional_usd: 5
```

---

## 📋 Roadmap de implementación

Ver [`docs/ROADMAP.md`](docs/ROADMAP.md) para el detalle fase a fase.

## 🔧 Notas de calibración

Durante la validación de este proyecto se encontraron y corrigieron varios
problemas reales (fórmula de confianza del baseline, bug del circuit
breaker, data leakage al evaluar el modelo de IA, colisión de columnas en el
merge multi-timeframe, entre otros). Todo está documentado en
[`docs/CALIBRATION_NOTES.md`](docs/CALIBRATION_NOTES.md), junto con un
checklist de qué recalibrar. Vale la pena leerlo antes de tocar `config.yaml`.

Resumen del roadmap:

1. ✅ Esqueleto modular
2. ✅ Data pipeline real (KuCoin/Binance/BingX) + validación con datos reales
3. 🔄 Motor de IA multi-timeframe (1m/5m/15m) -- en validación
4. ⬜ Backtesting con walk-forward validation + optimización de hiperparámetros
5. ⬜ Paper trading en vivo 24/7 sobre VPS, monitoreado por dashboard
6. ⬜ Validación estadística de resultados (mínimo 4-6 semanas de paper trading)
7. ⬜ Conexión a exchange real con capital pequeño y límites de riesgo estrictos

---

## ⚠️ Aviso de riesgo

El trading de futuros con apalancamiento conlleva un riesgo de pérdida sustancial.
Este software se entrega con fines educativos y de investigación. Ningún bot
garantiza rentabilidad. Prueba siempre en modo paper trading extensivamente antes
de arriesgar capital real, y nunca inviertas más de lo que puedes permitirte perder.
