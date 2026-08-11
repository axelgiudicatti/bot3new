# Roadmap

## Fase 0 — Esqueleto modular ✅ (completado en este commit)

- Arquitectura completa con interfaces abstractas para exchange y estrategia.
- `PaperExchange` funcional con simulación de fills, slippage y comisiones.
- Estrategia baseline (EMA cross + RSI) funcionando end-to-end.
- Motor de backtesting + métricas (win rate, profit factor, Sharpe, Sortino, drawdown).
- Risk manager con position sizing, SL/TP dinámicos por ATR y circuit breaker diario.
- Base de datos SQLite/Postgres con SQLAlchemy.
- Dashboard web (FastAPI + Chart.js) con equity curve, posiciones, trades y eventos.
- 23 tests automáticos pasando (incluye 2 tests de regresión para los bugs encontrados durante la calibración).
- Docker + docker-compose para despliegue en VPS.
- Validación end-to-end con datos sintéticos (random walk realista) que
  detectó y corrigió 2 bugs reales de calibración — ver `docs/CALIBRATION_NOTES.md`.

## Fase 1 — Data pipeline real ✅ (completado)

- [x] Descargado histórico real de KuCoin (BTC/ETH/SOL, 1m/5m/15m/1h/4h, ~30 días).
- [x] Validado en datos reales (no solo sintéticos).
- [ ] Implementar `WebSocketRealtimeFeed` (reemplazo de `PollingRealtimeFeed`)
      usando `ccxt.pro` o el SDK nativo de KuCoin, para reducir latencia.
- [ ] Job programado (APScheduler) de actualización incremental del histórico.

## Fase 2 — Motor de IA 🔄 (en progreso)

- [x] CLI de entrenamiento (`python -m core.strategy.train_ai_model`) sobre
      datos reales, con modelo guardado por símbolo/timeframe.
- [ ] Comparar backtest de `ai_lightgbm` contra el baseline en BTC/ETH/SOL 15m
      (el baseline real dio: BTC profit_factor 0.65/retorno -14%, ETH 1.04/-3%,
      SOL 0.74/-11% -- el modelo de IA solo se promueve si supera esto de forma
      consistente).
- [ ] Walk-forward validation (reentrenar periódicamente con ventana móvil,
      nunca con look-ahead bias).
- [ ] Explorar features adicionales: order book imbalance, funding rate,
      correlación entre BTC/ETH/SOL, sesión horaria (Asia/EU/US).
- [ ] Considerar un modelo secuencial (LSTM/Transformer) si el LightGBM llega
      a un techo de performance.

## Fase 3 — Backtesting profesional avanzado

- [ ] Walk-forward testing con múltiples ventanas fuera de muestra.
- [ ] Optimización de hiperparámetros de estrategia y riesgo (grid/Bayesian
      search) con validación cruzada temporal, evitando overfitting.
- [ ] Simulación de partial fills y profundidad de order book si el volumen
      de trading lo justifica.
- [ ] Reporte HTML automático de cada backtest (quantstats).

## Fase 4 — Paper trading en vivo (validación real)

- [ ] Desplegar en VPS con Docker, corriendo 24/7 en modo paper.
- [ ] Monitoreo activo vía dashboard durante 4-6 semanas mínimo.
- [ ] Alertas automáticas (Telegram/Discord/email) ante circuit breakers,
      errores de conexión, o drawdowns inusuales.
- [ ] Comparar resultados de paper trading contra el backtest — divergencias
      grandes indican que el backtest no captura algo importante (slippage
      real, latencia, liquidez).

## Fase 5 — Capital real (solo tras validación exhaustiva)

- [ ] Empezar con capital mínimo y `max_risk_per_trade_pct` conservador.
- [ ] Activar `TRADING_MODE=live` y `dry_run: false` en config solo cuando el
      equipo esté seguro del comportamiento del sistema.
- [ ] Escalar gradualmente el capital según performance sostenida.

## Fase 6 — Exchange adicional (prueba de la arquitectura)

- [ ] Implementar `BinanceExecutionEngine` (o Bybit/OKX) siguiendo la guía en
      `docs/ARCHITECTURE.md`.
- [ ] Correr el mismo backtest/paper trading en el nuevo exchange sin cambiar
      ninguna línea de `core/strategy`, `core/risk`, `core/backtest` o
      `core/orchestrator` — esta es la validación de que el diseño modular
      cumplió su propósito.

---

## Notas de riesgo permanentes

- Nunca saltarse la fase de paper trading, sin importar cuán bueno se vea un
  backtest — el backtest no puede capturar todos los efectos de mercado real.
- Cualquier cambio de estrategia o parámetros de riesgo debe volver a pasar
  por backtesting + paper trading antes de tocar producción.
- Mantener siempre el circuit breaker de drawdown diario activo; es la última
  línea de defensa ante comportamientos inesperados del modelo o del mercado.
