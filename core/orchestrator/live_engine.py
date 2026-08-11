"""
Orquestador principal: conecta datos en tiempo real -> features -> estrategia
-> risk manager -> ejecución -> persistencia, en un loop continuo.

Este módulo NUNCA importa `KuCoinExecutionEngine` ni `PaperExchange`
directamente — siempre recibe un `ExecutionEngine` ya construido por
`core.exchange.factory.build_execution_engine()`. Así, cambiar de exchange o
pasar de paper a live es un cambio de configuración, no de código.
"""
from __future__ import annotations

import asyncio
import datetime as dt

import pandas as pd
from loguru import logger

from config.settings import get_config
from core.database.db import get_session, init_db
from core.database.models import BotEvent, EquitySnapshot
from core.database.models import Signal as SignalModel
from core.database.models import Trade as TradeModel
from core.database.models import PositionStatus
from core.exchange.base import ExecutionEngine, OrderSide
from core.exchange.factory import build_execution_engine
from core.risk.risk_manager import RiskManager
from core.strategy.base import SignalDirection
from core.strategy.factory import build_strategy


class TradingOrchestrator:
    def __init__(self, engine: ExecutionEngine | None = None):
        cfg = get_config()
        self.cfg = cfg
        self.engine = engine or build_execution_engine()
        self.symbols = [s["symbol"] for s in cfg["symbols"]]
        self.timeframe = cfg["timeframes"]["primary"]
        # Una instancia de estrategia POR símbolo: necesario porque el motor de
        # IA (`ai_lightgbm`) entrena un modelo distinto por símbolo/timeframe
        # (ver `core/strategy/factory.py::model_path_for_symbol`) -- BTC y ETH
        # no deberían compartir el mismo modelo entrenado.
        self.strategies = {
            symbol: build_strategy(symbol=symbol, timeframe=self.timeframe) for symbol in self.symbols
        }
        self.risk_manager = RiskManager(
            max_risk_per_trade_pct=cfg["risk"]["max_risk_per_trade_pct"],
            max_daily_drawdown_pct=cfg["risk"]["max_daily_drawdown_pct"],
            max_open_positions=cfg["risk"]["max_open_positions"],
            default_leverage=cfg["risk"]["default_leverage"],
            stop_loss_atr_multiplier=cfg["risk"]["stop_loss_atr_multiplier"],
            take_profit_atr_multiplier=cfg["risk"]["take_profit_atr_multiplier"],
        )
        self.poll_interval = cfg["execution"]["poll_interval_seconds"]
        self.min_confidence = cfg["strategy"]["params"].get("min_signal_confidence", 0.55)

        # Recordamos el timestamp de la última vela procesada por símbolo para
        # no reaccionar dos veces a la misma vela cerrada.
        self._last_processed_ts: dict[str, dt.datetime] = {}

    def _log_event(self, level: str, category: str, message: str, meta: dict | None = None) -> None:
        logger.log(level, f"[{category}] {message}")
        try:
            with get_session() as session:
                session.add(BotEvent(level=level, category=category, message=message, meta=meta or {}))
        except Exception as e:  # noqa: BLE001
            logger.error(f"No se pudo guardar el evento en la base de datos: {e}")

    def _save_equity_snapshot(self, is_paper: bool) -> None:
        balance = self.engine.get_balance()
        positions = self.engine.get_positions()
        unrealized = sum(p.unrealized_pnl_usd for p in positions)
        with get_session() as session:
            session.add(
                EquitySnapshot(
                    timestamp=dt.datetime.now(dt.timezone.utc),
                    equity_usd=balance.total_usd,
                    balance_usd=balance.available_usd,
                    unrealized_pnl_usd=unrealized,
                    open_positions=len(positions),
                    is_paper=is_paper,
                )
            )

    async def process_symbol_once(self, symbol: str, is_paper: bool) -> None:
        """Analiza la última vela cerrada y gestiona la posición del símbolo."""
        logger.info(f"🔄 [{symbol}] Iniciando ciclo de análisis...")

        # --------------------------------------------------------------
        # Posición ya abierta -> excluir este símbolo del análisis.
        # La posición solo puede cerrarse mediante SL/TP en el exchange.
        # --------------------------------------------------------------
        positions = [
            p for p in self.engine.get_positions()
            if p.symbol == symbol and p.quantity > 0
        ]

        if positions:
            position = positions[0]
            logger.info(
                f"⏸️ [{symbol}] Posición abierta detectada: "
                f"{position.side.value} {position.quantity:.6f}. "
                f"Se omite el análisis. Cierre únicamente por SL/TP."
            )
            return
        logger.info(f"📡 [{symbol}] Solicitando {self.timeframe} klines...")

        klines = self.engine.get_klines(symbol, self.timeframe, limit=300)
        logger.info(f"📊 [{symbol}] Recibidas {len(klines)} velas.")
        if len(klines) < 30:
            logger.warning(
                f"{symbol}: histórico insuficiente para generar señal "
                f"({len(klines)} velas)."
            )
            return

        # CCXT/Binance normalmente devuelve la vela actualmente en formación
        # como última vela. La señal debe usar SOLO velas cerradas.
        closed_klines = klines[:-1]
        if not closed_klines:
            return

        last_closed = closed_klines[-1]
        last_kline_ts = last_closed.timestamp

        if self._last_processed_ts.get(symbol) == last_kline_ts:
            return

        df = pd.DataFrame(
            [
                {
                    "timestamp": k.timestamp,
                    "open": k.open,
                    "high": k.high,
                    "low": k.low,
                    "close": k.close,
                    "volume": k.volume,
                }
                for k in closed_klines
            ]
        ).set_index("timestamp")

        # También excluimos la vela en formación de los timeframes de contexto.
        context_candles: dict[str, pd.DataFrame] = {}
        for context_tf in self.cfg.get("timeframes", {}).get("context", []):
            try:
                context_klines = self.engine.get_klines(
                    symbol, context_tf, limit=300
                )
                closed_context = context_klines[:-1] if context_klines else []

                if len(closed_context) < 200:
                    logger.warning(
                        f"{symbol}: solo {len(closed_context)} velas cerradas de "
                        f"contexto {context_tf}; el EMA200/contexto puede quedar en NaN."
                    )

                context_candles[context_tf] = pd.DataFrame(
                    [
                        {
                            "timestamp": k.timestamp,
                            "open": k.open,
                            "high": k.high,
                            "low": k.low,
                            "close": k.close,
                            "volume": k.volume,
                        }
                        for k in closed_context
                    ]
                ).set_index("timestamp")

            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"{symbol}: no se pudo obtener contexto {context_tf}: {e}"
                )

        strategy = self.strategies[symbol]
        features_df = strategy.prepare_features(
            df, context_candles=context_candles
        )
        signal = strategy.generate_signal(features_df)

        logger.info(
            f"🤖 [{symbol}] Señal AI: {signal.direction.value} | "
            f"confidence={signal.confidence:.3f} | vela={last_kline_ts}"
        )

        self._last_processed_ts[symbol] = last_kline_ts

        with get_session() as session:
            session.add(
                SignalModel(
                    symbol=symbol,
                    timeframe=self.timeframe,
                    timestamp=last_kline_ts,
                    strategy_name=strategy.name,
                    direction=signal.direction.value,
                    confidence=signal.confidence,
                    features=signal.features,
                )
            )

        logger.info(f"🕯️ [{symbol}] Vela cerrada procesada: {last_kline_ts}")

        # FLAT sin posición significa simplemente no entrar.
        if signal.direction == SignalDirection.FLAT:
            logger.info(
                f"⏸️ [{symbol}] AI=FLAT y no hay posición abierta; "
                f"no se abre ninguna operación."
            )
            return

        desired_side = (
            OrderSide.BUY
            if signal.direction == SignalDirection.LONG
            else OrderSide.SELL
        )

        # ------------------------------------------------------------------
        # RiskManager
        # ------------------------------------------------------------------
        balance = self.engine.get_balance()
        current_price = float(last_closed.close)
        atr = (
            features_df["atr"].iloc[-1]
            if "atr" in features_df.columns
            else 0.0
        )

        effective_open_positions = len(self.engine.get_positions())

        decision = self.risk_manager.evaluate_signal(
            direction=signal.direction,
            confidence=signal.confidence,
            entry_price=current_price,
            atr=float(atr) if pd.notna(atr) else 0.0,
            current_equity=balance.total_usd,
            open_positions_count=effective_open_positions,
            min_confidence=self.min_confidence,
        )

        logger.info(
            f"🛡️ [{symbol}] Risk decision: approved={decision.approved} | "
            f"reason={decision.reason} | quantity={decision.quantity:.6f} | "
            f"leverage={decision.leverage}x | "
            f"SL={decision.stop_loss_price:.4f} | "
            f"TP={decision.take_profit_price:.4f}"
        )

        if not decision.approved:
            logger.warning(
                f"⛔ [{symbol}] Señal {signal.direction.value} rechazada por "
                f"RiskManager: {decision.reason}"
            )
            return

        # ------------------------------------------------------------------
        # Entrada
        # ------------------------------------------------------------------
        logger.warning(
            f"🚨 [{symbol}] ENVIANDO ORDEN: "
            f"{desired_side.value} {decision.quantity:.6f} "
            f"@ ~{current_price:.4f} | leverage={decision.leverage}x"
        )

        result = self.engine.place_order(
            symbol=symbol,
            side=desired_side,
            quantity=decision.quantity,
            leverage=decision.leverage,
        )

        if result.filled_quantity <= 0 or result.average_price <= 0:
            raise RuntimeError(
                f"{symbol}: la orden no produjo un fill válido: {result}"
            )

        logger.success(
            f"✅ [{symbol}] ORDEN EJECUTADA: "
            f"{desired_side.value} {result.filled_quantity:.6f} @ "
            f"{result.average_price:.4f}"
        )

        # ------------------------------------------------------------------
        # Protección en el exchange
        # ------------------------------------------------------------------
        # Si estamos en Binance Demo/Live, SL y TP deben existir realmente
        # en Binance, no solamente en nuestra base de datos.
        try:
            protection = self._place_protection_orders(
                symbol=symbol,
                side=desired_side,
                stop_loss_price=float(decision.stop_loss_price),
                take_profit_price=float(decision.take_profit_price),
            )

            logger.success(
                f"🛡️ [{symbol}] Protección colocada: "
                f"SL={decision.stop_loss_price:.4f} "
                f"(id={protection.get('stop_loss_id')}) | "
                f"TP={decision.take_profit_price:.4f} "
                f"(id={protection.get('take_profit_id')})"
            )

        except Exception as e:  # noqa: BLE001
            # Fail-safe: una posición sin SL/TP no debe quedar abierta.
            logger.critical(
                f"🚨 [{symbol}] NO SE PUDO COLOCAR SL/TP: {e}. "
                f"Se intentará cerrar la posición inmediatamente."
            )

            try:
                self.engine.close_position(symbol)
            except Exception as close_error:  # noqa: BLE001
                logger.critical(
                    f"🚨 [{symbol}] FALLÓ TAMBIÉN EL CIERRE DE EMERGENCIA: "
                    f"{close_error}"
                )

            raise

        with get_session() as session:
            session.add(
                TradeModel(
                    symbol=symbol,
                    side=desired_side.value,
                    entry_time=dt.datetime.now(dt.timezone.utc),
                    entry_price=result.average_price,
                    quantity=result.filled_quantity,
                    leverage=decision.leverage,
                    stop_loss=decision.stop_loss_price,
                    take_profit=decision.take_profit_price,
                    fees_usd=result.fee_usd,
                    status=PositionStatus.OPEN,
                    strategy_name=strategy.name,
                    is_paper=is_paper,
                )
            )

        self._log_event(
            "INFO",
            "execution",
            f"Posición {desired_side.value} abierta en {symbol} @ "
            f"{result.average_price:.4f} "
            f"(qty={result.filled_quantity}, "
            f"SL={decision.stop_loss_price}, TP={decision.take_profit_price})",
        )

    def _place_protection_orders(
        self,
        symbol: str,
        side: OrderSide,
        stop_loss_price: float,
        take_profit_price: float,
    ) -> dict:
        """Coloca SL/TP nativos del exchange cuando están soportados."""
        method = getattr(self.engine, "place_protection_orders", None)

        if method is None:
            if self.engine.name in {"binance", "binance_demo"}:
                raise RuntimeError(
                    f"{self.engine.name} no implementa "
                    f"place_protection_orders()."
                )

            logger.warning(
                f"[{symbol}] Engine {self.engine.name} no soporta SL/TP "
                f"nativos; se omite la protección de exchange."
            )
            return {}

        return method(
            symbol=symbol,
            position_side=side,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )

    def _log_startup_banner(self, is_paper: bool) -> None:
        """Imprime un resumen claro del estado de la conexión al arrancar: a
        qué exchange se conectó, en qué modo, el saldo disponible, y la
        configuración activa -- para poder confirmar de un vistazo que todo
        está bien antes de dejar el bot corriendo desatendido."""
        separator = "=" * 70
        logger.info(separator)
        logger.info("🤖 CRYPTO SCALPER BOT -- Iniciando")
        logger.info(separator)

        balance_ok = True
        try:
            balance = self.engine.get_balance()
            positions = self.engine.get_positions()
        except Exception as e:  # noqa: BLE001
            balance_ok = False
            logger.error(f"❌ No se pudo obtener el saldo del exchange: {e}")

        if is_paper:
            mode_label = "PAPER TRADING (simulado)"
        elif self.engine.name == "binance_demo":
            mode_label = "DEMO (Binance Futures Demo, dinero ficticio)"
        else:
            mode_label = "⚠️ LIVE (dinero real)"

        logger.info(f"  Exchange conectado : {self.engine.name}")
        logger.info(f"  Modo               : {mode_label}")
        if is_paper:
            logger.info(
                "  ℹ️  En modo paper, el bot opera contra SU PROPIO simulador interno "
                "(PaperExchange) -- toma precios públicos del proveedor configurado, pero NO "
                "es lo mismo que tu cuenta demo/real en el exchange. Si querés que las "
                "operaciones se vean reflejadas en la cuenta demo de Binance/BingX/KuCoin, "
                "usá '--mode live' con el proveedor correspondiente (requiere API keys)."
            )

        elif self.engine.name == "binance_demo":
            logger.info(
                "  ℹ️  Binance Demo: las órdenes se envían al entorno demo de "
                "Binance Futures y no utilizan fondos reales."
            )

        if balance_ok:
            logger.success(
                f"  ✅ Conexión exitosa -- Equity: {balance.total_usd:,.2f} USD | "
                f"Disponible: {balance.available_usd:,.2f} USD | "
                f"Margen usado: {balance.used_margin_usd:,.2f} USD"
            )
            if positions:
                logger.info(f"  Posiciones abiertas: {len(positions)}")
                for p in positions:
                    logger.info(
                        f"    - {p.symbol}: {p.side.value} {p.quantity} @ {p.entry_price:.4f} "
                        f"(leverage {p.leverage}x, PnL no realizado: {p.unrealized_pnl_usd:+.2f} USD)"
                    )
            else:
                logger.info("  Posiciones abiertas: ninguna")

        logger.info(f"  Símbolos           : {', '.join(self.symbols)} ({len(self.symbols)} pares)")
        logger.info(f"  Timeframe primario : {self.timeframe}")
        logger.info(f"  Timeframes contexto: {self.cfg.get('timeframes', {}).get('context', [])}")
        for symbol, strategy in self.strategies.items():
            logger.info(f"  Estrategia [{symbol}]: {strategy.name}")
        logger.info(
            f"  Riesgo             : {self.cfg['risk']['max_risk_per_trade_pct']}%/trade, "
            f"drawdown diario máx {self.cfg['risk']['max_daily_drawdown_pct']}%, "
            f"leverage {self.cfg['risk']['default_leverage']}x, "
            f"máx {self.cfg['risk']['max_open_positions']} posiciones simultáneas"
        )
        logger.info(f"  Intervalo de polling: {self.poll_interval}s")
        logger.info(separator)

        if not balance_ok:
            logger.warning(
                "⚠️  El bot va a seguir intentando en el próximo ciclo, pero revisa la "
                "conexión/credenciales del exchange antes de dejarlo corriendo desatendido."
            )

    async def run_forever(self) -> None:
        is_paper = self.engine.name == "paper"
        self._log_startup_banner(is_paper=is_paper)
        strategy_names = {symbol: s.name for symbol, s in self.strategies.items()}
        self._log_event(
            "INFO", "system",
            f"Orquestador iniciado. Exchange={self.engine.name}, símbolos={self.symbols}, "
            f"timeframe={self.timeframe}, estrategias={strategy_names}",
        )
        while True:
            for symbol in self.symbols:
                try:
                    await self.process_symbol_once(symbol, is_paper=is_paper)
                except Exception as e:  # noqa: BLE001
                    self._log_event("ERROR", "system", f"Error procesando {symbol}: {e}")

            try:
                self._save_equity_snapshot(is_paper=is_paper)
            except Exception as e:  # noqa: BLE001
                logger.error(f"Error guardando snapshot de equity: {e}")

            await asyncio.sleep(self.poll_interval)


def run() -> None:
    init_db()
    orchestrator = TradingOrchestrator()
    asyncio.run(orchestrator.run_forever())


if __name__ == "__main__":
    run()
