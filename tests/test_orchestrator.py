"""Tests del orquestador principal: banner de arranque y construcción con
múltiples símbolos/estrategias."""
from __future__ import annotations

from core.orchestrator.live_engine import TradingOrchestrator
from core.exchange.paper_exchange import PaperExchange


def test_orchestrator_builds_one_strategy_per_symbol():
    """Cada símbolo debe tener su propia instancia de estrategia -- crítico
    para que el motor de IA (modelos entrenados por símbolo) no comparta
    estado entre pares distintos."""
    engine = PaperExchange(initial_balance_usd=10_000, market_data_source="binanceusdm")
    orchestrator = TradingOrchestrator(engine=engine)

    assert len(orchestrator.strategies) == len(orchestrator.symbols)
    for symbol in orchestrator.symbols:
        assert symbol in orchestrator.strategies


def test_startup_banner_does_not_raise_with_working_exchange():
    """El banner de arranque debe poder imprimirse sin lanzar excepciones
    cuando el exchange responde correctamente (aunque sea el simulado)."""
    engine = PaperExchange(initial_balance_usd=10_000, market_data_source="binanceusdm")
    orchestrator = TradingOrchestrator(engine=engine)

    # No debe lanzar ninguna excepción.
    orchestrator._log_startup_banner(is_paper=True)


def test_startup_banner_handles_balance_fetch_failure_gracefully():
    """Si `get_balance()` falla (ej. exchange caído o credenciales
    inválidas), el banner debe registrar el error de forma clara en vez de
    tumbar el arranque del bot con una excepción sin manejar."""
    class BrokenExchange(PaperExchange):
        def get_balance(self):
            raise ConnectionError("Simulando fallo de conexión")

    engine = BrokenExchange(initial_balance_usd=10_000, market_data_source="binanceusdm")
    orchestrator = TradingOrchestrator(engine=engine)

    # No debe propagar la excepción -- debe capturarla y loguearla.
    orchestrator._log_startup_banner(is_paper=True)
