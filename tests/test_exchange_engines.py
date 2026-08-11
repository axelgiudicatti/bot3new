"""Tests de los motores de ejecución de exchanges (construcción, URLs)."""
from __future__ import annotations

from core.exchange.binance_exchange import BinanceExecutionEngine


def test_binance_demo_uses_correct_domain_not_deprecated_testnet():
    """Test de regresión: Binance descontinuó su 'Futures Testnet' viejo
    (testnet.binancefuture.com) en favor de 'Futures Demo Trading'
    (demo-fapi.binance.com). ccxt (verificado hasta 4.5.71) todavía no
    actualizó su sandbox mode para reflejar esto -- este test asegura que
    NUNCA volvamos a depender de `set_sandbox_mode()` para binanceusdm sin
    verificar primero que apunta al dominio correcto."""
    engine = BinanceExecutionEngine(
        api_key="test", api_secret="test", sandbox=True, dry_run=True
    )
    api_urls = engine._client.urls["api"]
    fapi_urls = {k: v for k, v in api_urls.items() if k.startswith("fapi")}

    assert fapi_urls, "No se encontraron URLs fapi* en el cliente -- revisar estructura de ccxt"
    for key, url in fapi_urls.items():
        assert "demo-fapi.binance.com" in url, (
            f"'{key}' apunta a '{url}', debería usar demo-fapi.binance.com "
            f"(el dominio viejo testnet.binancefuture.com fue descontinuado por Binance)."
        )
        assert "testnet.binancefuture.com" not in url


def test_binance_live_mode_uses_production_domain():
    """Sin sandbox, debe usar el dominio de producción normal (fapi.binance.com)."""
    engine = BinanceExecutionEngine(
        api_key="test", api_secret="test", sandbox=False, dry_run=True
    )
    api_urls = engine._client.urls["api"]
    fapi_public = api_urls.get("fapiPublic", "")
    assert "fapi.binance.com" in fapi_public
    assert "demo-fapi" not in fapi_public


def test_binance_demo_sets_engine_name():
    engine = BinanceExecutionEngine(api_key="test", api_secret="test", sandbox=True, dry_run=True)
    assert engine.name == "binance_demo"
