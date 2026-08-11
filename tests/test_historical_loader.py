"""
Tests del descargador de histórico. El foco principal es un test de
regresión para un bug real encontrado: `download_all()` llamaba a `download()`
(un comando Typer) directamente como función de Python, lo que dejaba los
parámetros con default `typer.Option(...)` (ej. `batch_limit`) SIN resolver a
su valor real -- rompía más abajo dentro de `ccxt` con un TypeError críptico.
"""
from __future__ import annotations

import inspect

from core.data.historical_loader import download, download_all, download_candles


def test_download_candles_has_plain_python_defaults():
    """`download_candles` (la función real, invocada tanto por el comando
    CLI `download` como por `download_all`) debe tener valores por defecto
    de Python normales -- NUNCA objetos `typer.Option(...)` sin resolver."""
    sig = inspect.signature(download_candles)
    for name, param in sig.parameters.items():
        if param.default is inspect.Parameter.empty:
            continue
        # Un typer.OptionInfo no es un int/str/None -- si algún default fuera
        # eso, esta aserción lo detecta antes de que explote en producción.
        assert not type(param.default).__name__ == "OptionInfo", (
            f"El parámetro '{name}' de download_candles tiene un default "
            f"typer.Option sin resolver -- esto rompe si se llama como "
            f"función de Python normal (ver bug documentado en el módulo)."
        )


def test_download_all_does_not_call_typer_decorated_download_directly():
    """Test de regresión explícito: `download_all` debe invocar
    `download_candles` (función plana), NUNCA `download` (el comando Typer)
    directamente -- inspecciona el código fuente para confirmarlo."""
    source = inspect.getsource(download_all)
    assert "download_candles(" in source
    assert "download(symbol=" not in source
