"""
Dashboard web del bot: expone una API REST (FastAPI) + una página HTML simple
con la curva de equity, posiciones abiertas, trades recientes y eventos del
sistema. Pensado para correr junto al bot en el mismo VPS.

Uso:
    uvicorn dashboard.app:app --reload --port 8000
"""
from __future__ import annotations

import datetime as dt

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select

from core.database.db import get_session
from core.database.models import BotEvent, EquitySnapshot, Signal, Trade
from core.exchange.factory import build_execution_engine

app = FastAPI(title="Crypto Scalper Bot Dashboard")

app.mount("/static", StaticFiles(directory="dashboard/static"), name="static")
templates = Jinja2Templates(directory="dashboard/templates")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/status")
def get_status():
    try:
        engine = build_execution_engine()
        balance = engine.get_balance()
        positions = engine.get_positions()
        return {
            "exchange": engine.name,
            "equity_usd": balance.total_usd,
            "available_usd": balance.available_usd,
            "used_margin_usd": balance.used_margin_usd,
            "open_positions": [
                {
                    "symbol": p.symbol,
                    "side": p.side.value,
                    "quantity": p.quantity,
                    "entry_price": p.entry_price,
                    "leverage": p.leverage,
                    "unrealized_pnl_usd": p.unrealized_pnl_usd,
                }
                for p in positions
            ],
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


@app.get("/api/equity-curve")
def get_equity_curve(limit: int = 1000):
    with get_session() as session:
        rows = session.scalars(
            select(EquitySnapshot).order_by(EquitySnapshot.timestamp.desc()).limit(limit)
        ).all()
    rows = list(reversed(rows))
    return [
        {
            "timestamp": r.timestamp.isoformat(),
            "equity_usd": r.equity_usd,
            "balance_usd": r.balance_usd,
            "unrealized_pnl_usd": r.unrealized_pnl_usd,
            "open_positions": r.open_positions,
        }
        for r in rows
    ]


@app.get("/api/trades")
def get_trades(limit: int = 100):
    with get_session() as session:
        rows = session.scalars(
            select(Trade).order_by(Trade.entry_time.desc()).limit(limit)
        ).all()
    return [
        {
            "id": t.id,
            "symbol": t.symbol,
            "side": t.side.value if hasattr(t.side, "value") else t.side,
            "entry_time": t.entry_time.isoformat(),
            "exit_time": t.exit_time.isoformat() if t.exit_time else None,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "quantity": t.quantity,
            "pnl_usd": t.pnl_usd,
            "status": t.status.value if hasattr(t.status, "value") else t.status,
            "strategy_name": t.strategy_name,
            "is_paper": t.is_paper,
        }
        for t in rows
    ]


@app.get("/api/signals")
def get_signals(limit: int = 100):
    with get_session() as session:
        rows = session.scalars(
            select(Signal).order_by(Signal.timestamp.desc()).limit(limit)
        ).all()
    return [
        {
            "symbol": s.symbol,
            "timestamp": s.timestamp.isoformat(),
            "direction": s.direction,
            "confidence": s.confidence,
            "strategy_name": s.strategy_name,
        }
        for s in rows
    ]


@app.get("/api/events")
def get_events(limit: int = 100):
    with get_session() as session:
        rows = session.scalars(
            select(BotEvent).order_by(BotEvent.timestamp.desc()).limit(limit)
        ).all()
    return [
        {
            "timestamp": e.timestamp.isoformat(),
            "level": e.level,
            "category": e.category,
            "message": e.message,
        }
        for e in rows
    ]


@app.get("/api/health")
def health():
    return {"status": "ok", "server_time": dt.datetime.now(dt.timezone.utc).isoformat()}
