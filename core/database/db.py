"""
Gestión de conexión y sesión de base de datos.

Funciona igual con SQLite (dev, por defecto) que con Postgres (producción):
solo cambia DATABASE_URL en .env. El resto del código nunca debe importar
`sqlite3` o `psycopg2` directamente, siempre a través de este módulo.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Iterator

from loguru import logger
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_config, get_settings
from core.database.models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = get_settings()
        cfg = get_config()

        # Aseguramos que exista el directorio para SQLite antes de conectar.
        if settings.database_url.startswith("sqlite"):
            db_path = settings.database_url.split("///")[-1]
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        connect_args = {"check_same_thread": False} if "sqlite" in settings.database_url else {}
        _engine = create_engine(
            settings.database_url,
            echo=cfg.get("database", {}).get("echo_sql", False),
            connect_args=connect_args,
            pool_pre_ping=True,
        )
        logger.debug(f"Engine de base de datos creado para: {settings.database_url}")
    return _engine


def get_session_factory() -> sessionmaker:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False, class_=Session)
    return _SessionLocal


@contextlib.contextmanager
def get_session() -> Iterator[Session]:
    """Context manager estándar: `with get_session() as session: ...`"""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Crea todas las tablas si no existen. Idempotente."""
    Base.metadata.create_all(get_engine())
    logger.info("Base de datos inicializada (tablas creadas si no existían).")


def drop_db() -> None:
    """⚠️ Elimina todas las tablas. Solo para tests/desarrollo."""
    Base.metadata.drop_all(get_engine())
    logger.warning("Todas las tablas fueron eliminadas.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "init":
        init_db()
    elif len(sys.argv) > 1 and sys.argv[1] == "drop":
        confirm = input("¿Seguro que quieres borrar TODAS las tablas? (escribe 'si'): ")
        if confirm.lower() == "si":
            drop_db()
    else:
        print("Uso: python -m core.database.db [init|drop]")
