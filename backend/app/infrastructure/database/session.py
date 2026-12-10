"""Engine e fábrica de sessões.

`pool_pre_ping` evita erros "MySQL server has gone away" após conexões ociosas; `pool_recycle`
recicla conexões antes do `wait_timeout` do MySQL.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def init_engine(url: str | None = None, echo: bool | None = None) -> Engine:
    global _engine, _session_factory
    settings = get_settings()
    url = url or settings.database_url
    kwargs: dict[str, object] = {"echo": settings.database_echo if echo is None else echo, "future": True}
    if url.startswith("sqlite"):
        from sqlalchemy.pool import StaticPool

        kwargs |= {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
    else:
        kwargs |= {"pool_pre_ping": True, "pool_recycle": 1800, "pool_size": 5, "max_overflow": 5}
    _engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):

        @event.listens_for(_engine, "connect")
        def _fk_on(dbapi_conn, _):  # SQLite desliga FKs por padrão
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        init_engine()
    assert _engine is not None
    return _engine


def session_factory() -> sessionmaker[Session]:
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Sessão com commit/rollback automático, usada por workers e serviços fora do ciclo HTTP."""
    session = session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """Dependência FastAPI: uma sessão por requisição."""
    session = session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
