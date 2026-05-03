"""Session memory.

Default is in-memory. The Protocol below is the contract — swap a Postgres
implementation behind it without touching anything that uses sessions.

Why in-memory for the assignment: a real persistence layer adds connection
pooling, migrations, integration tests. None of that proves the spine works.
The interface is the asset; the storage is a config flag. README defends.
"""
from __future__ import annotations

import threading
import uuid
from typing import Protocol

from src.models import ClassifierOutput, Session, Turn


class SessionStore(Protocol):
    """Storage contract. Implementations: InMemorySessionStore, (future) PostgresSessionStore."""

    def get_or_create(self, session_id: str | None, user_id: str) -> Session: ...

    def append_user_turn(
        self,
        session_id: str,
        content: str,
        classifier: ClassifierOutput | None = None,
    ) -> Session: ...

    def append_assistant_turn(self, session_id: str, content: str) -> Session: ...

    def get(self, session_id: str) -> Session | None: ...


class InMemorySessionStore:
    """Thread-safe dict-backed store. Per-process; not shared across workers."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _new_session(self, user_id: str) -> Session:
        return Session(session_id=f"sess_{uuid.uuid4().hex[:12]}", user_id=user_id)

    def get_or_create(self, session_id: str | None, user_id: str) -> Session:
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            session = self._new_session(user_id) if not session_id else Session(session_id=session_id, user_id=user_id)
            self._sessions[session.session_id] = session
            return session

    def append_user_turn(
        self,
        session_id: str,
        content: str,
        classifier: ClassifierOutput | None = None,
    ) -> Session:
        with self._lock:
            session = self._sessions[session_id]
            new_turn = Turn(role="user", content=content, classifier=classifier)
            updated = session.model_copy(update={"turns": [*session.turns, new_turn]})
            self._sessions[session_id] = updated
            return updated

    def append_assistant_turn(self, session_id: str, content: str) -> Session:
        with self._lock:
            session = self._sessions[session_id]
            new_turn = Turn(role="assistant", content=content)
            updated = session.model_copy(update={"turns": [*session.turns, new_turn]})
            self._sessions[session_id] = updated
            return updated

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)


# Singleton for the FastAPI app (one per process).
_default_store: InMemorySessionStore | None = None


def get_default_store() -> InMemorySessionStore:
    global _default_store
    if _default_store is None:
        _default_store = InMemorySessionStore()
    return _default_store
