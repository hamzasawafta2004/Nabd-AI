"""Process-local bearer-capability registry for prepared document resources.

Resources may retain document text. This registry does not validate uploads,
bound PDF extraction or peak memory, or guarantee secure memory erasure.
Callers must serialize access to shared inference backends separately. A lease
retains its resource until exit; close and deletion never forcibly end a lease.
"""

import math
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


class RegistryNotFoundError(Exception):
    """The requested capability or document is unavailable."""


class RegistryCapacityError(Exception):
    """A registry admission limit has been reached."""


class RegistryClosedError(Exception):
    """The registry no longer accepts operations."""


class RegistryPreparationError(Exception):
    """Document preparation failed without exposing backend details."""


class RegistryInvalidDocumentError(RegistryPreparationError):
    """A trusted preparation callback identified invalid document input."""


class RegistryDocumentLimitError(RegistryPreparationError):
    """A trusted preparation callback identified a document limit violation."""


class RegistryEmbeddingUnavailableError(RegistryPreparationError):
    """A trusted preparation callback identified an unavailable embedding backend."""


@dataclass
class _Entry(Generic[T]):
    resource: T
    leases: int = 0
    removed: bool = False


@dataclass
class _Session(Generic[T]):
    created: float
    last_active: float
    documents: dict[str, _Entry[T]] = field(default_factory=dict)
    pending: int = 0
    occupied: int = 0


class DocumentRegistry(Generic[T]):
    """Own session-scoped resources; tokens are capabilities, not identities.

    The preparation callback constructs a fresh, fully prepared resource. It
    runs outside the metadata lock and must not retain raw uploads unnecessarily.
    Resource references obtained from leases must not escape the lease or be
    mutated/re-prepared. The registry does not close resource objects.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 8,
        max_documents_per_session: int = 2,
        max_documents_total: int = 8,
        max_concurrent_preparations: int = 1,
        session_idle_ttl_seconds: float = 1800,
        session_absolute_ttl_seconds: float = 14400,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        limits = (max_sessions, max_documents_per_session, max_documents_total,
                  max_concurrent_preparations)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("Capacity limits must be positive integers.")
        for ttl in (session_idle_ttl_seconds, session_absolute_ttl_seconds):
            if (isinstance(ttl, bool) or not isinstance(ttl, (int, float))
                    or not math.isfinite(ttl) or ttl <= 0):
                raise ValueError("Session TTLs must be finite positive numbers.")
        if not callable(clock):
            raise ValueError("Clock must be callable.")
        self._max_sessions = max_sessions
        self._max_per_session = max_documents_per_session
        self._max_total = max_documents_total
        self._max_preparing = max_concurrent_preparations
        self._idle_ttl = session_idle_ttl_seconds
        self._absolute_ttl = session_absolute_ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session[T]] = {}
        self._occupied = 0
        self._preparing = 0
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise RegistryClosedError("Registry is closed.")

    def _remove_entry(self, session: _Session[T], entry: _Entry[T]) -> None:
        entry.removed = True
        if entry.leases == 0:
            self._occupied -= 1
            session.occupied -= 1

    def _remove_session(self, token: str) -> None:
        session = self._sessions.pop(token)
        for entry in session.documents.values():
            self._remove_entry(session, entry)
        session.documents.clear()

    def _expire(self, now: float) -> int:
        expired = [token for token, session in self._sessions.items()
                   if now - session.last_active >= self._idle_ttl
                   or now - session.created >= self._absolute_ttl]
        for token in expired:
            self._remove_session(token)
        return len(expired)

    def _lookup(self, token: str, now: float) -> _Session[T]:
        self._expire(now)
        session = self._sessions.get(token) if isinstance(token, str) else None
        if session is None:
            raise RegistryNotFoundError("Resource not found.")
        return session

    def create_session(self) -> str:
        with self._lock:
            self._check_open()
            now = self._clock()
            self._expire(now)
            if len(self._sessions) >= self._max_sessions:
                raise RegistryCapacityError("Registry capacity reached.")
            token = secrets.token_urlsafe(32)
            while token in self._sessions:
                token = secrets.token_urlsafe(32)
            self._sessions[token] = _Session(now, now)
            return token

    def validate_session(self, session_token: str) -> None:
        """Check a session without extending its idle lifetime or reserving space."""
        with self._lock:
            self._check_open()
            self._lookup(session_token, self._clock())

    def prepare_document(self, session_token: str, prepare: Callable[[], T]) -> str:
        """Reserve space, invoke a fresh-resource factory and publish atomically.

        Trusted callbacks may classify known failures with the three specific
        registry preparation errors. Raw extraction, limit, and embedding
        exceptions remain generic until a caller explicitly translates them.
        """
        if not callable(prepare):
            raise ValueError("Preparation callback must be callable.")
        with self._lock:
            self._check_open()
            now = self._clock()
            session = self._lookup(session_token, now)
            if (session.occupied >= self._max_per_session
                    or self._occupied >= self._max_total
                    or self._preparing >= self._max_preparing):
                raise RegistryCapacityError("Registry capacity reached.")
            session.last_active = now
            session.pending += 1
            session.occupied += 1
            self._occupied += 1
            self._preparing += 1
        published = False
        try:
            try:
                resource = prepare()
            except RegistryInvalidDocumentError:
                raise RegistryInvalidDocumentError("Invalid document.") from None
            except RegistryDocumentLimitError:
                raise RegistryDocumentLimitError("Document limit exceeded.") from None
            except RegistryEmbeddingUnavailableError:
                raise RegistryEmbeddingUnavailableError(
                    "Embedding service unavailable."
                ) from None
            except Exception:
                raise RegistryPreparationError("Document preparation failed.") from None
            with self._lock:
                self._check_open()
                now = self._clock()
                current = self._lookup(session_token, now)
                if current is not session:
                    raise RegistryNotFoundError("Resource not found.")
                handle = secrets.token_urlsafe(32)
                while handle in session.documents:
                    handle = secrets.token_urlsafe(32)
                session.documents[handle] = _Entry(resource)
                session.last_active = now
                published = True
                return handle
        finally:
            with self._lock:
                session.pending -= 1
                self._preparing -= 1
                if not published:
                    self._occupied -= 1
                    session.occupied -= 1

    @contextmanager
    def lease(self, session_token: str, document_handle: str) -> Iterator[T]:
        """Hold a resource until exit, even if its session is removed meanwhile."""
        with self._lock:
            self._check_open()
            now = self._clock()
            session = self._lookup(session_token, now)
            entry = (session.documents.get(document_handle)
                     if isinstance(document_handle, str) else None)
            if entry is None:
                raise RegistryNotFoundError("Resource not found.")
            session.last_active = now
            entry.leases += 1
        try:
            yield entry.resource
        finally:
            with self._lock:
                entry.leases -= 1
                if entry.removed and entry.leases == 0:
                    self._occupied -= 1
                    session.occupied -= 1

    def delete_document(self, session_token: str, document_handle: str) -> None:
        with self._lock:
            self._check_open()
            now = self._clock()
            session = self._lookup(session_token, now)
            entry = (session.documents.pop(document_handle, None)
                     if isinstance(document_handle, str) else None)
            if entry is None:
                raise RegistryNotFoundError("Resource not found.")
            session.last_active = now
            self._remove_entry(session, entry)

    def delete_session(self, session_token: str) -> None:
        with self._lock:
            self._check_open()
            self._lookup(session_token, self._clock())
            self._remove_session(session_token)

    def expire(self) -> int:
        """Remove expired sessions; active leases finish independently."""
        with self._lock:
            if self._closed:
                return 0
            return self._expire(self._clock())

    def close(self) -> None:
        """Revoke all sessions immediately without waiting for active work."""
        with self._lock:
            if not self._closed:
                self._closed = True
                for token in tuple(self._sessions):
                    self._remove_session(token)
