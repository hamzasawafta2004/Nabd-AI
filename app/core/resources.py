"""Lightweight resources owned by a single FastAPI application instance."""

from dataclasses import dataclass


@dataclass
class AppResources:
    """Initially disabled; no services, indexes, or cleanup resources exist yet.

    This flag is not a readiness guarantee and does not initialize anything.
    Future service ownership can be added here without a module-level singleton.
    """

    enabled: bool = False
