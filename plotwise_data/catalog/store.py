from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Set, Tuple

from plotwise_data.catalog.models import SeriesEntry, SeriesMatch


class CatalogStore(ABC):
    """Persistence and vector search for the series catalog."""

    @abstractmethod
    async def upsert(self, entries: List[SeriesEntry]) -> None:
        """Insert or update series rows (embedding optional)."""
        ...

    @abstractmethod
    async def get(self, namespace: str, code: str) -> Optional[SeriesEntry]:
        ...

    @abstractmethod
    async def exists(self, keys: List[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        """Return the subset of (namespace, code) pairs that already exist."""
        ...

    @abstractmethod
    async def delete(self, namespace: str, code: str) -> None:
        ...

    @abstractmethod
    async def search(self, embedding: List[float], limit: int) -> List[SeriesMatch]:
        """Vector similarity search; embedding dimension must match store."""
        ...

    @abstractmethod
    async def search_text(self, query: str, limit: int) -> List[SeriesMatch]:
        """Keyword / substring search when vector embeddings are not used."""
        ...

    @abstractmethod
    async def list(
        self,
        *,
        namespace: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[SeriesEntry], int]:
        """Return (entries, total_count) for pagination. Optional substring q on title/code."""
        ...

    @abstractmethod
    async def list_codes_missing_embedding(
        self,
        limit: Optional[int],
        *,
        only_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        """(namespace, code) pairs where embedding is null, for backfill."""
        ...

    @abstractmethod
    async def update_embeddings(
        self, updates: List[Tuple[Tuple[str, str], List[float]]]
    ) -> None:
        """Set embedding per (namespace, code)."""
        ...
