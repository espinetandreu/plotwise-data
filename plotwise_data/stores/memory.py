"""In-memory catalog store for development, tests, and local tooling."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Set, Tuple

from plotwise_data.catalog.models import (
    SeriesEntry,
    SeriesMatch,
    catalog_key,
    normalize_code,
    normalize_entity_code,
    series_match_from_entry,
)
from plotwise_data.catalog.store import CatalogStore


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


class InMemoryCatalogStore(CatalogStore):
    """Process-local series catalog: dict-backed with optional vector and text search."""

    def __init__(self) -> None:
        self._rows: Dict[Tuple[str, str], SeriesEntry] = {}

    async def upsert(self, entries: List[SeriesEntry]) -> None:
        for e in entries:
            k = catalog_key(e.namespace, e.code)
            self._rows[k] = e.model_copy(deep=True)

    async def get(self, namespace: str, code: str) -> Optional[SeriesEntry]:
        k = catalog_key(namespace, code)
        return self._rows.get(k)

    async def exists(self, keys: List[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        out: Set[Tuple[str, str]] = set()
        for ns, c in keys:
            k = catalog_key(ns, c)
            if k in self._rows:
                out.add(k)
        return out

    async def delete(self, namespace: str, code: str) -> None:
        k = catalog_key(namespace, code)
        self._rows.pop(k, None)

    async def search(self, embedding: List[float], limit: int) -> List[SeriesMatch]:
        scored: List[tuple[float, SeriesEntry]] = []
        for e in self._rows.values():
            if e.embedding is None:
                continue
            sim = _cosine_similarity(embedding, e.embedding)
            scored.append((sim, e))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [
            series_match_from_entry(e.model_copy(deep=True), similarity=s)
            for s, e in scored[:limit]
        ]

    async def search_text(self, query: str, limit: int) -> List[SeriesMatch]:
        q = query.strip().lower()
        if not q:
            return []
        pat = re.escape(q)
        rx = re.compile(pat, re.IGNORECASE)
        matches: List[SeriesEntry] = []
        for e in self._rows.values():
            if rx.search(e.title) or rx.search(e.code):
                matches.append(e)
            if len(matches) >= limit:
                break
        return [
            series_match_from_entry(e.model_copy(deep=True), similarity=1.0)
            for e in matches[:limit]
        ]

    async def list(
        self,
        *,
        namespace: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[SeriesEntry], int]:
        rows = list(self._rows.values())
        if namespace is not None:
            ns = normalize_code(namespace)
            rows = [e for e in rows if e.namespace == ns]
        if q and q.strip():
            needle = q.strip().lower()
            rows = [
                e
                for e in rows
                if needle in e.title.lower() or needle in e.code.lower()
            ]
        total = len(rows)
        rows = sorted(rows, key=lambda e: (e.namespace, e.code))
        page = rows[offset : offset + limit]
        return ([e.model_copy(deep=True) for e in page], total)

    async def list_codes_missing_embedding(
        self,
        limit: Optional[int],
        *,
        only_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        lim = limit if limit is not None else 10_000
        out: List[Tuple[str, str]] = []
        only_set: Optional[Set[Tuple[str, str]]] = None
        if only_keys is not None:
            only_set = {catalog_key(ns, c) for ns, c in only_keys}
        for k in sorted(self._rows.keys()):
            if only_set is not None and k not in only_set:
                continue
            e = self._rows[k]
            if e.embedding is None:
                out.append(k)
                if len(out) >= lim:
                    break
        return out

    async def update_embeddings(
        self, updates: List[Tuple[Tuple[str, str], List[float]]]
    ) -> None:
        for key, emb in updates:
            k = catalog_key(key[0], key[1])
            e = self._rows.get(k)
            if e is None:
                continue
            self._rows[k] = e.model_copy(update={"embedding": list(emb)})
