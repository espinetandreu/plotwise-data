from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple

from plotwise_data.catalog.models import (
    SeriesEntry,
    SeriesMatch,
    catalog_key,
    normalize_code,
    normalize_entity_code,
    normalize_series_catalog_row,
    series_match_from_entry,
)
from plotwise_data.catalog.store import CatalogStore

_BATCH_CHUNK = 500
_TABLE = "series_catalog"
_DEFAULT_VECTOR_DIM = 768


class SupabaseClient(Protocol):
    """Minimal Supabase Python client surface used by :class:`SupabaseCatalogStore`."""

    def table(self, name: str) -> Any:
        ...

    def rpc(self, name: str, params: Dict[str, Any]) -> Any:
        ...


def _tags_from_row(normalized: Dict[str, Any]) -> List[str]:
    raw = normalized.get("tags")
    if isinstance(raw, list):
        return [str(x) for x in raw]
    return []


def _description_from_row(normalized: Dict[str, Any]) -> Optional[str]:
    if "description" not in normalized or normalized["description"] is None:
        return None
    s = str(normalized["description"]).strip()
    return s if s else None


def _metadata_from_row(normalized: Dict[str, Any]) -> Dict[str, Any]:
    raw = normalized.get("metadata")
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def _row_to_entry(row: Dict[str, Any]) -> SeriesEntry:
    normalized = normalize_series_catalog_row(row)
    ns = str(normalized["namespace"])
    code = str(normalized["code"])
    return SeriesEntry(
        namespace=normalize_code(ns),
        code=normalize_entity_code(code),
        title=str(normalized["title"]),
        tags=_tags_from_row(normalized),
        description=_description_from_row(normalized),
        metadata=_metadata_from_row(normalized),
        properties=dict(normalized.get("properties") or {}),
        embedding=normalized.get("embedding"),
        observable_id=normalized.get("observable_id"),
    )


def _entry_to_row(entry: SeriesEntry, *, include_embedding: bool) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "namespace": entry.namespace,
        "code": entry.code,
        "title": entry.title,
        "tags": list(entry.tags),
        "description": entry.description,
        "metadata": entry.metadata,
        "properties": entry.properties,
        "observable_id": entry.observable_id,
    }
    if include_embedding and entry.embedding is not None:
        row["embedding"] = entry.embedding
    return row


class SupabaseCatalogStore(CatalogStore):
    """Supabase/Postgres-backed series catalog (pgvector)."""

    def __init__(self, client: SupabaseClient, *, vector_dim: int = _DEFAULT_VECTOR_DIM) -> None:
        self._client = client
        self._vector_dim = vector_dim

    def _table(self) -> Any:
        return self._client.table(_TABLE)

    async def upsert(self, entries: List[SeriesEntry]) -> None:
        if not entries:
            return
        for entry in entries:
            if entry.embedding is None:
                continue
            if len(entry.embedding) != self._vector_dim:
                raise ValueError(
                    f"Embedding dimension {len(entry.embedding)} != expected {self._vector_dim}"
                )
        rows = [_entry_to_row(e, include_embedding=True) for e in entries]
        await asyncio.to_thread(lambda: self._table().upsert(rows).execute())

    async def get(self, namespace: str, code: str) -> Optional[SeriesEntry]:
        ns = normalize_code(namespace)
        c = normalize_entity_code(code)
        response = await asyncio.to_thread(
            lambda: self._table()
            .select("*")
            .eq("namespace", ns)
            .eq("code", c)
            .limit(1)
            .execute()
        )
        data = response.data or []
        if not data:
            return None
        return _row_to_entry(data[0])

    async def exists(self, keys: List[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        if not keys:
            return set()
        normalized = [catalog_key(ns, c) for ns, c in keys]
        existing: Set[Tuple[str, str]] = set()
        by_namespace: Dict[str, List[str]] = {}
        for ns, c in normalized:
            by_namespace.setdefault(ns, []).append(c)
        for ns, codes in by_namespace.items():
            for i in range(0, len(codes), _BATCH_CHUNK):
                chunk = list(dict.fromkeys(codes[i : i + _BATCH_CHUNK]))
                response = await asyncio.to_thread(
                    lambda n=ns, cs=chunk: self._table()
                    .select("namespace,code")
                    .eq("namespace", n)
                    .in_("code", cs)
                    .execute()
                )
                rows = response.data or []
                for row in rows:
                    if row.get("namespace") is None or row.get("code") is None:
                        continue
                    existing.add((str(row["namespace"]), str(row["code"])))
        return existing

    async def delete(self, namespace: str, code: str) -> None:
        ns = normalize_code(namespace)
        c = normalize_entity_code(code)
        await asyncio.to_thread(
            lambda: self._table().delete().eq("namespace", ns).eq("code", c).execute()
        )

    async def search(self, embedding: List[float], limit: int) -> List[SeriesMatch]:
        if len(embedding) != self._vector_dim:
            raise ValueError(
                f"Embedding dimension {len(embedding)} != expected {self._vector_dim}"
            )
        response = await asyncio.to_thread(
            lambda: self._client.rpc(
                "match_series",
                {"query_embedding": embedding, "match_count": limit},
            ).execute()
        )
        rows = response.data or []
        if not rows:
            return []
        keys = [
            (str(r["namespace"]), str(r["code"]))
            for r in rows
            if r.get("namespace") is not None and r.get("code") is not None
        ]
        sim_map = {
            catalog_key(str(r["namespace"]), str(r["code"])): float(
                r.get("similarity", 0.0)
            )
            for r in rows
            if r.get("namespace") is not None and r.get("code") is not None
        }
        loaded = await self._batch_load_entries(keys)
        results: List[SeriesMatch] = []
        for ns, c in keys:
            k = catalog_key(ns, c)
            entry = loaded.get(k)
            if entry is None:
                continue
            results.append(
                series_match_from_entry(entry, similarity=sim_map.get(k, 0.0))
            )
        return results

    async def search_text(self, query: str, limit: int) -> List[SeriesMatch]:
        q = query.strip()
        if not q:
            return []

        def _run() -> List[Dict[str, Any]]:
            r = (
                self._table()
                .select("*")
                .or_(f"title.ilike.%{q}%,code.ilike.%{q}%")
                .order("namespace")
                .order("code")
                .limit(max(limit, 1))
                .execute()
            )
            return r.data or []

        rows = await asyncio.to_thread(_run)
        out: List[SeriesMatch] = []
        for row in rows:
            e = _row_to_entry(row)
            out.append(series_match_from_entry(e, similarity=1.0))
        return out[:limit]

    async def _batch_load_entries(
        self, keys: List[Tuple[str, str]]
    ) -> Dict[Tuple[str, str], SeriesEntry]:
        """Load full rows for (namespace, code) pairs in one round-trip per namespace chunk."""
        if not keys:
            return {}
        by_namespace: Dict[str, List[str]] = {}
        for ns, c in keys:
            n_norm = normalize_code(ns)
            c_norm = normalize_entity_code(c)
            by_namespace.setdefault(n_norm, []).append(c_norm)
        out: Dict[Tuple[str, str], SeriesEntry] = {}
        for ns, codes in by_namespace.items():
            unique_codes = list(dict.fromkeys(codes))
            for i in range(0, len(unique_codes), _BATCH_CHUNK):
                chunk = unique_codes[i : i + _BATCH_CHUNK]
                response = await asyncio.to_thread(
                    lambda n=ns, cs=chunk: self._table()
                    .select("*")
                    .eq("namespace", n)
                    .in_("code", cs)
                    .execute()
                )
                for row in response.data or []:
                    e = _row_to_entry(row)
                    out[catalog_key(e.namespace, e.code)] = e
        return out

    async def list(
        self,
        *,
        namespace: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[SeriesEntry], int]:
        q_norm = q.strip() if q and q.strip() else None

        def _run_count() -> int:
            query = self._table().select("namespace", count="exact")
            if namespace is not None:
                query = query.eq("namespace", normalize_code(namespace))
            if q_norm:
                query = query.or_(f"title.ilike.%{q_norm}%,code.ilike.%{q_norm}%")
            r = query.execute()
            return int(r.count or 0)

        total = await asyncio.to_thread(_run_count)

        def _run_page() -> List[Dict[str, Any]]:
            query = self._table().select("*")
            if namespace is not None:
                query = query.eq("namespace", normalize_code(namespace))
            if q_norm:
                query = query.or_(f"title.ilike.%{q_norm}%,code.ilike.%{q_norm}%")
            r = (
                query.order("namespace")
                .order("code")
                .range(offset, offset + max(limit, 1) - 1)
                .execute()
            )
            return r.data or []

        data = await asyncio.to_thread(_run_page)
        return ([_row_to_entry(row) for row in data], total)

    async def list_codes_missing_embedding(
        self,
        limit: Optional[int],
        *,
        only_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        lim = limit if limit is not None else 1000

        def _run() -> List[Tuple[str, str]]:
            if only_keys:
                out: List[Tuple[str, str]] = []
                for ns, c in only_keys:
                    n = normalize_code(ns)
                    co = normalize_entity_code(c)
                    q = (
                        self._table()
                        .select("namespace", "code")
                        .eq("namespace", n)
                        .eq("code", co)
                        .is_("embedding", "null")
                        .limit(1)
                    )
                    r = q.execute()
                    for row in r.data or []:
                        out.append((str(row["namespace"]), str(row["code"])))
                    if len(out) >= lim:
                        break
                return out[:lim]

            q = (
                self._table()
                .select("namespace", "code")
                .is_("embedding", "null")
                .order("namespace")
                .order("code")
                .limit(lim)
            )
            r = q.execute()
            return [
                (str(row["namespace"]), str(row["code"]))
                for row in (r.data or [])
                if row.get("namespace") and row.get("code")
            ]

        return await asyncio.to_thread(_run)

    async def update_embeddings(
        self, updates: List[Tuple[Tuple[str, str], List[float]]]
    ) -> None:
        if not updates:
            return
        for key, embedding in updates:
            ns, c = catalog_key(key[0], key[1])
            if len(embedding) != self._vector_dim:
                raise ValueError(
                    f"Embedding dimension {len(embedding)} != expected {self._vector_dim}"
                )

            def _upd() -> None:
                self._table().update({"embedding": embedding}).eq(
                    "namespace", ns
                ).eq("code", c).execute()

            await asyncio.to_thread(_upd)
