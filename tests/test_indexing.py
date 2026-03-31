"""Tests for SeriesCatalog indexing, namespace connectors, and SDMX key enumeration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import pytest
from pydantic import BaseModel

from plotwise_data.catalog.catalog import SeriesCatalog, _entries_from_table_result
from plotwise_data.connector import Connectors, connector, enumerator
from plotwise_data.result import (
    Column,
    ColumnRole,
    OutputConfig,
    Provenance,
    SemanticTableResult,
)
from plotwise_data.catalog.embeddings import EmbeddingProvider
from plotwise_data.catalog.models import (
    IndexResult,
    SeriesEntry,
    SeriesMatch,
    catalog_key,
    code_token,
)
from plotwise_data.catalog.store import CatalogStore
from plotwise_data.connectors.sdmx import institution_source_from_dataset_key


class _AutoIndexFetchParams(BaseModel):
    q: str = "x"


def test_code_token_normalizes() -> None:
    assert code_token("ECB-YC") == "ecb_yc"
    assert code_token("  SR.3M  ") == "sr_3m"


def test_institution_source_from_dataset_key() -> None:
    assert institution_source_from_dataset_key("ECB-YC") == "ecb"
    assert institution_source_from_dataset_key("ESTAT-NAMQ") == "eurostat"


class _FixedEmbeddings(EmbeddingProvider):
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts]

    async def embed_query(self, query: str) -> List[float]:
        return [1.0] + [0.0] * (self._dim - 1)


class _ShortEmbeddings(_FixedEmbeddings):
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if len(texts) <= 1:
            return await super().embed_texts(texts)
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts[:-1]]


class _RecordingStore(CatalogStore):
    def __init__(self, existing: Optional[Set[Tuple[str, str]]] = None) -> None:
        self.existing: Set[Tuple[str, str]] = set(existing or set())
        self.upsert_batches: List[List[SeriesEntry]] = []

    async def upsert(self, entries: List[SeriesEntry]) -> None:
        self.upsert_batches.append(list(entries))
        for e in entries:
            self.existing.add(catalog_key(e.namespace, e.code))

    async def get(self, namespace: str, code: str) -> Optional[SeriesEntry]:
        return None

    async def exists(self, keys: List[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        return {k for k in keys if catalog_key(k[0], k[1]) in self.existing}

    async def delete(self, namespace: str, code: str) -> None:
        self.existing.discard(catalog_key(namespace, code))

    async def search(self, embedding: List[float], limit: int) -> List[SeriesMatch]:
        return []

    async def search_text(self, query: str, limit: int) -> List[SeriesMatch]:
        return []

    async def list(
        self,
        *,
        namespace: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[SeriesEntry], int]:
        return [], 0

    async def list_codes_missing_embedding(
        self,
        limit: Optional[int],
        *,
        only_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        return []

    async def update_embeddings(
        self, updates: List[Tuple[Tuple[str, str], List[float]]]
    ) -> None:
        pass


class _BackfillStore(_RecordingStore):
    def __init__(self, rows: List[SeriesEntry]) -> None:
        super().__init__()
        self.rows = {catalog_key(r.namespace, r.code): r for r in rows}
        self.embedding_updates: List[Tuple[Tuple[str, str], List[float]]] = []

    async def get(self, namespace: str, code: str) -> Optional[SeriesEntry]:
        return self.rows.get(catalog_key(namespace, code))

    async def list_codes_missing_embedding(
        self,
        limit: Optional[int],
        *,
        only_keys: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Tuple[str, str]]:
        keys = sorted(
            [k for k, r in self.rows.items() if r.embedding is None],
            key=lambda t: (t[0], t[1]),
        )
        if only_keys is not None:
            only = {catalog_key(ns, c) for ns, c in only_keys}
            keys = [k for k in keys if k in only]
        if limit is None:
            return keys
        return keys[:limit]

    async def update_embeddings(
        self, updates: List[Tuple[Tuple[str, str], List[float]]]
    ) -> None:
        self.embedding_updates.extend(updates)


@pytest.mark.asyncio
async def test_fred_enumerate_requires_bound_api_key() -> None:
    from plotwise_data.connectors.fred import FredEnumerateParams, enumerate_fred_release

    with pytest.raises(TypeError, match="unbound dependencies"):
        await enumerate_fred_release(FredEnumerateParams(release_id=1))


@pytest.mark.asyncio
async def test_series_catalog_ingest_inserts_new_with_embeddings() -> None:
    store = _RecordingStore()
    emb = _FixedEmbeddings(dim=4)
    entries = [
        SeriesEntry(
            namespace="fred",
            code="GDPC1",
            title="GDP",
        )
    ]
    catalog = SeriesCatalog(store, embeddings=emb)
    result = await catalog.ingest(entries, embed=True)
    assert isinstance(result, IndexResult)
    assert result.total == 1
    assert result.indexed == 1
    assert result.skipped == 0
    assert result.errors == 0
    assert len(store.upsert_batches) == 1
    entry = store.upsert_batches[0][0]
    assert entry.namespace == "fred"
    assert entry.code == "GDPC1"
    assert entry.embedding is not None
    assert len(entry.embedding) == 4


@pytest.mark.asyncio
async def test_series_catalog_ingest_skips_existing_keys() -> None:
    store = _RecordingStore(existing={catalog_key("fred", "GDPC1")})
    emb = _FixedEmbeddings(dim=4)
    catalog = SeriesCatalog(store, embeddings=emb)
    entries = [
        SeriesEntry(
            namespace="fred",
            code="GDPC1",
            title="GDP",
        )
    ]
    result = await catalog.ingest(entries, embed=True)
    assert result.indexed == 0
    assert result.skipped == 1
    assert store.upsert_batches == []


@pytest.mark.asyncio
async def test_index_result_requires_key_namespace() -> None:
    """``index_result`` needs KEY column ``namespace=...`` in the schema."""
    store = _RecordingStore()
    catalog = SeriesCatalog(store, embeddings=_FixedEmbeddings(dim=4))
    df = pd.DataFrame({"k": ["x"], "t": ["T"]})
    table = SemanticTableResult(
        data=df,
        provenance=Provenance(source="x"),
        output_schema=OutputConfig(
            columns=[
                Column(name="k", role=ColumnRole.KEY),
                Column(name="t", role=ColumnRole.TITLE),
            ]
        ),
    )
    with pytest.raises(ValueError, match="namespace"):
        await catalog.index_result(table)


def _dry_run_sample_table() -> SemanticTableResult:
    return SemanticTableResult(
        data=pd.DataFrame({"code_col": ["A", "B"], "title_col": ["One", "Two"]}),
        provenance=Provenance(source="dry_test"),
        output_schema=OutputConfig(
            columns=[
                Column(name="code_col", role=ColumnRole.KEY, namespace="test_ns"),
                Column(name="title_col", role=ColumnRole.TITLE),
            ]
        ),
    )


@pytest.mark.asyncio
async def test_index_result_dry_run_matches_live_dedupe_counts() -> None:
    table = _dry_run_sample_table()
    store = _RecordingStore()
    catalog = SeriesCatalog(store, embeddings=None)
    dry = await catalog.index_result(table, embed=False, dry_run=True)
    live = await catalog.index_result(table, embed=False)
    assert dry.total == live.total == 2
    assert dry.indexed == live.indexed == 2
    assert dry.skipped == live.skipped == 0
    assert len(store.upsert_batches) == 1


@pytest.mark.asyncio
async def test_index_result_dry_run_after_ingest_skips_all() -> None:
    table = _dry_run_sample_table()
    store = _RecordingStore()
    catalog = SeriesCatalog(store, embeddings=None)
    await catalog.index_result(table, embed=False)
    dry = await catalog.index_result(table, embed=False, dry_run=True)
    assert dry.total == 2
    assert dry.indexed == 0
    assert dry.skipped == 2


@pytest.mark.asyncio
async def test_index_result_dry_run_does_not_upsert() -> None:
    table = _dry_run_sample_table()
    store = _RecordingStore()
    catalog = SeriesCatalog(store, embeddings=None)
    await catalog.index_result(table, embed=False, dry_run=True)
    assert store.upsert_batches == []


@pytest.mark.asyncio
async def test_series_catalog_ingest_without_embed() -> None:
    store = _RecordingStore()
    emb = _FixedEmbeddings(dim=4)
    catalog = SeriesCatalog(store, embeddings=emb)
    entries = [SeriesEntry(namespace="fred", code="X", title="X")]
    result = await catalog.ingest(entries, embed=False)
    assert result.indexed == 1
    assert store.upsert_batches[0][0].embedding is None


@pytest.mark.asyncio
async def test_index_result_as_callback() -> None:
    """``with_callback(catalog.index_result)`` indexes using KEY column ``namespace=...``."""

    @enumerator(
        output=OutputConfig(
            columns=[
                Column(name="code_col", role=ColumnRole.KEY, namespace="test_ns"),
                Column(name="title_col", role=ColumnRole.TITLE),
            ],
        ),
    )
    async def fetch_multi(_p: _AutoIndexFetchParams) -> pd.DataFrame:
        """Multi-row fetch for auto-index test."""
        return pd.DataFrame(
            {"code_col": ["A", "B", "A"], "title_col": ["One", "Two", "One"]}
        )

    store = _RecordingStore()
    catalog = SeriesCatalog(store, embeddings=_FixedEmbeddings(dim=4))

    wired = Connectors([fetch_multi.with_callback(catalog.index_result)])
    await wired["fetch_multi"](q="x")
    assert len(store.upsert_batches) == 1
    batch = store.upsert_batches[0]
    assert len(batch) == 2
    by_code = {e.code: e for e in batch}
    assert by_code["A"].title == "One"
    assert by_code["B"].title == "Two"
    assert by_code["A"].namespace == "test_ns"
    assert by_code["A"].embedding is not None
    assert len(by_code["A"].embedding) == 4


@pytest.mark.asyncio
async def test_embed_pending_rejects_embedding_batch_mismatch() -> None:
    rows = [
        SeriesEntry(namespace="fred", code="GDPC1", title="GDP"),
        SeriesEntry(namespace="fred", code="UNRATE", title="Unemployment"),
    ]
    store = _BackfillStore(rows)
    catalog = SeriesCatalog(store, embeddings=_ShortEmbeddings(dim=4))
    with pytest.raises(ValueError, match="Embedding batch size mismatch"):
        await catalog.embed_pending()
    assert store.embedding_updates == []




@pytest.mark.asyncio
async def test_fred_enumerate_connector_produces_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_enumerate(http: Any, release_id: int, *, page_size: int):
        assert release_id == 51
        return [
            {"id": "GDPC1", "title": "Real GDP", "notes": "Billions"},
            {"id": "UNRATE", "title": "Unemployment Rate", "notes": None},
        ]

    monkeypatch.setattr(
        "plotwise_data.connectors.fred._enumerate_release_series",
        _fake_enumerate,
    )

    from plotwise_data.connectors.fred import FredEnumerateParams, enumerate_fred_release

    conn = enumerate_fred_release.bind_deps(api_key="dummy")
    res = await conn(FredEnumerateParams(release_id=51))
    entries = _entries_from_table_result(res, extra_tags=["release_51"])

    assert len(entries) == 2
    ids = sorted(e.code for e in entries)
    assert ids == ["GDPC1", "UNRATE"]
    assert entries[0].title == "Real GDP"


@pytest.mark.asyncio
async def test_fred_enumerate_entries_have_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """METADATA columns must survive build_table_result and populate SeriesEntry.metadata."""

    async def _fake_enumerate(http: Any, release_id: int, *, page_size: int) -> List[Dict[str, Any]]:
        return [
            {
                "id": "GDPC1",
                "title": "Real GDP",
                "frequency_short": "Q",
                "units_short": "Bil. of $",
                "seasonal_adjustment_short": "SA",
            },
            {
                "id": "UNRATE",
                "title": "Unemployment Rate",
                "frequency_short": "M",
                "units_short": "%",
                "seasonal_adjustment_short": "SA",
            },
        ]

    monkeypatch.setattr(
        "plotwise_data.connectors.fred._enumerate_release_series",
        _fake_enumerate,
    )

    from plotwise_data.connectors.fred import FredEnumerateParams, enumerate_fred_release

    conn = enumerate_fred_release.bind_deps(api_key="dummy")
    res = await conn(FredEnumerateParams(release_id=51))
    entries = _entries_from_table_result(res)

    by_code = {e.code: e for e in entries}
    assert by_code["GDPC1"].metadata["frequency_short"] == "Q"
    assert by_code["GDPC1"].metadata["units_short"] == "Bil. of $"
    assert by_code["GDPC1"].metadata["release_id"] == 51
    assert by_code["UNRATE"].metadata["frequency_short"] == "M"
    assert by_code["UNRATE"].metadata["units_short"] == "%"


