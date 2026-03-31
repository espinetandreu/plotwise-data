"""Plotwise Data — detachable catalog + connector framework.

Public surface (import from ``plotwise_data`` directly). Heavy symbols that pull in
optional stacks use lazy loading via :func:`__getattr__` to keep core imports light.

**Contracts**

* :class:`~plotwise_data.connector.Connectors` is an immutable collection of
  bound :class:`~plotwise_data.connector.Connector` instances; callers use
  ``await connectors[name](**kwargs)`` or ``connectors.get(name)``.
  Each connector exposes a typed Pydantic param model at the boundary.
  Post-fetch hooks attach per connector via :meth:`~plotwise_data.connector.Connector.with_callback`
  or to every connector in a collection via :meth:`~plotwise_data.connector.Connectors.with_callback`.
* :func:`~plotwise_data.connector.connector` infers each connector's name and description from the
  function name and docstring; pass ``output=`` for tabular :class:`~plotwise_data.result.OutputConfig`.
* :func:`~plotwise_data.connector.enumerator` builds the same :class:`~plotwise_data.connector.Connector`
  type with a catalog-oriented schema (no DATA columns; KEY with ``namespace=...``).
* :class:`~plotwise_data.catalog.SeriesCatalog` orchestrates store and optional
  embeddings (vector search when embeddings are configured; otherwise text search on the store).
  Catalog identity is ``(namespace, code)``; ``code`` is the connector-native identifier for that namespace.
  :meth:`~plotwise_data.catalog.catalog.SeriesCatalog.index_result` builds :class:`SeriesEntry` rows from a
  :class:`~plotwise_data.result.SemanticTableResult`. The catalog namespace comes from ``namespace=...`` on the
  KEY column in :class:`~plotwise_data.result.OutputConfig`. Use ``conn.with_callback(catalog.index_result)``
  for auto-indexing after fetch.
* Optional :class:`~plotwise_data.connector.Namespace` metadata on a param field
  documents which catalog namespace supplies valid values for that field.
* :class:`~plotwise_data.catalog.models.SeriesEntry.observable_id` is reserved
  for a future knowledge-layer link; the framework does not interpret it yet.
"""

from __future__ import annotations

from typing import Any

from plotwise_data.catalog.embeddings import EmbeddingProvider
from plotwise_data.catalog.models import (
    IndexResult,
    SeriesEntry,
    SeriesMatch,
    normalize_code,
    normalize_series_catalog_row,
    series_match_from_entry,
)
from plotwise_data.catalog.series_pipeline import build_embedding_text
from plotwise_data.catalog.store import CatalogStore
from plotwise_data.result import (
    Column,
    ColumnRole,
    OutputConfig,
    Provenance,
    Result,
    SemanticTableResult,
)

__all__ = [
    # Core abstractions
    "Connector",
    "Connectors",
    "ResultCallback",
    "connector",
    "enumerator",
    "Namespace",
    # Result system
    "Column",
    "ColumnRole",
    "OutputConfig",
    "Provenance",
    "Result",
    "SemanticTableResult",
    # Catalog
    "CatalogStore",
    "EmbeddingProvider",
    "IndexResult",
    "SeriesCatalog",
    "SeriesEntry",
    "SeriesMatch",
    "InMemoryCatalogStore",
    "SupabaseCatalogStore",
    "LiteLLMEmbeddingProvider",
    "build_embedding_text",
    "code_token",
    "normalize_code",
    "normalize_series_catalog_row",
    "series_match_from_entry",
]


def __getattr__(name: str) -> Any:
    # Core abstractions
    if name == "Connector":
        from plotwise_data.connector import Connector

        return Connector
    if name == "Connectors":
        from plotwise_data.connector import Connectors

        return Connectors
    if name == "ResultCallback":
        from plotwise_data.connector import ResultCallback

        return ResultCallback
    if name == "connector":
        from plotwise_data.connector import connector

        return connector
    if name == "enumerator":
        from plotwise_data.connector import enumerator

        return enumerator
    if name == "Namespace":
        from plotwise_data.connector import Namespace

        return Namespace
    # Catalog
    if name == "SeriesCatalog":
        from plotwise_data.catalog.catalog import SeriesCatalog

        return SeriesCatalog
    if name == "LiteLLMEmbeddingProvider":
        from plotwise_data.embeddings.litellm import LiteLLMEmbeddingProvider

        return LiteLLMEmbeddingProvider
    if name == "InMemoryCatalogStore":
        from plotwise_data.stores.memory import InMemoryCatalogStore

        return InMemoryCatalogStore
    if name == "SupabaseCatalogStore":
        from plotwise_data.stores.supabase import SupabaseCatalogStore

        return SupabaseCatalogStore
    if name == "code_token":
        from plotwise_data.catalog.models import code_token

        return code_token
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
