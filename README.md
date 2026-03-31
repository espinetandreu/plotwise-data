# plotwise-data

Typed, composable data connectors with searchable catalogs for Python.

`plotwise-data` wraps external APIs into typed connectors with Pydantic-validated parameters, standardized `Result` outputs with provenance tracking, and an optional vector-searchable catalog for entity discovery.

## Quick Start

```python
from plotwise_data.connectors.fred import CONNECTORS as FRED

client = FRED.bind_deps(api_key="your-fred-key")

result = await client["fred_fetch"](series_id="GDPC1", observation_start="2020-01-01")
print(result.data)        # pandas DataFrame
print(result.provenance)  # source="fred_fetch", params={...}
```

## Installation

```bash
pip install plotwise-data
```

## Built-in Data Sources

| Source | Connectors | API Key |
|--------|-----------|---------|
| **FRED** (Federal Reserve Economic Data) | `fred_search`, `fred_fetch` | Free ([register](https://fred.stlouisfed.org/docs/api/api_key.html)) |
| **SDMX** (ECB, Eurostat, IMF, World Bank, ...) | `sdmx_fetch` | None |
| **FMP** (Financial Modeling Prep) | `fmp_stock_quote`, `fmp_income_statements`, `fmp_balance_sheet_statements`, `fmp_historical_prices`, `fmp_company_profile` | Paid |
| **SEC Edgar** | `sec_edgar_fetch` | None |
| **Polymarket** | `polymarket_clob_fetch`, `polymarket_gamma_fetch` | None |
| **EODHD** | `eodhd_fetch` | Paid |
| **IBKR** (Interactive Brokers) | `ibkr_fetch` | Gateway required |
| **Financial Reports** | `financial_reports_fetch` | Paid |

## Features

---

## Step 1 — Connectors and Routing

A connector wraps an async function behind a typed boundary:

- **`params`** — the first argument must be a Pydantic model. This is the public contract: it validates and coerces external input and emits a JSON Schema for AI agents and API contracts.
- **`*deps`** — keyword-only arguments after `*` for trusted dependencies (API keys, HTTP clients, DB pools). Bound by the host application, not validated by Pydantic.

```python
import httpx
import pandas as pd
from pydantic import BaseModel
from plotwise_data import connector, Connectors

class FactorParams(BaseModel):
    ticker: str
    factor: str

@connector()
async def fetch_factor(params: FactorParams, *, db_client: httpx.AsyncClient) -> pd.DataFrame:
    """Fetch proprietary alpha factors from our internal quant database."""
    resp = await db_client.get(
        "https://internal.example.com/factors",
        params=params.model_dump(),
    )
    resp.raise_for_status()
    return pd.DataFrame(resp.json()["data"])
```

Bundle connectors from multiple sources into a single routing layer. Bind dependencies once and dispatch by name:

```python
from plotwise_data.connectors.fred import CONNECTORS as FRED

all_connectors = (
    Connectors([fetch_factor]).bind_deps(db_client=my_client)
    + FRED.bind_deps(api_key=fred_key)
)

factor = await all_connectors["fetch_factor"](ticker="AAPL", factor="momentum")
macro  = await all_connectors["fred_fetch"](series_id="UNRATE")
```

Each call returns a `Result` — the data plus provenance:

```python
factor.df           # pandas DataFrame
factor.provenance   # source name, params, fetched_at
```

---

## Step 2 — Building a Catalog

The routing layer answers "how do I call source X?" The catalog answers "what entities exist across all my sources, and how do I find them by description?"

### Enumerating entities

To populate the catalog, you need to list what a source contains — without fetching actual time-series values. This is what `@enumerator` is for. An enumerator produces one row per entity, carrying only its key, title, and metadata. No DATA columns — the entire output is what gets indexed.

The `OutputConfig` declares the column roles. The `namespace=` tag on the `KEY` column scopes identifiers to their source, preventing collisions:

```python
import pandas as pd
from pydantic import BaseModel
from plotwise_data import Column, ColumnRole, OutputConfig, enumerator

class ReleaseParams(BaseModel):
    release_id: int

FRED_ENUM_SCHEMA = OutputConfig(
    columns=[
        Column(name="series_id", role=ColumnRole.KEY,      namespace="fred"),
        Column(name="title",     role=ColumnRole.TITLE),
        Column(name="frequency", role=ColumnRole.METADATA),
        Column(name="units",     role=ColumnRole.METADATA),
    ]
)

@enumerator(output=FRED_ENUM_SCHEMA)
async def enumerate_fred_release(params: ReleaseParams, *, api_key: str) -> pd.DataFrame:
    """List all series in a FRED release — one row per entity."""
    ...
```

`@enumerator` enforces the contract at definition time: `output=` is required, DATA columns are rejected, and the KEY column must declare `namespace=`. The result is still a `Connector` — `bind_deps`, `with_callback`, and `Connectors` composition all work identically.

### Indexing and searching

```python
from plotwise_data import SeriesCatalog, InMemoryCatalogStore, LiteLLMEmbeddingProvider

catalog = SeriesCatalog(
    store=InMemoryCatalogStore(),
    embeddings=LiteLLMEmbeddingProvider(model="text-embedding-3-small", dimension=1536),
)

enum = enumerate_fred_release.bind_deps(api_key=fred_key)
result = await enum(release_id=10)
await catalog.index_result(result)  # embeds TITLE + METADATA, upserts by (namespace, code)

matches = await catalog.search("quarterly real GDP", limit=5)
for m in matches:
    print(f"[{m.namespace}:{m.code}] {m.title}")
# [fred:GDPC1] Real Gross Domestic Product
# [fred:GDPPOT] Real Potential Gross Domestic Product
```

Catalog identity is `(namespace, code)`. Namespace comes from the schema; code comes from each row's KEY value. No manual mapping.

---

## Step 3 — Fetch Connectors That Also Index

An enumerator populates the catalog upfront. But when you actually *fetch* a specific series, the response already carries its key, title, and metadata — the same information the catalog needs. Adding an `OutputConfig` to a regular `@connector` applies the same schema mechanism: the connector returns a `SemanticTableResult`, and the catalog can index entities from it exactly as it does from an enumerator. DATA columns (the time-series observations) are returned to the caller but skipped during indexing.

```python
from typing import Annotated
from pydantic import BaseModel
from plotwise_data import Column, ColumnRole, OutputConfig, Namespace, connector

class FetchParams(BaseModel):
    series_id: Annotated[str, Namespace("fred")]  # valid values live in the "fred" catalog namespace
    observation_start: str | None = None

FETCH_SCHEMA = OutputConfig(
    columns=[
        Column(name="series_id", role=ColumnRole.KEY,      namespace="fred"),
        Column(name="title",     role=ColumnRole.TITLE),
        Column(name="frequency", role=ColumnRole.METADATA),
        Column(name="date",      role=ColumnRole.DATA),   # returned to caller, not indexed
        Column(name="value",     role=ColumnRole.DATA),   # returned to caller, not indexed
    ]
)

@connector(output=FETCH_SCHEMA)
async def fred_fetch(params: FetchParams, *, api_key: str) -> pd.DataFrame:
    """Fetch FRED observations — returns time-series data and identifies the series for the catalog."""
    ...
```

Attaching a callback makes every successful call automatically update the catalog:

```python
async def auto_index(result):
    await catalog.index_result(result)

bound = fred_fetch.bind_deps(api_key=fred_key).with_callback(auto_index)
await bound(series_id="GDPC1")  # fetches observations + indexes [fred:GDPC1]
```

When wiring callbacks across a bundle that mixes schema-aware and plain connectors, guard on the result type — plain connectors (no `output=`) return a raw `Result` and pass through silently:

```python
from plotwise_data import Result, SemanticTableResult

async def auto_index(result: Result) -> None:
    if isinstance(result, SemanticTableResult):
        await catalog.index_result(result)

indexed_bundle = all_connectors.with_callback(auto_index)
```

### Linking fetch parameters to the catalog

The `Namespace("fred")` annotation on `series_id` above does more than document intent. It appears in the connector's JSON Schema (`connector.param_schema`):

```json
{
  "properties": {
    "series_id": { "type": "string", "namespace": "fred" }
  }
}
```

This completes the loop: the enumerator populates the `fred` namespace; the `Namespace("fred")` annotation tells AI agents and downstream tools to query that namespace when they need valid values for `series_id` before calling the fetch connector.

---

## Persistent Storage

`InMemoryCatalogStore` is useful for development. For production, swap in a persistent store:

```python
from supabase import create_client
from plotwise_data import LiteLLMEmbeddingProvider, SeriesCatalog, SupabaseCatalogStore

client = create_client("https://your-project.supabase.co", "...")

catalog = SeriesCatalog(
    SupabaseCatalogStore(client, vector_dim=1536),
    embeddings=LiteLLMEmbeddingProvider(model="text-embedding-3-small", dimension=1536),
)
```

---

## Related Packages

- **[plotwise-agents](../plotwise_agents)** — Build AI agents that use these connectors to discover, fetch, and analyze data automatically.

## License

Apache 2.0
