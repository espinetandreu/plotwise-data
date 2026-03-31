"""SDMX source: typed connector for fetching SDMX series data."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Dict

from urllib.parse import quote

import pandas as pd
import sdmx as sdmx_lib
from pydantic import BaseModel, Field, field_validator
from requests.exceptions import HTTPError

from plotwise_data.catalog.models import code_token as _code_token, normalize_code
from plotwise_data.connector import Connectors, connector
from plotwise_data.result import Column, ColumnRole, OutputConfig, Provenance, Result


# ---------------------------------------------------------------------------
# Parameter models
# ---------------------------------------------------------------------------


class SdmxFetchParams(BaseModel):
    """Parameters for fetching SDMX series data."""

    dataset_key: str = Field(..., description="Dataset identifier with agency prefix (e.g. ECB-YC)")
    series_key: str = Field(..., description="Dot-separated dimension values identifying the series")
    start_period: str | None = Field(default=None, description="Start period filter (e.g. 2020-01)")
    end_period: str | None = Field(default=None, description="End period filter (e.g. 2024-12)")

    @field_validator("dataset_key")
    @classmethod
    def _dataset_key(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("dataset_key must be non-empty")
        if "-" not in stripped:
            raise ValueError("dataset_key must include agency prefix, e.g. 'ECB-YC'")
        return stripped

    @field_validator("series_key")
    @classmethod
    def _series_key(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("series_key must be non-empty")
        return stripped


# ---------------------------------------------------------------------------
# Output config
# ---------------------------------------------------------------------------


def _sdmx_fetch_output(namespace: str) -> OutputConfig:
    """Tabular schema for one dataset; KEY carries catalog namespace."""
    return OutputConfig(
        columns=[
            Column(
                name="key",
                role=ColumnRole.KEY,
                param_key="series_key",
                namespace=namespace,
            ),
            Column(name="TIME_PERIOD", dtype="datetime", role=ColumnRole.DATA),
            Column(name="series_key", role=ColumnRole.DATA),
            Column(name="value", dtype="numeric", role=ColumnRole.DATA),
        ]
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def institution_source_from_dataset_key(dataset_key: str) -> str:
    agency, _ = dataset_key.split("-", 1)
    a = agency.strip().upper()
    if a == "ESTAT":
        return "eurostat"
    return agency.strip().lower()


def sdmx_namespace_from_dataset_key(dataset_key: str) -> str:
    """Catalog namespace for one SDMX dataset (``sdmx_<tokenized_dataset>``)."""
    return normalize_code(f"sdmx_{_code_token(dataset_key)}")


@contextmanager
def _sdmx_client(agency_id: str):
    client = sdmx_lib.Client(agency_id)
    try:
        yield client
    finally:
        if hasattr(client, "session") and hasattr(client.session, "close"):
            client.session.close()


def _build_sdmx_dataset_url(agency_id: str, dataset_id: str) -> str | None:
    normalized = agency_id.upper()
    encoded = quote(dataset_id, safe="")
    if normalized == "ECB":
        return f"https://data.ecb.europa.eu/data/datasets/{encoded}"
    if normalized == "ESTAT":
        return (
            f"https://ec.europa.eu/eurostat/databrowser/view/{encoded}"
            "/default/table?lang=en"
        )
    if normalized == "IMF":
        return f"https://data.imf.org/?sk={encoded}"
    return None


@connector(tags=["sdmx"])
async def sdmx_fetch(params: SdmxFetchParams) -> Result:
    """Fetch SDMX series data by dataset_key (e.g. ECB-YC) and series_key.

    Returns time series with key, TIME_PERIOD, series_key, and value columns.
    """
    dataset_key = params.dataset_key
    series_key = params.series_key
    start_period = params.start_period
    end_period = params.end_period

    agency_id, dataset_id = dataset_key.split("-", 1)

    with _sdmx_client(agency_id) as client:
        try:
            msg = await asyncio.to_thread(
                client.get,
                resource_type="data",
                resource_id=dataset_id,
                key=series_key,
                params={"startPeriod": start_period, "endPeriod": end_period},
            )
        except HTTPError as exc:
            text = getattr(exc.response, "text", str(exc))
            raise ValueError(
                f"Upstream request failed ({exc.response.status_code}): {text}. "
                "Validate the series_key against the codelists using sdmx_inspect."
            ) from exc
        except Exception as exc:
            raise ValueError(f"Failed to fetch {dataset_id}: {exc}") from exc

    raw = sdmx_lib.to_pandas(msg.data)
    if isinstance(raw, pd.Series):
        df = raw.rename("value").to_frame().reset_index()
    else:
        df = pd.DataFrame(raw).reset_index()
    if df.empty:
        raise ValueError("No data returned for requested series.")

    if "value" not in df.columns:
        value_columns = [col for col in df.columns if col not in {"TIME_PERIOD"}]
        if len(value_columns) != 1:
            raise ValueError("Unable to determine SDMX value column")
        df = df.rename(columns={value_columns[0]: "value"})

    key_columns = [col for col in df.columns if col not in {"TIME_PERIOD", "value"}]
    if not key_columns:
        raise ValueError("Unable to determine SDMX series dimensions for series_key")
    df["series_key"] = df[key_columns].astype(str).agg(".".join, axis=1)
    df["key"] = series_key
    long_df = df[["key", "TIME_PERIOD", "series_key", "value"]]

    additional_metadata: list[Dict[str, str]] = []
    series_url = _build_sdmx_dataset_url(agency_id, dataset_id)
    if series_url:
        additional_metadata.append({"name": "series_url", "value": series_url})

    prov = Provenance(
        source="sdmx",
        params={
            "dataset_key": dataset_key,
            "series_key": series_key,
            "start_period": start_period,
            "end_period": end_period,
        },
        properties={"metadata": additional_metadata} if additional_metadata else {},
    )
    ns = sdmx_namespace_from_dataset_key(dataset_key)
    return _sdmx_fetch_output(ns).build_table_result(
        long_df,
        provenance=prov,
        params=params.model_dump(),
    )


CONNECTORS = Connectors([sdmx_fetch])
