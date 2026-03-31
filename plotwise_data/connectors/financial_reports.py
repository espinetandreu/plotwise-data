"""Financial Reports source: official SDK for company filings and metadata."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from plotwise_data.connector import Connectors, connector
from plotwise_data.result import Provenance, Result


def _to_dict(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, list):
        return [_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _to_dict(v) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return str(obj)


def _to_hashable_cell(x: Any) -> Any:
    if x is None:
        return x
    if isinstance(x, (list, tuple)):
        return ",".join(str(v) for v in x)
    if isinstance(x, dict):
        return str(x)
    if hasattr(x, "__iter__") and not isinstance(x, (str, bytes)):
        try:
            return ",".join(str(v) for v in x)
        except (TypeError, ValueError):
            return str(x)
    return x


def _flatten_unhashable_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        sample = result[col].dropna()
        if len(sample) == 0:
            continue
        first = sample.iloc[0]
        if isinstance(first, (list, tuple, dict)) or (
            hasattr(first, "__iter__") and not isinstance(first, (str, bytes))
        ):
            result[col] = result[col].apply(_to_hashable_cell)
    return result


def _normalize_to_dataframe(data: Any, max_level: int = 2) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    raw = _to_dict(data)
    if isinstance(raw, dict) and "results" in raw:
        records = raw["results"]
    elif isinstance(raw, list):
        records = raw
    elif isinstance(raw, dict):
        records = [raw]
    else:
        return pd.DataFrame()
    if not records:
        return pd.DataFrame()
    df = pd.json_normalize(records, max_level=max_level)
    return _flatten_unhashable_columns(df)


def _normalize_params(params: dict) -> dict:
    result: Dict[str, Any] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, list):
            result[k] = ",".join(str(x) for x in v)
        else:
            result[k] = v
    return result


class FinancialReportsFetchParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    operation: str = Field(
        ...,
        description="SDK operation key, e.g. companies.list, filings.markdown_retrieve",
    )


@connector(tags=["financial_reports"])
async def financial_reports_fetch(params: FinancialReportsFetchParams, *, api_key: str) -> Result:
    """Financial Reports API: companies, filings, filing types, categories, languages, ISIC, countries, sources."""
    raw = params.model_dump()
    raw.update(params.model_extra or {})
    operation = raw.pop("operation")
    call_params = _normalize_params(raw)

    try:
        from financial_reports_generated_client import FinancialReports
    except ImportError as e:
        raise ImportError(
            "financial-reports-generated-client is required. "
            "Install with: pip install financial-reports-generated-client"
        ) from e

    async with FinancialReports(api_key=api_key) as client:
        if operation == "companies.list":
            resp = await client.companies.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "companies.retrieve":
            resp = await client.companies.retrieve(id=call_params["id"])
        elif operation == "filings.list":
            resp = await client.filings.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "filings.retrieve":
            resp = await client.filings.retrieve(id=call_params["id"])
        elif operation == "filings.markdown_retrieve":
            text = await client.filings.markdown_retrieve(id=call_params["id"])
            content = (
                text
                if isinstance(text, str)
                else (text.decode() if isinstance(text, bytes) else str(text or ""))
            )
            df = pd.DataFrame([{"markdown_content": content}])
            return Result.from_dataframe(
                df,
                Provenance(source="financial_reports", params=params.model_dump()),
            )
        elif operation == "filing_types.list":
            resp = await client.filing_types.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "filing_types.retrieve":
            resp = await client.filing_types.retrieve(id=call_params["id"])
        elif operation == "filing_categories.list":
            resp = await client.filing_categories.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "filing_categories.retrieve":
            resp = await client.filing_categories.retrieve(id=call_params["id"])
        elif operation == "languages.list":
            resp = await client.languages.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "languages.retrieve":
            resp = await client.languages.retrieve(id=call_params["id"])
        elif operation == "isic_classes.list":
            resp = await client.isic.isic_classes_list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "isic_classes.retrieve":
            resp = await client.isic.isic_classes_retrieve(id=call_params["id"])
        elif operation == "isic_divisions.list":
            resp = await client.isic.isic_divisions_list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "isic_divisions.retrieve":
            resp = await client.isic.isic_divisions_retrieve(id=call_params["id"])
        elif operation == "isic_groups.list":
            resp = await client.isic.isic_groups_list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "isic_groups.retrieve":
            resp = await client.isic.isic_groups_retrieve(id=call_params["id"])
        elif operation == "isic_sections.list":
            resp = await client.isic.isic_sections_list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "isic_sections.retrieve":
            resp = await client.isic.isic_sections_retrieve(id=call_params["id"])
        elif operation == "countries.list":
            resp = await client.countries.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "countries.retrieve":
            resp = await client.countries.retrieve(id=call_params["id"])
        elif operation == "sources.list":
            resp = await client.sources.list(
                **{k: v for k, v in call_params.items() if v is not None}
            )
        elif operation == "sources.retrieve":
            resp = await client.sources.retrieve(id=call_params["id"])
        else:
            raise ValueError(f"Unknown operation: {operation}")

    df = _normalize_to_dataframe(resp)
    return Result.from_dataframe(
        df,
        Provenance(source="financial_reports", params=params.model_dump()),
    )


CONNECTORS = Connectors([financial_reports_fetch])
