"""SEC EDGAR source: company filings, financials, and insider transactions via edgartools."""

from __future__ import annotations

import asyncio
import functools
import os
import re
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from plotwise_data.connector import Connectors, connector
from plotwise_data.result import Provenance, Result

_SEC_EDGAR_USER_AGENT = os.getenv("SEC_EDGAR_USER_AGENT", "Plotwise plotwise@plotwise.io")


def _ensure_edgar_identity() -> None:
    from edgar.core import set_identity
    set_identity(os.getenv("EDGAR_IDENTITY", _SEC_EDGAR_USER_AGENT))


def _is_company_search_results(value: Any) -> bool:
    return (
        type(value).__name__ == "CompanySearchResults"
        and hasattr(value, "results")
        and hasattr(value, "__len__")
    )


def _resolve_company(identifier: str) -> Any:
    from edgar import find
    query = str(identifier).strip()
    if not query:
        raise ValueError("identifier is required")
    _ensure_edgar_identity()
    result = find(query)
    if result is None:
        raise ValueError(f"No SEC company found for '{query}'")
    return result


def _resolve_to_entity(identifier: str) -> Any:
    result = _resolve_company(identifier)
    if _is_company_search_results(result):
        if len(result) == 0:
            raise ValueError(f"No SEC company found for '{identifier}'")
        return result[0]
    return result


def _to_dataframe(value: Any) -> pd.DataFrame:
    if value is None:
        raise ValueError("No data returned")
    if isinstance(value, pd.DataFrame):
        return value
    if hasattr(value, "to_dataframe"):
        out = value.to_dataframe()
        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
    if hasattr(value, "to_pandas"):
        out = value.to_pandas()
        return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
    if hasattr(value, "data") and isinstance(value.data, pd.DataFrame):
        return value.data
    raise ValueError("Unsupported output type")


_DATE_COL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_OBJECT_REPR_RE = re.compile(r"^<[^>]+object at 0x[0-9a-f]+>\s*$", re.IGNORECASE)


def _period_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if _DATE_COL_RE.match(str(c))]


def _sanitize_detailed_statement_df(df: pd.DataFrame) -> pd.DataFrame:
    periods = _period_columns(df)
    if not periods:
        return df
    out = df.copy()
    for col in periods:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _is_useless_content(content: str) -> bool:
    if not content or len(content.strip()) < 2:
        return True
    if _OBJECT_REPR_RE.match(content.strip()):
        return True
    return False


def _serialize_value_to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, pd.DataFrame):
        if val.empty:
            return ""
        to_md = getattr(val, "to_markdown", None)
        out = to_md(index=False) if callable(to_md) else val.to_string()
        return _strip_ansi(out)
    if isinstance(val, str):
        return _strip_ansi(val.strip())
    return _strip_ansi(str(val).strip())


def _extract_obj_to_dataframe(obj: Any) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            val = getattr(obj, name)
        except Exception:
            continue
        if callable(val):
            continue
        content = _serialize_value_to_str(val)
        if content and not _is_useless_content(content):
            rows.append({"attribute": name, "content": content})
    return (
        pd.DataFrame(rows, columns=["attribute", "content"])
        if rows
        else pd.DataFrame(columns=["attribute", "content"])
    )


class SecEdgarFetchParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    endpoint: str = Field(
        ...,
        description="find_company | company_profile | income_statement | balance_sheet | cashflow_statement | search_filings | filings | company_facts | filing_document",
    )


class _SecEdgarEngine:
    """Dispatch logic for SEC EDGAR endpoints."""

    def _statement_from_single_filing(
        self,
        *,
        identifier: str,
        endpoint: Literal["income_statement", "balance_sheet", "cashflow_statement"],
        annual: bool,
        view: str,
    ) -> pd.DataFrame:
        entity = _resolve_to_entity(identifier)
        forms = ["10-K"] if annual else ["10-K", "10-Q"]
        filings = entity.get_filings(form=forms)
        if filings is None or len(filings) == 0:
            raise ValueError("No filings found")
        filing = filings[0]
        xbrl = filing.xbrl()
        if xbrl is None:
            raise ValueError("No XBRL data found")
        stmt_getter = {
            "income_statement": xbrl.statements.income_statement,
            "balance_sheet": xbrl.statements.balance_sheet,
            "cashflow_statement": xbrl.statements.cash_flow_statement,
        }[endpoint]
        statement = stmt_getter()
        df = _to_dataframe(statement.to_dataframe(view=view))
        return _sanitize_detailed_statement_df(df)

    def _statement_from_multi_filings(
        self,
        *,
        identifier: str,
        endpoint: Literal["income_statement", "balance_sheet", "cashflow_statement"],
        periods: int,
        annual: bool,
        view: str,
    ) -> pd.DataFrame:
        from edgar import MultiFinancials
        entity = _resolve_to_entity(identifier)
        forms = ["10-K"] if annual else ["10-K", "10-Q"]
        filings = entity.get_filings(form=forms)
        if filings is None or len(filings) == 0:
            raise ValueError("No filings found")
        selected = filings.head(max(int(periods), 1))
        multi = MultiFinancials.extract(selected)
        method = {
            "income_statement": multi.income_statement,
            "balance_sheet": multi.balance_sheet,
            "cashflow_statement": multi.cashflow_statement,
        }[endpoint]
        df = _to_dataframe(method(view=view))
        return _sanitize_detailed_statement_df(df)

    async def _handle_statement(
        self,
        *,
        endpoint: Literal["income_statement", "balance_sheet", "cashflow_statement"],
        identifier: str,
        periods: int = 4,
        annual: bool = True,
        view: str = "summary",
    ) -> pd.DataFrame:
        if str(view).lower() == "detailed":
            return await asyncio.to_thread(
                self._statement_from_single_filing,
                identifier=identifier, endpoint=endpoint, annual=annual, view=view,
            )
        return await asyncio.to_thread(
            self._statement_from_multi_filings,
            identifier=identifier, endpoint=endpoint, periods=periods, annual=annual, view=view,
        )

    _handle_income_statement = functools.partialmethod(_handle_statement, endpoint="income_statement")
    _handle_balance_sheet = functools.partialmethod(_handle_statement, endpoint="balance_sheet")
    _handle_cashflow_statement = functools.partialmethod(_handle_statement, endpoint="cashflow_statement")

    async def _handle_find_company(self, identifier: str, **kwargs: Any) -> pd.DataFrame:
        result = await asyncio.to_thread(_resolve_company, identifier)
        if _is_company_search_results(result):
            df = result.results.copy()
            if "company" in df.columns and "name" not in df.columns:
                df = df.rename(columns={"company": "name"})
            return df
        entity = result
        tickers = getattr(entity, "tickers", None) or []
        return pd.DataFrame([{
            "ticker": tickers[0] if tickers else "",
            "cik": str(getattr(entity, "cik", "")).zfill(10),
            "name": getattr(entity, "name", ""),
        }])

    async def _handle_company_profile(self, identifier: str, **kwargs: Any) -> pd.DataFrame:
        entity = await asyncio.to_thread(_resolve_to_entity, identifier)
        tickers = getattr(entity, "tickers", None) or []
        return pd.DataFrame([{
            "name": getattr(entity, "name", ""),
            "cik": str(getattr(entity, "cik", "")).zfill(10),
            "ticker": tickers[0] if tickers else "",
            "industry": getattr(entity, "industry", ""),
            "sic": getattr(entity, "sic", ""),
            "fiscal_year_end": getattr(entity, "fiscal_year_end", ""),
        }])

    async def _handle_search_filings(
        self, query: str, forms: Optional[List[str]] = None,
        start_date: Optional[str] = None, end_date: Optional[str] = None,
        limit: int = 20, **kwargs: Any,
    ) -> pd.DataFrame:
        from edgar import search_filings
        if not str(query).strip():
            raise ValueError("Search query is required")
        _ensure_edgar_identity()
        results = await asyncio.to_thread(
            search_filings, query, forms=forms, start_date=start_date,
            end_date=end_date, limit=max(int(limit), 1),
        )
        rows = [
            {"form": r.form, "company": r.company, "filed": r.filed,
             "accession": r.accession_number, "cik": r.cik}
            for r in getattr(results, "results", [])
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["form", "company", "filed", "accession", "cik"])

    async def _handle_filings(
        self, identifier: Optional[str] = None, form: Optional[str] = None,
        filing_date: Optional[str] = None, limit: int = 20, **kwargs: Any,
    ) -> pd.DataFrame:
        from edgar import get_filings
        _ensure_edgar_identity()
        filings = (
            (await asyncio.to_thread(_resolve_to_entity, identifier)).get_filings(form=form, filing_date=filing_date)
            if identifier
            else await asyncio.to_thread(get_filings, form=form, filing_date=filing_date)
        )
        if filings is None:
            return pd.DataFrame(columns=["form", "filing_date", "accession_number"])
        df = await asyncio.to_thread(filings.head(max(int(limit), 1)).to_pandas)
        if "accession_no" in df.columns and "accession_number" not in df.columns:
            df = df.rename(columns={"accession_no": "accession_number"})
        return df

    async def _handle_company_facts(self, identifier: str, **kwargs: Any) -> pd.DataFrame:
        entity = await asyncio.to_thread(_resolve_to_entity, identifier)
        facts = await asyncio.to_thread(entity.get_facts)
        if facts is None:
            raise ValueError("No company facts found")
        return await asyncio.to_thread(facts.to_pandas)

    async def _handle_filing_document(self, accession_number: str, **kwargs: Any) -> pd.DataFrame:
        from edgar import get_by_accession_number
        accession = str(accession_number).strip()
        if not accession:
            raise ValueError("accession_number is required")
        _ensure_edgar_identity()
        filing = await asyncio.to_thread(get_by_accession_number, accession)
        if filing is None:
            raise ValueError(f"Filing not found: {accession}")
        obj = None
        try:
            obj = await asyncio.to_thread(filing.obj)
        except Exception:
            pass
        if obj is not None:
            df = _extract_obj_to_dataframe(obj)
            if not df.empty:
                return df
        markdown = await asyncio.to_thread(filing.markdown)
        if not str(markdown).strip():
            raise ValueError("No content available for this filing")
        return pd.DataFrame([{"markdown_content": str(markdown)}])

    async def dispatch(self, endpoint: str, **params: Any) -> pd.DataFrame:
        handler = getattr(self, f"_handle_{endpoint}", None)
        if handler is None:
            raise ValueError(f"Unknown endpoint: {endpoint}")
        return await handler(**params)


_SEC_EDGAR_ENGINE = _SecEdgarEngine()


@connector(tags=["sec_edgar"])
async def sec_edgar_fetch(params: SecEdgarFetchParams) -> Result:
    """SEC EDGAR company filings, financials, and insider transactions via edgartools.

    Endpoints: find_company, company_profile, income_statement, balance_sheet,
    cashflow_statement, search_filings, filings, company_facts, filing_document.
    """
    raw = params.model_dump()
    raw.update(params.model_extra or {})
    ep = raw.pop("endpoint")
    df = await _SEC_EDGAR_ENGINE.dispatch(ep, **raw)
    return Result.from_dataframe(
        df,
        Provenance(source="sec_edgar", params=params.model_dump()),
    )


CONNECTORS = Connectors([sec_edgar_fetch])
