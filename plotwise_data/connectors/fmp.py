"""FMP source: Financial Modeling Prep API connectors."""

from __future__ import annotations

import re
from typing import Annotated, Any, Dict

import pandas as pd
from pydantic import BaseModel, Field

from plotwise_data.connector import Connectors, Namespace, connector
from plotwise_data.transport.http import HttpClient
from plotwise_data.result import (
    Column,
    ColumnRole,
    OutputConfig,
    Provenance,
    Result,
)


def _make_http(api_key: str, base_url: str = "https://financialmodelingprep.com/stable") -> HttpClient:
    return HttpClient(base_url, query_params={"apikey": api_key})


# ---------------------------------------------------------------------------
# Shared fetch logic
# ---------------------------------------------------------------------------


async def _fmp_fetch(
    http: HttpClient,
    *,
    path: str,
    params: Dict[str, Any],
    op_name: str,
    output_config: OutputConfig | None = None,
) -> Result:
    """Shared FMP fetch: path template substitution, JSON extraction, Result building."""
    rendered = path
    query_params: Dict[str, Any] = {}

    for key, value in params.items():
        if value is None:
            continue
        placeholder = f"{{{key}}}"
        if placeholder in rendered:
            rendered = rendered.replace(placeholder, str(value))
        else:
            query_params[key] = value

    rendered = re.sub(r"\{[^}]+\}", "", rendered)

    response = await http.request("GET", f"/{rendered.lstrip('/')}", params=query_params or None)
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, dict):
        for key in ("historical", "data", "results"):
            if key in data and isinstance(data[key], list):
                df = pd.DataFrame(data[key])
                break
        else:
            df = pd.DataFrame([data])
    else:
        raise ValueError(f"Unexpected response type from FMP: {type(data)}")

    if df.empty:
        raise ValueError(f"No data returned from FMP endpoint '{op_name}'")

    prov = Provenance(source=op_name, params=dict(params))

    if output_config is not None:
        return output_config.build_table_result(df, provenance=prov, params=dict(params))
    return Result.from_dataframe(df, prov)


# ---------------------------------------------------------------------------
# Parameter models
# ---------------------------------------------------------------------------


class FmpSymbolParams(BaseModel):
    symbol: Annotated[str, Namespace("fmp_symbols")] = Field(
        ..., description="Stock ticker symbol (e.g. AAPL)"
    )


class FmpFinancialStatementParams(BaseModel):
    symbol: Annotated[str, Namespace("fmp_symbols")] = Field(
        ..., description="Stock ticker symbol (e.g. AAPL)"
    )
    period: str = Field(default="annual", description="Reporting period (annual or quarter)")
    limit: int = Field(default=5, description="Maximum number of periods to return")


class FmpHistoricalPricesParams(BaseModel):
    symbol: Annotated[str, Namespace("fmp_symbols")] = Field(
        ..., description="Stock ticker symbol (e.g. AAPL)"
    )
    from_date: str | None = Field(default=None, alias="from", description="Start date (YYYY-MM-DD)")
    to_date: str | None = Field(default=None, alias="to", description="End date (YYYY-MM-DD)")

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Output configs
# ---------------------------------------------------------------------------

COMPANY_PROFILE_OUTPUT = OutputConfig(
    columns=[
        Column(name="symbol"),
        Column(name="companyName"),
        Column(name="price", dtype="numeric"),
        Column(name="marketCap", dtype="numeric"),
        Column(name="beta", dtype="numeric"),
        Column(name="exchange"),
        Column(name="currency"),
        Column(name="sector"),
        Column(name="industry"),
        Column(name="country"),
        Column(name="fullTimeEmployees", dtype="numeric"),
        Column(name="ceo"),
        Column(name="description"),
        Column(name="website"),
        Column(name="ipoDate"),
    ]
)

INCOME_STATEMENT_OUTPUT = OutputConfig(
    columns=[
        Column(name="date", dtype="datetime"),
        Column(name="symbol", role=ColumnRole.METADATA),
        Column(name="reportedCurrency", role=ColumnRole.METADATA),
        Column(name="revenue", dtype="numeric"),
        Column(name="costOfRevenue", dtype="numeric"),
        Column(name="grossProfit", dtype="numeric"),
        Column(name="operatingExpenses", dtype="numeric"),
        Column(name="operatingIncome", dtype="numeric"),
        Column(name="ebitda", dtype="numeric"),
        Column(name="netIncome", dtype="numeric"),
        Column(name="eps", dtype="numeric"),
        Column(name="epsDiluted", dtype="numeric"),
    ]
)

BALANCE_SHEET_OUTPUT = OutputConfig(
    columns=[
        Column(name="date", dtype="datetime"),
        Column(name="symbol", role=ColumnRole.METADATA),
        Column(name="totalAssets", dtype="numeric"),
        Column(name="totalLiabilities", dtype="numeric"),
        Column(name="totalStockholdersEquity", dtype="numeric"),
        Column(name="totalDebt", dtype="numeric"),
        Column(name="netDebt", dtype="numeric"),
        Column(name="cashAndCashEquivalents", dtype="numeric"),
        Column(name="*"),
    ]
)

HISTORICAL_PRICES_OUTPUT = OutputConfig(
    columns=[
        Column(name="date", dtype="date"),
        Column(name="open", dtype="numeric"),
        Column(name="high", dtype="numeric"),
        Column(name="low", dtype="numeric"),
        Column(name="close", dtype="numeric"),
        Column(name="adjClose", dtype="numeric"),
        Column(name="volume", dtype="numeric"),
        Column(name="change", dtype="numeric"),
        Column(name="changePercent", dtype="numeric"),
    ]
)

STOCK_QUOTE_OUTPUT = OutputConfig(
    columns=[
        Column(name="symbol"),
        Column(name="name"),
        Column(name="price", dtype="numeric"),
        Column(name="changesPercentage", dtype="numeric"),
        Column(name="change", dtype="numeric"),
        Column(name="dayLow", dtype="numeric"),
        Column(name="dayHigh", dtype="numeric"),
        Column(name="yearLow", dtype="numeric"),
        Column(name="yearHigh", dtype="numeric"),
        Column(name="marketCap", dtype="numeric"),
        Column(name="volume", dtype="numeric"),
        Column(name="avgVolume", dtype="numeric"),
        Column(name="pe", dtype="numeric"),
        Column(name="eps", dtype="numeric"),
    ]
)


# ---------------------------------------------------------------------------
# Connectors
# ---------------------------------------------------------------------------


@connector(output=COMPANY_PROFILE_OUTPUT, tags=["equity"])
async def fmp_company_profile(
    params: FmpSymbolParams,
    *,
    api_key: str,
    base_url: str = "https://financialmodelingprep.com/stable",
) -> Result:
    """Fetch company profile: name, sector, industry, market cap, CEO, employees, website."""
    http = _make_http(api_key, base_url)
    return await _fmp_fetch(
        http,
        path="profile",
        params={"symbol": params.symbol},
        op_name="fmp_company_profile",
        output_config=COMPANY_PROFILE_OUTPUT,
    )


@connector(output=INCOME_STATEMENT_OUTPUT, tags=["equity"])
async def fmp_income_statements(
    params: FmpFinancialStatementParams,
    *,
    api_key: str,
    base_url: str = "https://financialmodelingprep.com/stable",
) -> Result:
    """Fetch income statements: revenue, EBITDA, net income, EPS for multiple periods."""
    http = _make_http(api_key, base_url)
    return await _fmp_fetch(
        http,
        path="income-statement/{symbol}",
        params=params.model_dump(),
        op_name="fmp_income_statements",
        output_config=INCOME_STATEMENT_OUTPUT,
    )


@connector(output=BALANCE_SHEET_OUTPUT, tags=["equity"])
async def fmp_balance_sheet_statements(
    params: FmpFinancialStatementParams,
    *,
    api_key: str,
    base_url: str = "https://financialmodelingprep.com/stable",
) -> Result:
    """Fetch balance sheet: assets, liabilities, equity, debt, cash for multiple periods."""
    http = _make_http(api_key, base_url)
    return await _fmp_fetch(
        http,
        path="balance-sheet-statement/{symbol}",
        params=params.model_dump(),
        op_name="fmp_balance_sheet_statements",
        output_config=BALANCE_SHEET_OUTPUT,
    )


@connector(output=HISTORICAL_PRICES_OUTPUT, tags=["equity"])
async def fmp_historical_prices(
    params: FmpHistoricalPricesParams,
    *,
    api_key: str,
    base_url: str = "https://financialmodelingprep.com/stable",
) -> Result:
    """Fetch historical daily OHLCV price data with adjusted close and change metrics."""
    http = _make_http(api_key, base_url)
    p: Dict[str, Any] = {"symbol": params.symbol}
    if params.from_date:
        p["from"] = params.from_date
    if params.to_date:
        p["to"] = params.to_date
    return await _fmp_fetch(
        http,
        path="historical-price-full/{symbol}",
        params=p,
        op_name="fmp_historical_prices",
        output_config=HISTORICAL_PRICES_OUTPUT,
    )


@connector(output=STOCK_QUOTE_OUTPUT, tags=["equity"])
async def fmp_stock_quote(
    params: FmpSymbolParams,
    *,
    api_key: str,
    base_url: str = "https://financialmodelingprep.com/stable",
) -> Result:
    """Fetch real-time stock quote: price, volume, market cap, PE ratio, daily change."""
    http = _make_http(api_key, base_url)
    return await _fmp_fetch(
        http,
        path="quote/{symbol}",
        params={"symbol": params.symbol},
        op_name="fmp_stock_quote",
        output_config=STOCK_QUOTE_OUTPUT,
    )


CONNECTORS = Connectors(
    [
        fmp_company_profile,
        fmp_income_statements,
        fmp_balance_sheet_statements,
        fmp_historical_prices,
        fmp_stock_quote,
    ]
)
