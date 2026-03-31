"""IBKR source: Client Portal gateway (history, secdef, scanner)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from plotwise_data.connector import Connectors, connector
from plotwise_data.transport.http import HttpClient
from plotwise_data.result import Provenance, Result


class IbkrFetchParams(BaseModel):
    model_config = ConfigDict(extra="allow")

    endpoint: Literal[
        "history",
        "secdef_search",
        "secdef_details",
        "scanner_params",
        "scanner_run",
    ] = Field(..., description="IBKR gateway sub-endpoint")


def _make_http(base_url: str) -> HttpClient:
    return HttpClient(base_url, timeout=20.0, verify_ssl=False)


def _raise_http_error(exc: httpx.HTTPStatusError) -> None:
    sc = exc.response.status_code
    if sc in (401, 403):
        raise ValueError("IBKR session is not authenticated.") from exc
    if sc == 404:
        raise ValueError("IBKR endpoint not found.") from exc
    if sc == 429:
        raise ValueError("IBKR rate limit exceeded.") from exc
    raise ValueError(f"IBKR request failed ({sc}): {exc.response.text}") from exc


def _normalize_scanner_params(payload: Dict[str, Any]) -> pd.DataFrame:
    scan_types: Dict[str, List[str]] = {}
    for item in payload.get("scan_type_list", []):
        code = item.get("code", "")
        for instrument in item.get("instruments", []):
            scan_types.setdefault(instrument, []).append(code)
    locations: Dict[str, List[str]] = {}
    for item in payload.get("location_tree", []):
        locs = [loc.get("code", "") for loc in item.get("locations", []) if loc.get("code")]
        locations[item.get("type", "")] = locs
    rows: list[dict[str, Any]] = []
    for instrument in payload.get("instrument_list", []):
        itype = instrument.get("type", "")
        rows.append(
            {
                "instrument": itype,
                "instrument_name": instrument.get("display_name", ""),
                "location_codes": ",".join(locations.get(itype, [])[:50]),
                "scan_codes": ",".join(scan_types.get(itype, [])[:50]),
                "filter_groups": ",".join(instrument.get("filters", [])[:30]),
            }
        )
    return pd.DataFrame(rows)


@connector(tags=["ibkr"])
async def ibkr_fetch(params: IbkrFetchParams, *, base_url: str) -> Result:
    """IBKR Client Portal API (history, secdef_search, secdef_details, scanner_params, scanner_run)."""
    http = _make_http(base_url)
    raw = params.model_dump()
    raw.update(params.model_extra or {})
    ep = raw.pop("endpoint")
    ep_params = {k: v for k, v in raw.items() if v is not None}

    try:
        match ep:
            case "history":
                response = await http.request("GET", "/iserver/marketdata/history", params=ep_params)
                response.raise_for_status()
                payload = response.json()
                rows = payload.get("data", [])
                df = pd.DataFrame(rows)
                if df.empty:
                    raise ValueError(f"No historical data for conid={ep_params.get('conid')}.")
                df["datetime"] = pd.to_datetime(df["t"], unit="ms", errors="coerce")

            case "secdef_search":
                response = await http.request("GET", "/iserver/secdef/search", params=ep_params)
                response.raise_for_status()
                payload = response.json()
                df = pd.DataFrame(payload if isinstance(payload, list) else [payload])
                if df.empty:
                    raise ValueError(f"No contract matches for symbol='{ep_params.get('symbol', '')}'.")

            case "secdef_details":
                conids = ep_params["conids"]
                if len(conids) > 200:
                    raise ValueError("Max 200 conids per request.")
                response = await http.request(
                    "GET",
                    "/trsrv/secdef",
                    params={"conids": ",".join(str(c) for c in conids)},
                )
                response.raise_for_status()
                df = pd.DataFrame(response.json().get("secdef", []))
                if df.empty:
                    raise ValueError("No contract details returned.")

            case "scanner_params":
                response = await http.request("GET", "/iserver/scanner/params")
                response.raise_for_status()
                df = _normalize_scanner_params(response.json())
                if df.empty:
                    raise ValueError("No scanner params returned.")

            case "scanner_run":
                p = dict(ep_params)
                filter_code = p.pop("filter_code", None)
                filter_value = p.pop("filter_value", None)
                body = {
                    "instrument": p["instrument"],
                    "location": p["location"],
                    "type": p["scan_type"],
                    "filter": [],
                }
                if filter_code is not None and filter_value is not None:
                    body["filter"] = [{"code": filter_code, "value": filter_value}]
                response = await http.request("POST", "/iserver/scanner/run", json=body)
                response.raise_for_status()
                payload = response.json()
                rows = payload.get("contracts", payload) if isinstance(payload, dict) else payload
                df = pd.DataFrame(rows if isinstance(rows, list) else [payload])
                if df.empty:
                    raise ValueError("Scanner returned no results.")

            case _:
                raise ValueError(f"Unknown endpoint: {ep}")

    except httpx.ConnectError as exc:
        raise ValueError("Unable to connect to IBKR gateway.") from exc
    except httpx.TimeoutException as exc:
        raise ValueError("IBKR gateway request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        _raise_http_error(exc)

    return Result.from_dataframe(
        df,
        Provenance(source="ibkr", params=dict(params.model_dump())),
    )


CONNECTORS = Connectors([ibkr_fetch])
