"""Data source connectors and env-var-based factory.

Each connector module exports a ``CONNECTORS`` constant.  The
:func:`build_connectors_from_env` factory composes them from environment
variables — used by both the app and the sandbox so the composition
logic is defined once.
"""

from __future__ import annotations

import os
from typing import Any

from plotwise_data.connector import Connectors

def build_connectors_from_env(
    *,
    env: dict[str, Any] | None = None,
) -> Connectors:
    """Build connectors from environment variables.

    Pass *env* to override ``os.environ`` (useful for testing).
    """
    from plotwise_data.connectors.fred import CONNECTORS as FRED
    from plotwise_data.connectors.sdmx import CONNECTORS as SDMX
    from plotwise_data.connectors.fmp import CONNECTORS as FMP
    from plotwise_data.connectors.polymarket import CONNECTORS as POLYMARKET
    from plotwise_data.connectors.sec_edgar import CONNECTORS as SEC_EDGAR

    _env = env if env is not None else os.environ

    fred_key = _env.get("FRED_API_KEY")
    if not fred_key:
        raise ValueError("FRED_API_KEY is not configured")
    result = FRED.bind_deps(api_key=fred_key) + SDMX

    fmp_key = _env.get("FMP_API_KEY")
    if not fmp_key:
        raise ValueError("FMP_API_KEY is not configured")
    result = result + FMP.bind_deps(api_key=fmp_key)

    eod_key = _env.get("EODHD_API_KEY")
    if eod_key:
        from plotwise_data.connectors.eodhd import CONNECTORS as EODHD
        result = result + EODHD.bind_deps(api_key=eod_key)

    result = result + POLYMARKET

    ibkr_base = _env.get("IBKR_WEB_API_BASE_URL")
    if ibkr_base:
        from plotwise_data.connectors.ibkr import CONNECTORS as IBKR
        result = result + IBKR.bind_deps(base_url=ibkr_base)

    result = result + SEC_EDGAR

    fr_key = _env.get("FINANCIAL_REPORTS_API_KEY")
    if fr_key:
        from plotwise_data.connectors.financial_reports import CONNECTORS as FR
        result = result + FR.bind_deps(api_key=fr_key)

    return result
