from __future__ import annotations

from typing import Any

import pandas as pd

from bond_analyzer.moex_client import MoexIssClient
from bond_analyzer.smartlab_client import SmartlabRatingsClient


def fetch_bonds_snapshot() -> pd.DataFrame:
    return MoexIssClient().fetch_bonds_snapshot()


def fetch_shares_snapshot() -> pd.DataFrame:
    return MoexIssClient().fetch_shares_snapshot()


def fetch_zcyc_snapshot(date: str | None = None) -> pd.DataFrame:
    return MoexIssClient().fetch_zcyc_securities(date=date)


def fetch_bondization(secid: str) -> dict[str, pd.DataFrame]:
    return MoexIssClient().fetch_bondization(secid)


def fetch_security_dividends(secid: str) -> pd.DataFrame:
    return MoexIssClient().fetch_security_dividends(secid)


def fetch_security_indices(secid: str) -> pd.DataFrame:
    return MoexIssClient().fetch_security_indices(secid)


def fetch_security_archive_info(secid: str) -> dict[str, Any]:
    return MoexIssClient().fetch_security_archive_info(secid)


def fetch_security_reference(identifier: str) -> dict[str, Any]:
    return MoexIssClient().resolve_security_reference(identifier)


def fetch_security_price_history(secid: str, *, market: str, date_from: str, date_to: str) -> pd.DataFrame:
    return MoexIssClient().fetch_security_price_history(secid, market=market, date_from=date_from, date_to=date_to)


def fetch_public_credit_ratings(identifiers: list[str]) -> pd.DataFrame:
    return MoexIssClient().fetch_public_credit_ratings(identifiers)


def fetch_smartlab_bond_details(identifier: str) -> dict[str, Any]:
    return SmartlabRatingsClient().fetch_bond_details(identifier)
