from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from bond_analyzer.bcs_client import BcsApiError


@dataclass
class PortfolioPageState:
    profile_ids: list[str]
    profile_names: dict[str, str]
    accounts: list[str]
    account_label: str
    portfolio_raw: pd.DataFrame
    positions: pd.DataFrame
    cash: pd.DataFrame
    portfolio: pd.DataFrame
    bond_portfolio: pd.DataFrame
    stock_portfolio: pd.DataFrame
    other_portfolio: pd.DataFrame
    cash_summary: pd.DataFrame
    bond_universe: pd.DataFrame
    share_universe: pd.DataFrame
    total_securities_value: float
    total_cash_value: float
    total_portfolio_value: float
    total_bond_value: float
    total_stock_value: float
    total_other_value: float
    total_pl: float
    bondization_payloads: dict[str, dict[str, pd.DataFrame]]
    bond_preload_status: pd.DataFrame
    bond_preload_warnings: pd.DataFrame
    reconciliation_warnings: pd.DataFrame
    reconciliation_logs: pd.DataFrame
    rating_source_mode: str
    rating_status_message: str | None
    rating_warnings: pd.DataFrame
    instrument_registry: pd.DataFrame
    instrument_registry_meta: dict[str, Any]
    instrument_registry_warnings: pd.DataFrame


def build_workspace_title(state: PortfolioPageState) -> str:
    if not state.accounts:
        accounts_part = "общий snapshot"
    else:
        accounts_part = f"{len(state.accounts)} счетов" if len(state.accounts) != 1 else f"счет #{state.accounts[0]}"
    profiles_part = f"{len(state.profile_ids)} API-ключей"
    return f"BCS Workspace: {accounts_part}, {profiles_part}"


def load_combined_portfolio_snapshots(
    profile_ids: list[str],
    snapshot_loader: Callable[[str], pd.DataFrame],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    frames: list[pd.DataFrame] = []
    loaded_profile_ids: list[str] = []
    errors: list[str] = []

    for profile_id in profile_ids:
        try:
            frame = snapshot_loader(profile_id)
        except BcsApiError as err:
            errors.append(f"{profile_id}: {err}")
            continue

        if frame.empty:
            continue

        loaded_profile_ids.append(profile_id)
        frames.append(frame)

    if not frames:
        return pd.DataFrame(), loaded_profile_ids, errors

    combined = pd.concat(frames, ignore_index=True, sort=False)
    priority_map = {profile_id: idx for idx, profile_id in enumerate(profile_ids)}
    combined["profile_priority"] = combined.get("credential_profile_id", pd.Series(index=combined.index, dtype="object")).map(priority_map).fillna(9999)

    dedup_keys = [column for column in ["account", "type", "ticker", "instrumentType", "currency", "board"] if column in combined.columns]
    if dedup_keys:
        combined = combined.sort_values(dedup_keys + ["profile_priority"], ascending=True, na_position="last")
        combined = combined.drop_duplicates(subset=dedup_keys, keep="first")

    return combined.drop(columns=["profile_priority"], errors="ignore").reset_index(drop=True), loaded_profile_ids, errors


def load_stock_metadata_for_profiles(
    profile_ids: list[str],
    tickers: tuple[str, ...],
    metadata_loader: Callable[[str, tuple[str, ...]], pd.DataFrame],
) -> pd.DataFrame:
    return _load_first_available_profile_frame(profile_ids, tickers, metadata_loader)


def load_bcs_instrument_metadata_for_profiles(
    profile_ids: list[str],
    tickers: tuple[str, ...],
    metadata_loader: Callable[[str, tuple[str, ...]], pd.DataFrame],
) -> pd.DataFrame:
    return _load_first_available_profile_frame(profile_ids, tickers, metadata_loader)


def _load_first_available_profile_frame(
    profile_ids: list[str],
    tickers: tuple[str, ...],
    metadata_loader: Callable[[str, tuple[str, ...]], pd.DataFrame],
) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()

    for profile_id in profile_ids:
        try:
            meta = metadata_loader(profile_id, tickers)
        except BcsApiError:
            continue
        if not meta.empty:
            return meta
    return pd.DataFrame()
