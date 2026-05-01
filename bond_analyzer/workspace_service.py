from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from bond_analyzer.moex_client import IssApiError
from bond_analyzer.rating_engine import RATING_SOURCE_MODE_AUTO, RATING_SOURCE_MODE_MOEX, RATING_SOURCE_MODE_SMARTLAB
from bond_analyzer.workspace_builder import WorkspaceBuildDeps
from bond_analyzer.workspace_context import PortfolioPageState, load_combined_portfolio_snapshots


@dataclass
class WorkspaceSnapshotRequest:
    profile_ids: list[str]


@dataclass
class WorkspaceSnapshotResult:
    requested_profile_ids: list[str]
    portfolio_raw: pd.DataFrame
    loaded_profile_ids: list[str]
    snapshot_errors: list[str]

    @property
    def account_options(self) -> list[str]:
        if self.portfolio_raw.empty:
            return []
        return sorted(
            self.portfolio_raw.get("account", pd.Series(dtype="object")).dropna().astype(str).unique().tolist()
        )

    @property
    def effective_profile_ids(self) -> list[str]:
        return self.loaded_profile_ids or self.requested_profile_ids


@dataclass
class WorkspaceSessionRequest:
    snapshot_result: WorkspaceSnapshotResult
    selected_accounts: list[str]
    profiles_by_id: dict[str, Any]
    imported_reports: dict[str, pd.DataFrame]
    rating_source_mode: str
    horizon_days: int


@dataclass
class WorkspaceSessionResult:
    state: PortfolioPageState
    bondization_fetcher: Any
    upcoming_payments: pd.DataFrame
    payment_summary: pd.DataFrame
    moex_cci_ratings: pd.DataFrame
    rating_status_message: str | None


def load_workspace_snapshots(
    request: WorkspaceSnapshotRequest,
    *,
    snapshot_loader: Callable[[str], pd.DataFrame],
) -> WorkspaceSnapshotResult:
    portfolio_raw, loaded_profile_ids, snapshot_errors = load_combined_portfolio_snapshots(
        request.profile_ids,
        snapshot_loader,
    )
    return WorkspaceSnapshotResult(
        requested_profile_ids=list(request.profile_ids),
        portfolio_raw=portfolio_raw,
        loaded_profile_ids=loaded_profile_ids,
        snapshot_errors=snapshot_errors,
    )


def build_workspace_session(
    request: WorkspaceSessionRequest,
    *,
    workspace_builder_deps: WorkspaceBuildDeps,
    workspace_state_builder: Callable[..., PortfolioPageState],
    moex_cci_loader: Callable[[tuple[str, ...]], pd.DataFrame],
    moex_cci_prepare: Callable[[pd.DataFrame], pd.DataFrame],
    make_bondization_fetcher: Callable[[dict[str, dict[str, pd.DataFrame]]], Any],
    upcoming_payments_builder: Callable[[PortfolioPageState, Any, int], pd.DataFrame],
    payment_summary_builder: Callable[[pd.DataFrame], pd.DataFrame],
    payment_summary_applier: Callable[[PortfolioPageState, pd.DataFrame], None],
) -> WorkspaceSessionResult:
    moex_cci_ratings = pd.DataFrame()
    rating_status_message: str | None = None
    if request.rating_source_mode in {RATING_SOURCE_MODE_AUTO, RATING_SOURCE_MODE_SMARTLAB, RATING_SOURCE_MODE_MOEX}:
        try:
            rating_identifiers = _collect_moex_rating_identifiers(
                request.snapshot_result.portfolio_raw,
                selected_accounts=request.selected_accounts,
            )
            moex_cci_ratings = moex_cci_prepare(moex_cci_loader(rating_identifiers))
        except IssApiError as err:
            rating_status_message = f"MOEX ratings недоступны: {err}"

    state = workspace_state_builder(
        portfolio_raw=request.snapshot_result.portfolio_raw,
        selected_profile_ids=request.snapshot_result.effective_profile_ids,
        selected_accounts=request.selected_accounts,
        profiles_by_id=request.profiles_by_id,
        imported_reports=request.imported_reports,
        rating_source_mode=request.rating_source_mode,
        moex_cci_ratings=moex_cci_ratings,
        rating_status_message=rating_status_message,
        deps=workspace_builder_deps,
    )

    bondization_fetcher = make_bondization_fetcher(state.bondization_payloads)
    upcoming_payments = upcoming_payments_builder(
        state,
        bondization_fetcher,
        request.horizon_days,
    )
    payment_summary = payment_summary_builder(upcoming_payments)
    if not payment_summary.empty:
        payment_summary_applier(state, payment_summary)

    return WorkspaceSessionResult(
        state=state,
        bondization_fetcher=bondization_fetcher,
        upcoming_payments=upcoming_payments,
        payment_summary=payment_summary,
        moex_cci_ratings=moex_cci_ratings,
        rating_status_message=rating_status_message,
    )


def _collect_moex_rating_identifiers(
    portfolio_raw: pd.DataFrame,
    *,
    selected_accounts: list[str] | None = None,
) -> tuple[str, ...]:
    if portfolio_raw.empty:
        return tuple()

    data = portfolio_raw.copy()
    if selected_accounts and "account" in data.columns:
        allowed = {str(value) for value in selected_accounts if str(value).strip()}
        data = data[data.get("account", pd.Series(index=data.index, dtype="object")).astype(str).isin(allowed)].copy()
    if data.empty:
        return tuple()

    if "type" in data.columns:
        data = data[data.get("type", pd.Series(index=data.index, dtype="object")).astype(str).eq("depoLimit")].copy()
    if data.empty:
        return tuple()

    identifiers: list[str] = []
    for column in ["SECID", "ticker"]:
        if column not in data.columns:
            continue
        values = data[column].dropna().astype(str).tolist()
        for value in values:
            text = value.strip()
            if not text or text.lower() == "nan":
                continue
            identifiers.append(text)
    return tuple(sorted(dict.fromkeys(identifiers)))
