from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from bond_analyzer.instrument_profile import build_unified_security_profile
from bond_analyzer.instrument_registry import (
    attach_registry_to_portfolio,
    build_instrument_registry,
    build_registry_warnings,
    save_instrument_registry_cache,
)
from bond_analyzer.rating_engine import apply_rating_selection
from bond_analyzer.workspace_context import PortfolioPageState


@dataclass
class WorkspaceBuildDeps:
    prepare_portfolio_positions: Callable[[pd.DataFrame], pd.DataFrame]
    bond_instrument_mask: Callable[[pd.DataFrame], pd.Series]
    stock_instrument_mask: Callable[[pd.DataFrame], pd.Series]
    load_analyzed_bond_universe: Callable[[], pd.DataFrame]
    load_prepared_share_universe: Callable[[], pd.DataFrame]
    load_bcs_instrument_metadata_for_profiles: Callable[[list[str], tuple[str, ...]], pd.DataFrame]
    attach_universe_to_positions: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
    attach_bcs_instrument_metadata: Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame]
    preload_bond_portfolio_data: Callable[
        [pd.DataFrame, pd.DataFrame],
        tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, pd.DataFrame]], pd.DataFrame, pd.DataFrame],
    ]
    enrich_stock_portfolio: Callable[[pd.DataFrame], pd.DataFrame]
    prepare_other_portfolio: Callable[[pd.DataFrame], pd.DataFrame]
    finalize_portfolio: Callable[[pd.DataFrame, float], pd.DataFrame]
    reconcile_live_portfolio_with_imported_reports: Callable[
        [pd.DataFrame, dict[str, pd.DataFrame]],
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    ]
    attach_moex_cci_ratings: Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame]
    build_rating_selection_warnings: Callable[[pd.DataFrame, str], pd.DataFrame]
    collect_registry_identifiers: Callable[[pd.DataFrame, dict[str, pd.DataFrame] | None], list[str]]
    load_moex_archive_lookup: Callable[[list[str]], pd.DataFrame]
    build_cash_summary: Callable[[pd.DataFrame], pd.DataFrame]


def build_portfolio_page_state(
    *,
    portfolio_raw: pd.DataFrame,
    selected_profile_ids: list[str],
    selected_accounts: list[str],
    profiles_by_id: dict[str, Any],
    imported_reports: dict[str, pd.DataFrame],
    rating_source_mode: str,
    moex_cci_ratings: pd.DataFrame | None,
    rating_status_message: str | None,
    deps: WorkspaceBuildDeps,
) -> PortfolioPageState:
    portfolio_filtered = portfolio_raw.copy()
    if selected_accounts and "account" in portfolio_filtered.columns:
        portfolio_filtered = portfolio_filtered[portfolio_filtered["account"].astype(str).isin(selected_accounts)].copy()

    cash = portfolio_filtered[portfolio_filtered["type"].astype(str).eq("moneyLimit")].copy()
    positions = portfolio_filtered[portfolio_filtered["type"].astype(str).eq("depoLimit")].copy()
    positions = deps.prepare_portfolio_positions(positions)

    bond_mask = deps.bond_instrument_mask(positions)
    stock_mask = deps.stock_instrument_mask(positions)
    bond_positions = positions[bond_mask].copy()
    stock_positions = positions[stock_mask].copy()
    other_positions = positions[~(bond_mask | stock_mask)].copy()

    bond_universe = pd.DataFrame()
    share_universe = pd.DataFrame()
    if not positions.empty:
        bond_universe = deps.load_analyzed_bond_universe()
        share_universe = deps.load_prepared_share_universe()

    bcs_instrument_meta = pd.DataFrame()
    position_tickers = tuple(sorted(positions["SECID"].dropna().astype(str).unique().tolist()))
    if position_tickers:
        bcs_instrument_meta = deps.load_bcs_instrument_metadata_for_profiles(selected_profile_ids, position_tickers)

    bond_portfolio = deps.attach_universe_to_positions(bond_positions, bond_universe)
    bond_portfolio = deps.attach_bcs_instrument_metadata(bond_portfolio, bcs_instrument_meta)
    (
        bond_portfolio,
        bond_universe,
        bondization_payloads,
        bond_preload_status,
        bond_preload_warnings,
    ) = deps.preload_bond_portfolio_data(bond_portfolio, bond_universe)

    stock_portfolio = deps.attach_universe_to_positions(stock_positions, share_universe)
    stock_portfolio = deps.attach_bcs_instrument_metadata(stock_portfolio, bcs_instrument_meta)
    stock_portfolio = deps.enrich_stock_portfolio(stock_portfolio)

    other_portfolio = deps.prepare_other_portfolio(other_positions)
    other_portfolio = deps.attach_bcs_instrument_metadata(other_portfolio, bcs_instrument_meta)

    total_securities_value = float(pd.to_numeric(positions.get("currentValueRub"), errors="coerce").fillna(0.0).sum())
    total_cash_value = float(pd.to_numeric(cash.get("currentValueRub"), errors="coerce").fillna(0.0).sum())
    total_portfolio_value = total_securities_value + total_cash_value
    total_bond_value = float(pd.to_numeric(bond_positions.get("currentValueRub"), errors="coerce").fillna(0.0).sum())
    total_stock_value = float(pd.to_numeric(stock_positions.get("currentValueRub"), errors="coerce").fillna(0.0).sum())
    total_other_value = float(pd.to_numeric(other_positions.get("currentValueRub"), errors="coerce").fillna(0.0).sum())
    total_pl = float(pd.to_numeric(positions.get("unrealizedPL"), errors="coerce").fillna(0.0).sum())

    portfolio = pd.concat([bond_portfolio, stock_portfolio, other_portfolio], ignore_index=True, sort=False)
    portfolio = deps.finalize_portfolio(portfolio, total_portfolio_value)
    portfolio, reconciliation_warnings, reconciliation_logs = deps.reconcile_live_portfolio_with_imported_reports(portfolio, imported_reports)
    portfolio = build_unified_security_profile(portfolio)
    portfolio = deps.attach_moex_cci_ratings(portfolio, moex_cci_ratings)
    portfolio = apply_rating_selection(portfolio, source_mode=rating_source_mode)
    rating_warnings = deps.build_rating_selection_warnings(portfolio, rating_source_mode)
    moex_archive_lookup = deps.load_moex_archive_lookup(deps.collect_registry_identifiers(portfolio, imported_reports))
    instrument_registry = build_instrument_registry(portfolio, imported_reports, moex_archive_lookup)
    instrument_registry_meta = save_instrument_registry_cache(instrument_registry)
    instrument_registry_warnings = build_registry_warnings(instrument_registry)
    portfolio = attach_registry_to_portfolio(portfolio, instrument_registry)
    bond_portfolio = portfolio[deps.bond_instrument_mask(portfolio)].copy()
    stock_portfolio = portfolio[deps.stock_instrument_mask(portfolio)].copy()
    cash_summary = deps.build_cash_summary(cash)

    account_values = portfolio_filtered.get("account", pd.Series(dtype="object")).dropna().astype(str).unique().tolist()
    accounts = sorted(account_values)
    profile_names = {profile_id: profiles_by_id.get(profile_id).name if profile_id in profiles_by_id else profile_id for profile_id in selected_profile_ids}

    return PortfolioPageState(
        profile_ids=selected_profile_ids,
        profile_names=profile_names,
        accounts=accounts,
        account_label=", ".join(accounts),
        portfolio_raw=portfolio_filtered,
        positions=positions,
        cash=cash,
        portfolio=portfolio,
        bond_portfolio=bond_portfolio,
        stock_portfolio=stock_portfolio,
        other_portfolio=other_portfolio,
        cash_summary=cash_summary,
        bond_universe=bond_universe,
        share_universe=share_universe,
        total_securities_value=total_securities_value,
        total_cash_value=total_cash_value,
        total_portfolio_value=total_portfolio_value,
        total_bond_value=total_bond_value,
        total_stock_value=total_stock_value,
        total_other_value=total_other_value,
        total_pl=total_pl,
        bondization_payloads=bondization_payloads,
        bond_preload_status=bond_preload_status,
        bond_preload_warnings=bond_preload_warnings,
        reconciliation_warnings=reconciliation_warnings,
        reconciliation_logs=reconciliation_logs,
        rating_source_mode=rating_source_mode,
        rating_status_message=rating_status_message,
        rating_warnings=rating_warnings,
        instrument_registry=instrument_registry,
        instrument_registry_meta=instrument_registry_meta,
        instrument_registry_warnings=instrument_registry_warnings,
    )


def apply_payment_summary_to_state(
    state: PortfolioPageState,
    payment_summary: pd.DataFrame,
    *,
    bond_instrument_mask: Callable[[pd.DataFrame], pd.Series],
    stock_instrument_mask: Callable[[pd.DataFrame], pd.Series],
) -> None:
    if payment_summary.empty:
        return
    drop_columns = [column for column in payment_summary.columns if column != "SECID" and column in state.portfolio.columns]
    portfolio = state.portfolio.drop(columns=drop_columns, errors="ignore")
    portfolio = portfolio.merge(payment_summary, on="SECID", how="left")
    state.portfolio = portfolio
    state.bond_portfolio = portfolio[bond_instrument_mask(portfolio)].copy()
    state.stock_portfolio = portfolio[stock_instrument_mask(portfolio)].copy()
