from __future__ import annotations

from typing import Any

import pandas as pd

from bond_analyzer.bcs_client import BcsApiError
from bond_analyzer.moex_client import IssApiError
from bond_analyzer.rating_engine import RATING_SOURCE_MODE_AUTO, RATING_SOURCE_MODE_BCS, RATING_SOURCE_MODE_SMARTLAB
from bond_analyzer.workspace_context import PortfolioPageState
from bond_analyzer.workspace_service import (
    WorkspaceSessionRequest,
    WorkspaceSnapshotRequest,
    build_workspace_session,
    load_workspace_snapshots,
)


def _make_state() -> PortfolioPageState:
    empty = pd.DataFrame()
    return PortfolioPageState(
        profile_ids=["profile-1"],
        profile_names={"profile-1": "Primary"},
        accounts=["ACC1"],
        account_label="ACC1",
        portfolio_raw=empty.copy(),
        positions=empty.copy(),
        cash=empty.copy(),
        portfolio=empty.copy(),
        bond_portfolio=empty.copy(),
        stock_portfolio=empty.copy(),
        other_portfolio=empty.copy(),
        cash_summary=empty.copy(),
        bond_universe=empty.copy(),
        share_universe=empty.copy(),
        total_securities_value=0.0,
        total_cash_value=0.0,
        total_portfolio_value=0.0,
        total_bond_value=0.0,
        total_stock_value=0.0,
        total_other_value=0.0,
        total_pl=0.0,
        bondization_payloads={"SEC1": {"coupons": pd.DataFrame()}},
        bond_preload_status=empty.copy(),
        bond_preload_warnings=empty.copy(),
        reconciliation_warnings=empty.copy(),
        reconciliation_logs=empty.copy(),
        rating_source_mode=RATING_SOURCE_MODE_AUTO,
        rating_status_message=None,
        rating_warnings=empty.copy(),
        instrument_registry=empty.copy(),
        instrument_registry_meta={},
        instrument_registry_warnings=empty.copy(),
    )


def test_load_workspace_snapshots_wraps_snapshot_result_and_accounts() -> None:
    def snapshot_loader(profile_id: str) -> pd.DataFrame:
        if profile_id == "broken":
            raise BcsApiError("api down")
        return pd.DataFrame(
            [
                {"account": "ACC2", "type": "depoLimit", "ticker": f"T-{profile_id}"},
                {"account": "ACC1", "type": "moneyLimit", "ticker": f"C-{profile_id}"},
            ]
        )

    result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1", "broken"]),
        snapshot_loader=snapshot_loader,
    )

    assert result.loaded_profile_ids == ["profile-1"]
    assert result.snapshot_errors == ["broken: api down"]
    assert result.account_options == ["ACC1", "ACC2"]
    assert result.effective_profile_ids == ["profile-1"]


def test_build_workspace_session_runs_ratings_state_builder_and_payment_summary() -> None:
    snapshot_result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1"]),
        snapshot_loader=lambda _profile_id: pd.DataFrame([{"account": "ACC1", "type": "depoLimit"}]),
    )
    captured: dict[str, Any] = {}

    def workspace_state_builder(**kwargs: Any) -> PortfolioPageState:
        captured["selected_accounts"] = kwargs["selected_accounts"]
        captured["rating_mode"] = kwargs["rating_source_mode"]
        captured["moex_rows"] = len(kwargs["moex_cci_ratings"])
        captured["rating_status_message"] = kwargs["rating_status_message"]
        return _make_state()

    def make_bondization_fetcher(payloads: dict[str, dict[str, pd.DataFrame]]) -> Any:
        captured["payload_keys"] = sorted(payloads.keys())
        return lambda secid: {"secid": secid}

    def upcoming_payments_builder(state: PortfolioPageState, bondization_fetcher: Any, horizon_days: int) -> pd.DataFrame:
        captured["upcoming_horizon_days"] = horizon_days
        captured["bondization_probe"] = bondization_fetcher("SEC1")
        return pd.DataFrame(
            [
                {
                    "event_date": pd.Timestamp("2026-05-01"),
                    "SECID": "SEC1",
                    "event_type": "Купон",
                    "total_cashflow": 120.0,
                    "currency": "RUB",
                }
            ]
        )

    def payment_summary_builder(payments: pd.DataFrame) -> pd.DataFrame:
        captured["payment_rows"] = len(payments)
        return pd.DataFrame([{"SECID": "SEC1", "next_payment_total": "120.0 RUB"}])

    def payment_summary_applier(state: PortfolioPageState, payment_summary: pd.DataFrame) -> None:
        captured["payment_summary_rows"] = len(payment_summary)
        state.portfolio = payment_summary.copy()

    result = build_workspace_session(
        WorkspaceSessionRequest(
            snapshot_result=snapshot_result,
            selected_accounts=["ACC1"],
            profiles_by_id={},
            imported_reports={},
            rating_source_mode=RATING_SOURCE_MODE_AUTO,
            horizon_days=365,
        ),
        workspace_builder_deps=object(),  # type: ignore[arg-type]
        workspace_state_builder=workspace_state_builder,
        moex_cci_loader=lambda identifiers: captured.__setitem__("rating_identifiers", identifiers) or pd.DataFrame([{"SECID": "SEC1", "rating": "AA"}]),
        moex_cci_prepare=lambda df: df.assign(prepared=True),
        make_bondization_fetcher=make_bondization_fetcher,
        upcoming_payments_builder=upcoming_payments_builder,
        payment_summary_builder=payment_summary_builder,
        payment_summary_applier=payment_summary_applier,
    )

    assert captured["selected_accounts"] == ["ACC1"]
    assert captured["rating_mode"] == RATING_SOURCE_MODE_AUTO
    assert captured["rating_identifiers"] == tuple()
    assert captured["moex_rows"] == 1
    assert captured["rating_status_message"] is None
    assert captured["payload_keys"] == ["SEC1"]
    assert captured["upcoming_horizon_days"] == 365
    assert captured["bondization_probe"] == {"secid": "SEC1"}
    assert captured["payment_rows"] == 1
    assert captured["payment_summary_rows"] == 1
    assert len(result.payment_summary) == 1
    assert len(result.upcoming_payments) == 1
    assert result.rating_status_message is None


def test_build_workspace_session_keeps_working_when_moex_cci_is_unavailable() -> None:
    snapshot_result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1"]),
        snapshot_loader=lambda _profile_id: pd.DataFrame([{"account": "ACC1", "type": "depoLimit"}]),
    )
    captured: dict[str, Any] = {}

    def workspace_state_builder(**kwargs: Any) -> PortfolioPageState:
        captured["moex_rows"] = len(kwargs["moex_cci_ratings"])
        captured["rating_status_message"] = kwargs["rating_status_message"]
        return _make_state()

    result = build_workspace_session(
        WorkspaceSessionRequest(
            snapshot_result=snapshot_result,
            selected_accounts=["ACC1"],
            profiles_by_id={},
            imported_reports={},
            rating_source_mode=RATING_SOURCE_MODE_AUTO,
            horizon_days=90,
        ),
        workspace_builder_deps=object(),  # type: ignore[arg-type]
        workspace_state_builder=workspace_state_builder,
        moex_cci_loader=lambda _identifiers: (_ for _ in ()).throw(IssApiError("public ratings offline")),
        moex_cci_prepare=lambda df: df,
        make_bondization_fetcher=lambda _payloads: (lambda _secid: {}),
        upcoming_payments_builder=lambda _state, _fetcher, _horizon: pd.DataFrame(),
        payment_summary_builder=lambda _payments: pd.DataFrame(),
        payment_summary_applier=lambda _state, _summary: None,
    )

    assert captured["moex_rows"] == 0
    assert "public ratings offline" in captured["rating_status_message"]
    assert result.rating_status_message == captured["rating_status_message"]
    assert result.payment_summary.empty


def test_build_workspace_session_loads_moex_cci_for_smartlab_mode() -> None:
    snapshot_result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1"]),
        snapshot_loader=lambda _profile_id: pd.DataFrame([{"account": "ACC1", "type": "depoLimit", "ticker": "RU000A105HE0"}]),
    )
    captured: dict[str, Any] = {}

    def workspace_state_builder(**kwargs: Any) -> PortfolioPageState:
        captured["moex_rows"] = len(kwargs["moex_cci_ratings"])
        captured["rating_status_message"] = kwargs["rating_status_message"]
        return _make_state()

    result = build_workspace_session(
        WorkspaceSessionRequest(
            snapshot_result=snapshot_result,
            selected_accounts=["ACC1"],
            profiles_by_id={},
            imported_reports={},
            rating_source_mode=RATING_SOURCE_MODE_SMARTLAB,
            horizon_days=90,
        ),
        workspace_builder_deps=object(),  # type: ignore[arg-type]
        workspace_state_builder=workspace_state_builder,
        moex_cci_loader=lambda identifiers: captured.__setitem__("identifiers", identifiers) or pd.DataFrame(
            [{"SECID": "RU000A105HE0", "MOEX_CCI_RATING": "AAA"}]
        ),
        moex_cci_prepare=lambda df: df.assign(prepared=True),
        make_bondization_fetcher=lambda _payloads: (lambda _secid: {}),
        upcoming_payments_builder=lambda _state, _fetcher, _horizon: pd.DataFrame(),
        payment_summary_builder=lambda _payments: pd.DataFrame(),
        payment_summary_applier=lambda _state, _summary: None,
    )

    assert captured["identifiers"] == ("RU000A105HE0",)
    assert captured["moex_rows"] == 1
    assert captured["rating_status_message"] is None
    assert len(result.moex_cci_ratings) == 1
    assert bool(result.moex_cci_ratings.loc[0, "prepared"]) is True


def test_build_workspace_session_skips_moex_cci_for_non_moex_modes() -> None:
    snapshot_result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1"]),
        snapshot_loader=lambda _profile_id: pd.DataFrame([{"account": "ACC1", "type": "depoLimit"}]),
    )
    loader_calls = {"count": 0}

    result = build_workspace_session(
        WorkspaceSessionRequest(
            snapshot_result=snapshot_result,
            selected_accounts=["ACC1"],
            profiles_by_id={},
            imported_reports={},
            rating_source_mode=RATING_SOURCE_MODE_BCS,
            horizon_days=90,
        ),
        workspace_builder_deps=object(),  # type: ignore[arg-type]
        workspace_state_builder=lambda **_kwargs: _make_state(),
        moex_cci_loader=lambda _identifiers: loader_calls.__setitem__("count", loader_calls["count"] + 1) or pd.DataFrame(),
        moex_cci_prepare=lambda df: df,
        make_bondization_fetcher=lambda _payloads: (lambda _secid: {}),
        upcoming_payments_builder=lambda _state, _fetcher, _horizon: pd.DataFrame(),
        payment_summary_builder=lambda _payments: pd.DataFrame(),
        payment_summary_applier=lambda _state, _summary: None,
    )

    assert loader_calls["count"] == 0
    assert result.moex_cci_ratings.empty
    assert result.rating_status_message is None


def test_build_workspace_session_collects_identifiers_for_moex_loader() -> None:
    snapshot_result = load_workspace_snapshots(
        WorkspaceSnapshotRequest(profile_ids=["profile-1"]),
        snapshot_loader=lambda _profile_id: pd.DataFrame(
            [
                {"account": "ACC1", "type": "depoLimit", "ticker": "SBER"},
                {"account": "ACC1", "type": "depoLimit", "ticker": "RU000A105HE0"},
                {"account": "ACC1", "type": "moneyLimit", "ticker": "RUB"},
                {"account": "ACC2", "type": "depoLimit", "ticker": "GAZP"},
            ]
        ),
    )
    captured: dict[str, Any] = {}

    build_workspace_session(
        WorkspaceSessionRequest(
            snapshot_result=snapshot_result,
            selected_accounts=["ACC1"],
            profiles_by_id={},
            imported_reports={},
            rating_source_mode=RATING_SOURCE_MODE_AUTO,
            horizon_days=30,
        ),
        workspace_builder_deps=object(),  # type: ignore[arg-type]
        workspace_state_builder=lambda **_kwargs: _make_state(),
        moex_cci_loader=lambda identifiers: captured.__setitem__("identifiers", identifiers) or pd.DataFrame(),
        moex_cci_prepare=lambda df: df,
        make_bondization_fetcher=lambda _payloads: (lambda _secid: {}),
        upcoming_payments_builder=lambda _state, _fetcher, _horizon: pd.DataFrame(),
        payment_summary_builder=lambda _payments: pd.DataFrame(),
        payment_summary_applier=lambda _state, _summary: None,
    )

    assert captured["identifiers"] == ("RU000A105HE0", "SBER")


if __name__ == "__main__":
    test_load_workspace_snapshots_wraps_snapshot_result_and_accounts()
    test_build_workspace_session_runs_ratings_state_builder_and_payment_summary()
    test_build_workspace_session_keeps_working_when_moex_cci_is_unavailable()
    test_build_workspace_session_loads_moex_cci_for_smartlab_mode()
    test_build_workspace_session_skips_moex_cci_for_non_moex_modes()
    test_build_workspace_session_collects_identifiers_for_moex_loader()
    print("ok")
