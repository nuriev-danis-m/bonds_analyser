from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def _load_portfolio_page_module():
    page_path = Path(__file__).resolve().parents[1] / "pages" / "02_BCS_Portfolio.py"
    spec = importlib.util.spec_from_file_location("portfolio_page_test_module", page_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


portfolio_page = _load_portfolio_page_module()


def test_build_account_performance_history_merges_metadata_and_computes_fields() -> None:
    imported_reports = {
        "metadata": pd.DataFrame(
            [
                {
                    "source_name": "acc1-2026-01.pdf",
                    "account_id": "ACC1",
                    "period_start": "2025-01-01",
                    "period_end": "2026-01-31",
                    "warnings_count": 1,
                },
                {
                    "source_name": "acc1-2026-03.pdf",
                    "account_id": "ACC1",
                    "period_start": "2025-01-01",
                    "period_end": "2026-03-31",
                    "warnings_count": 0,
                },
                {
                    "source_name": "acc2-2026-03.pdf",
                    "account_id": "ACC2",
                    "period_start": "2025-06-01",
                    "period_end": "2026-03-31",
                    "warnings_count": 0,
                },
            ]
        ),
        "account_summary": pd.DataFrame(
            [
                {
                    "source_name": "acc1-2026-03.pdf",
                    "account_id": "ACC1",
                    "assets_start": 100_000.0,
                    "assets_end": 138_000.0,
                    "deposits": 25_000.0,
                    "withdrawals": 5_000.0,
                    "payouts": 3_000.0,
                    "fees": -800.0,
                    "financial_result": 18_000.0,
                    "financial_result_pct": pd.NA,
                },
                {
                    "source_name": "acc1-2026-01.pdf",
                    "account_id": "ACC1",
                    "assets_start": 100_000.0,
                    "assets_end": 120_000.0,
                    "deposits": 20_000.0,
                    "withdrawals": 0.0,
                    "payouts": 1_000.0,
                    "fees": -500.0,
                    "financial_result": 6_500.0,
                    "financial_result_pct": 6.5,
                },
                {
                    "source_name": "acc2-2026-03.pdf",
                    "account_id": "ACC2",
                    "assets_start": 0.0,
                    "assets_end": 90_000.0,
                    "deposits": 100_000.0,
                    "withdrawals": 0.0,
                    "payouts": 500.0,
                    "fees": 0.0,
                    "financial_result": -9_500.0,
                    "financial_result_pct": -9.5,
                },
            ]
        ),
        "open_positions": pd.DataFrame(),
        "closed_positions": pd.DataFrame(),
        "warnings": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }

    history = portfolio_page._build_account_performance_history(imported_reports, selected_accounts=["ACC1"])

    assert history["account_id"].tolist() == ["ACC1", "ACC1"]
    assert history["source_name"].tolist() == ["acc1-2026-01.pdf", "acc1-2026-03.pdf"]
    assert history.iloc[0]["net_funding_rub"] == 20_000.0
    assert history.iloc[0]["financial_result_pct_effective"] == 6.5
    assert history.iloc[1]["net_funding_rub"] == 20_000.0
    assert history.iloc[1]["financial_result_rub"] == 18_000.0
    assert history.iloc[1]["financial_result_pct_effective"] == 90.0


def test_build_live_account_value_summary_groups_live_snapshot_by_account() -> None:
    portfolio_raw = pd.DataFrame(
        [
            {"account": "ACC1", "type": "depoLimit", "currentValueRub": 120_000.0},
            {"account": "ACC1", "type": "moneyLimit", "currentValueRub": 5_000.0},
            {"account": "ACC2", "type": "depoLimit", "currentValueRub": 80_000.0},
            {"account": "ACC2", "type": "depoLimit", "currentValueRub": 20_000.0},
        ]
    )

    summary = portfolio_page._build_live_account_value_summary(portfolio_raw)
    row1 = summary[summary["account_id"].eq("ACC1")].iloc[0]
    row2 = summary[summary["account_id"].eq("ACC2")].iloc[0]

    assert row1["current_live_value_rub"] == 125_000.0
    assert row1["live_positions_count"] == 1
    assert row1["live_cash_rows"] == 1
    assert row2["current_live_value_rub"] == 100_000.0
    assert row2["live_positions_count"] == 2
    assert row2["live_cash_rows"] == 0


if __name__ == "__main__":
    test_build_account_performance_history_merges_metadata_and_computes_fields()
    test_build_live_account_value_summary_groups_live_snapshot_by_account()
    print("ok")
