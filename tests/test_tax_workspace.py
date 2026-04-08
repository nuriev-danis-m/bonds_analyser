from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def _load_portfolio_page_module():
    page_path = Path(__file__).resolve().parents[1] / "pages" / "02_BCS_Portfolio.py"
    spec = importlib.util.spec_from_file_location("portfolio_page_tax_test_module", page_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


portfolio_page = _load_portfolio_page_module()

ORDINARY_ACCOUNT_ID = "ACC_BROKER_MAIN"
LEGACY_IIS_ACCOUNT_ID = "ACC/23-иис"
NEW_IIS_ACCOUNT_ID = "ACC/25-иис"


def test_infer_tax_regime_for_account_distinguishes_regular_and_iis_regimes() -> None:
    ordinary, _ = portfolio_page._infer_tax_regime_for_account(ORDINARY_ACCOUNT_ID)
    legacy, _ = portfolio_page._infer_tax_regime_for_account(LEGACY_IIS_ACCOUNT_ID)
    new_iis, note = portfolio_page._infer_tax_regime_for_account(NEW_IIS_ACCOUNT_ID)

    assert ordinary == portfolio_page.TAX_REGIME_ORDINARY
    assert legacy == portfolio_page.TAX_REGIME_IIS_OLD
    assert new_iis == portfolio_page.TAX_REGIME_IIS_NEW
    assert "2025" in note


def test_build_closed_positions_tax_summary_groups_only_selected_account_and_rub_rows() -> None:
    closed_positions = pd.DataFrame(
        [
            {
                "account_id": "ACC1",
                "currency": "RUB",
                "close_date": "2025-03-10",
                "total_result_report_currency": 10_000.0,
            },
            {
                "account_id": "ACC1",
                "currency": "RUB",
                "close_date": "2025-06-10",
                "total_result_report_currency": -4_000.0,
            },
            {
                "account_id": "ACC1",
                "currency": "USD",
                "close_date": "2025-07-10",
                "total_result_report_currency": 1_000.0,
            },
            {
                "account_id": "ACC2",
                "currency": "RUB",
                "close_date": "2025-07-10",
                "total_result_report_currency": 99_000.0,
            },
        ]
    )

    summary = portfolio_page._build_closed_positions_tax_summary(closed_positions, account_id="ACC1")

    assert summary["year"].tolist() == [2025]
    assert summary.iloc[0]["closed_positions_count"] == 2
    assert summary.iloc[0]["securities_fin_result_rub"] == 6_000.0


def test_build_tax_law_input_frame_prefills_securities_result_from_pdf_history() -> None:
    closed_positions = pd.DataFrame(
        [
            {
                "account_id": "ACC1",
                "currency": "RUB",
                "close_date": "2024-12-20",
                "total_result_report_currency": 8_500.0,
            },
            {
                "account_id": "ACC1",
                "currency": "RUB",
                "close_date": "2025-04-10",
                "total_result_report_currency": -1_250.0,
            },
        ]
    )

    frame = portfolio_page._build_tax_law_input_frame(
        pd.DataFrame(),
        [2025, 2024],
        closed_positions=closed_positions,
        account_id="ACC1",
    )
    values = dict(zip(frame["year"].astype(int), frame["securities_fin_result_rub"].astype(float)))

    assert values[2025] == -1_250.0
    assert values[2024] == 8_500.0


def test_calc_russian_invest_tax_uses_2025_threshold_2_4m() -> None:
    result = portfolio_page._calc_russian_invest_tax(2025, 3_000_000.0)
    assert result == 402_000.0


if __name__ == "__main__":
    test_infer_tax_regime_for_account_distinguishes_regular_and_iis_regimes()
    test_build_closed_positions_tax_summary_groups_only_selected_account_and_rub_rows()
    test_build_tax_law_input_frame_prefills_securities_result_from_pdf_history()
    test_calc_russian_invest_tax_uses_2025_threshold_2_4m()
    print("ok")
