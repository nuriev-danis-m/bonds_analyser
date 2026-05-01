from __future__ import annotations

from datetime import date

import pandas as pd

from bond_analyzer.performance_engine import (
    build_account_performance_history,
    build_account_performance_result,
    build_live_account_value_summary,
)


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

    history = build_account_performance_history(imported_reports, selected_accounts=["ACC1"])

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

    summary = build_live_account_value_summary(portfolio_raw)
    row1 = summary[summary["account_id"].eq("ACC1")].iloc[0]
    row2 = summary[summary["account_id"].eq("ACC2")].iloc[0]

    assert row1["current_live_value_rub"] == 125_000.0
    assert row1["live_positions_count"] == 1
    assert row1["live_cash_rows"] == 1
    assert row2["current_live_value_rub"] == 100_000.0
    assert row2["live_positions_count"] == 2
    assert row2["live_cash_rows"] == 0


def test_build_account_performance_result_uses_pdf_trades_and_moex_market_data() -> None:
    imported_reports = {
        "metadata": pd.DataFrame(
            [
                {"account_id": "ACC1", "report_hash": "old-hash", "period_end": "2025-12-31"},
                {"account_id": "ACC1", "report_hash": "new-hash", "period_end": "2026-01-31"},
            ]
        ),
        "account_summary": pd.DataFrame(),
        "open_positions": pd.DataFrame(
            [
                {
                    "account_id": "ACC1",
                    "report_hash": "old-hash",
                    "ticker": "OLDLOT",
                    "instrument_name": "Old lot",
                    "asset_type": "Облигации",
                    "open_date": "2025-12-01",
                    "quantity": 1.0,
                    "buy_total": 999.0,
                    "currency": "RUB",
                },
                {
                    "account_id": "ACC1",
                    "report_hash": "new-hash",
                    "ticker": "BOND1",
                    "instrument_name": "Bond one",
                    "asset_type": "Облигации",
                    "open_date": "2026-01-01",
                    "quantity": 10.0,
                    "buy_total": 1_000.0,
                    "currency": "RUB",
                },
            ]
        ),
        "closed_positions": pd.DataFrame(
            [
                {
                    "account_id": "ACC1",
                    "ticker": "STOCK1",
                    "instrument_name": "Stock one",
                    "asset_type": "Акции",
                    "open_date": "2026-01-03",
                    "close_date": "2026-01-05",
                    "quantity": 5.0,
                    "buy_total": 500.0,
                    "sell_total": 575.0,
                    "buy_price_per_unit": 100.0,
                    "sell_price_per_unit": 115.0,
                    "currency": "RUB",
                    "report_period_end": "2026-01-31",
                    "source_name": "acc1-2026-01.pdf",
                }
            ]
        ),
        "warnings": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }

    def reference_loader(identifier: str) -> dict[str, object]:
        mapping = {
            "BOND1": {
                "SECID": "BOND1",
                "ISIN": "RU000BOND1",
                "GROUP": "stock_bonds",
                "TYPE": "bond",
                "EMITENT_TITLE": "Bond issuer",
            },
            "STOCK1": {
                "SECID": "STOCK1",
                "ISIN": "RU000STOCK1",
                "GROUP": "stock_shares",
                "TYPE": "common_share",
                "EMITENT_TITLE": "Stock issuer",
            },
        }
        return mapping.get(identifier, {})

    def price_history_loader(secid: str, market: str, date_from: str, date_to: str) -> pd.DataFrame:
        assert market in {"bonds", "shares"}
        price_map = {
            "BOND1": [
                ("2026-01-01", 100.0),
                ("2026-01-02", 101.0),
                ("2026-01-03", 102.0),
                ("2026-01-04", 103.0),
                ("2026-01-05", 104.0),
                ("2026-01-06", 105.0),
            ],
            "STOCK1": [
                ("2026-01-03", 100.0),
                ("2026-01-04", 105.0),
                ("2026-01-05", 110.0),
            ],
        }
        return pd.DataFrame(
            [
                {"TRADEDATE": trade_date, "CLOSE": close_value, "CURRENCYID": "RUB"}
                for trade_date, close_value in price_map.get(secid, [])
            ]
        )

    def bondization_loader(secid: str) -> dict[str, pd.DataFrame]:
        if secid != "BOND1":
            return {"coupons": pd.DataFrame(), "amortizations": pd.DataFrame(), "offers": pd.DataFrame()}
        return {
            "coupons": pd.DataFrame([{"coupondate": "2026-01-04", "value_rub": 5.0}]),
            "amortizations": pd.DataFrame(),
            "offers": pd.DataFrame(),
        }

    def dividends_loader(secid: str) -> pd.DataFrame:
        if secid != "STOCK1":
            return pd.DataFrame()
        return pd.DataFrame([{"registryclosedate": "2026-01-04", "value": 2.0, "currencyid": "RUB"}])

    result = build_account_performance_result(
        imported_reports,
        account_id="ACC1",
        end_date=date(2026, 1, 6),
        reference_loader=reference_loader,
        price_history_loader=price_history_loader,
        bondization_loader=bondization_loader,
        dividends_loader=dividends_loader,
        live_portfolio_raw=pd.DataFrame(
            [
                {"account": "ACC1", "type": "depoLimit", "currentValueRub": 1_050.0},
                {"account": "ACC1", "type": "moneyLimit", "currentValueRub": 635.0},
            ]
        ),
    )

    latest = result.series.iloc[-1]

    assert "OLDLOT" not in result.trade_events["identifier"].tolist()
    assert result.trade_events["event_type"].tolist() == ["buy", "buy", "sell"]
    assert result.payout_events["event_type"].tolist() == ["coupon", "dividend"]
    assert latest["cumulative_funding_rub"] == 1_500.0
    assert latest["cash_rub"] == 635.0
    assert latest["market_value_rub"] == 1_050.0
    assert latest["equity_rub"] == 1_685.0
    assert latest["pnl_rub"] == 185.0
    assert round(float(latest["return_pct"]), 6) == round(185.0 / 1_500.0 * 100.0, 6)
    assert result.unresolved_positions.empty
    assert result.diagnostics["live_vs_modeled_gap_rub"] == 0.0


def test_build_account_performance_result_reports_unresolved_instruments() -> None:
    imported_reports = {
        "metadata": pd.DataFrame([{"account_id": "ACC1", "report_hash": "hash-1", "period_end": "2026-01-31"}]),
        "account_summary": pd.DataFrame(),
        "open_positions": pd.DataFrame(
            [
                {
                    "account_id": "ACC1",
                    "report_hash": "hash-1",
                    "ticker": "UNKNOWN",
                    "instrument_name": "Unknown asset",
                    "asset_type": "Облигации",
                    "open_date": "2026-01-01",
                    "quantity": 1.0,
                    "buy_total": 100.0,
                    "currency": "RUB",
                }
            ]
        ),
        "closed_positions": pd.DataFrame(),
        "warnings": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }

    result = build_account_performance_result(
        imported_reports,
        account_id="ACC1",
        end_date=date(2026, 1, 6),
        reference_loader=lambda identifier: {},
        price_history_loader=lambda secid, market, date_from, date_to: pd.DataFrame(),
        bondization_loader=lambda secid: {"coupons": pd.DataFrame(), "amortizations": pd.DataFrame(), "offers": pd.DataFrame()},
        dividends_loader=lambda secid: pd.DataFrame(),
        live_portfolio_raw=pd.DataFrame(),
    )

    assert result.series.empty
    assert result.diagnostics["positions_total"] == 1
    assert result.diagnostics["resolved_positions"] == 0
    assert result.diagnostics["unresolved_positions"] == 1
    assert "MOEX не вернул" in str(result.unresolved_positions.iloc[0]["reason"])


if __name__ == "__main__":
    test_build_account_performance_history_merges_metadata_and_computes_fields()
    test_build_live_account_value_summary_groups_live_snapshot_by_account()
    test_build_account_performance_result_uses_pdf_trades_and_moex_market_data()
    test_build_account_performance_result_reports_unresolved_instruments()
    print("ok")
