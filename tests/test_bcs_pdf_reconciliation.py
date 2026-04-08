from __future__ import annotations

import pandas as pd

from bond_analyzer.bcs_report_store import reconcile_live_portfolio_with_imported_reports

BROKER_ACCOUNT_ID = "ACC_BROKER_MAIN"
IIS_ACCOUNT_ID = "ACC/25-иис"
MISSING_ACCOUNT_ID = "ACC_MISSING_00"


def _live_positions(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _imported_reports(metadata_rows: list[dict[str, object]], open_rows: list[dict[str, object]]) -> dict[str, pd.DataFrame]:
    return {
        "metadata": pd.DataFrame(metadata_rows),
        "open_positions": pd.DataFrame(open_rows),
        "account_summary": pd.DataFrame(),
        "closed_positions": pd.DataFrame(),
        "warnings": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }


def test_reconciliation_resolves_purchase_dates_for_broker_and_iis_accounts() -> None:
    live = _live_positions(
        [
            {
                "account": BROKER_ACCOUNT_ID,
                "SECID": "RU000106516",
                "POSITION_NAME": "ФосАгро оббП01",
                "quantity": 50.0,
                "instrumentType": "BONDS",
            },
            {
                "account": IIS_ACCOUNT_ID,
                "SECID": "RU000A108SG6",
                "POSITION_NAME": "ВТБ Б-1-341",
                "quantity": 10.0,
                "instrumentType": "BONDS",
            },
        ]
    )
    imported = _imported_reports(
        metadata_rows=[
            {"report_hash": "broker-old", "account_id": BROKER_ACCOUNT_ID, "period_end": "2026-03-31"},
            {"report_hash": "broker-new", "account_id": BROKER_ACCOUNT_ID, "period_end": "2026-04-03"},
            {"report_hash": "iis-new", "account_id": IIS_ACCOUNT_ID, "period_end": "2026-04-03"},
        ],
        open_rows=[
            {
                "report_hash": "broker-old",
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000106516",
                "instrument_name": "ФосАгро оббП01",
                "quantity": 50.0,
                "open_date": "2026-03-01",
                "report_period_end": "2026-03-31",
            },
            {
                "report_hash": "broker-new",
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000106516",
                "instrument_name": "ФосАгро оббП01",
                "quantity": 50.0,
                "open_date": "2026-03-19",
                "report_period_end": "2026-04-03",
            },
            {
                "report_hash": "iis-new",
                "account_id": IIS_ACCOUNT_ID,
                "ticker": pd.NA,
                "instrument_name": "ВТБ Б-1-341",
                "quantity": 10.0,
                "open_date": "2026-04-01",
                "report_period_end": "2026-04-03",
            },
        ],
    )

    enriched, warnings_df, logs_df = reconcile_live_portfolio_with_imported_reports(live, imported)

    broker_row = enriched[enriched["account"].astype(str).eq(BROKER_ACCOUNT_ID)].iloc[0]
    assert broker_row["purchase_date"] == "2026-03-19"
    assert broker_row["purchase_date_source"] == "BCS PDF"
    assert broker_row["purchase_qty_pdf"] == 50.0
    assert broker_row["purchase_report_hash"] == "broker-new"
    assert broker_row["reconciliation_status"] == "resolved"

    iis_row = enriched[enriched["account"].astype(str).eq(IIS_ACCOUNT_ID)].iloc[0]
    assert iis_row["purchase_date"] == "2026-04-01"
    assert iis_row["purchase_date_source"] == "BCS PDF"
    assert iis_row["purchase_qty_pdf"] == 10.0
    assert iis_row["reconciliation_status"] == "resolved_name_match"

    assert warnings_df.empty
    assert logs_df.empty


def test_reconciliation_flags_quantity_mismatch_and_keeps_purchase_date() -> None:
    live = _live_positions(
        [
            {
                "account": BROKER_ACCOUNT_ID,
                "SECID": "RU000106516",
                "POSITION_NAME": "ФосАгро оббП01",
                "quantity": 51.0,
                "instrumentType": "BONDS",
            }
        ]
    )
    imported = _imported_reports(
        metadata_rows=[
            {"report_hash": "broker-new", "account_id": BROKER_ACCOUNT_ID, "period_end": "2026-04-03"},
        ],
        open_rows=[
            {
                "report_hash": "broker-new",
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000106516",
                "instrument_name": "ФосАгро оббП01",
                "quantity": 50.0,
                "open_date": "2026-03-19",
                "report_period_end": "2026-04-03",
            }
        ],
    )

    enriched, warnings_df, logs_df = reconcile_live_portfolio_with_imported_reports(live, imported)

    row = enriched.iloc[0]
    assert row["purchase_date"] == "2026-03-19"
    assert row["purchase_qty_pdf"] == 50.0
    assert row["reconciliation_status"] == "qty_mismatch"
    assert "live=51" in str(row["reconciliation_note"])
    assert not warnings_df.empty
    assert not logs_df.empty
    assert warnings_df.iloc[0]["reconciliation_status"] == "qty_mismatch"
    assert logs_df.iloc[0]["reconciliation_status"] == "qty_mismatch"


def test_reconciliation_flags_missing_account_and_missing_date() -> None:
    live = _live_positions(
        [
            {
                "account": MISSING_ACCOUNT_ID,
                "SECID": "RU000A0JX0J2",
                "POSITION_NAME": "Неимпортированный счет",
                "quantity": 3.0,
                "instrumentType": "BONDS",
            },
            {
                "account": IIS_ACCOUNT_ID,
                "SECID": "RU000A108SG6",
                "POSITION_NAME": "ВТБ Б-1-341",
                "quantity": 10.0,
                "instrumentType": "BONDS",
            },
        ]
    )
    imported = _imported_reports(
        metadata_rows=[
            {"report_hash": "iis-new", "account_id": IIS_ACCOUNT_ID, "period_end": "2026-04-03"},
        ],
        open_rows=[
            {
                "report_hash": "iis-new",
                "account_id": IIS_ACCOUNT_ID,
                "ticker": "RU000A108SG6",
                "instrument_name": "ВТБ Б-1-341",
                "quantity": 10.0,
                "open_date": pd.NA,
                "report_period_end": "2026-04-03",
            }
        ],
    )

    enriched, warnings_df, logs_df = reconcile_live_portfolio_with_imported_reports(live, imported)

    missing_account_row = enriched[enriched["account"].astype(str).eq(MISSING_ACCOUNT_ID)].iloc[0]
    assert missing_account_row["reconciliation_status"] == "account_not_imported"
    assert pd.isna(missing_account_row["purchase_date"])

    missing_date_row = enriched[enriched["account"].astype(str).eq(IIS_ACCOUNT_ID)].iloc[0]
    assert missing_date_row["reconciliation_status"] == "date_missing"
    assert pd.isna(missing_date_row["purchase_date"])

    statuses = set(warnings_df["reconciliation_status"].astype(str).tolist())
    assert statuses == {"account_not_imported", "date_missing"}
    log_statuses = set(logs_df["reconciliation_status"].astype(str).tolist())
    assert log_statuses == {"account_not_imported", "date_missing"}


if __name__ == "__main__":
    test_reconciliation_resolves_purchase_dates_for_broker_and_iis_accounts()
    test_reconciliation_flags_quantity_mismatch_and_keeps_purchase_date()
    test_reconciliation_flags_missing_account_and_missing_date()
    print("ok")
