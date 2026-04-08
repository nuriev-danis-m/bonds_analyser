from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bond_analyzer.instrument_registry import (
    attach_registry_to_portfolio,
    build_instrument_registry,
    load_instrument_registry_cache,
    save_instrument_registry_cache,
)

BROKER_ACCOUNT_ID = "ACC_BROKER_MAIN"


def _imported_reports(open_rows: list[dict[str, object]], closed_rows: list[dict[str, object]]) -> dict[str, pd.DataFrame]:
    return {
        "metadata": pd.DataFrame(),
        "account_summary": pd.DataFrame(),
        "open_positions": pd.DataFrame(open_rows),
        "closed_positions": pd.DataFrame(closed_rows),
        "warnings": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }


def test_build_instrument_registry_assigns_statuses_deterministically() -> None:
    current_portfolio = pd.DataFrame(
        [
            {
                "account": BROKER_ACCOUNT_ID,
                "SECID": "SBER",
                "UNIFIED_ISIN": "RU0009029540",
                "UNIFIED_NAME": "Сбербанк",
                "instrumentType": "STOCK",
            }
        ]
    )
    imported = _imported_reports(
        open_rows=[
            {
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000A108SG6",
                "instrument_name": "Погашенная облигация",
                "asset_type": "Облигации",
                "report_period_end": "2026-04-03",
            },
            {
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": pd.NA,
                "instrument_name": "Без идентификатора",
                "asset_type": "Акции",
                "report_period_end": "2026-04-03",
            },
        ],
        closed_rows=[
            {
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000DELIST1",
                "instrument_name": "Delisted stock",
                "asset_type": "Акции",
                "report_period_end": "2026-04-03",
            },
            {
                "account_id": BROKER_ACCOUNT_ID,
                "ticker": "RU000ARCHIV1",
                "instrument_name": "Archived stock",
                "asset_type": "Акции",
                "report_period_end": "2026-04-03",
            },
        ],
    )
    moex_lookup = pd.DataFrame(
        [
            {
                "LOOKUP_IDENTIFIER": "RU0009029540",
                "MOEX_SECID": "SBER",
                "MOEX_ISIN": "RU0009029540",
                "MOEX_ISSUENAME": "Сбербанк",
                "MOEX_GROUP": "stock_shares",
                "MOEX_GROUPNAME": "Акции",
                "MOEX_MATDATE": pd.NA,
                "MOEX_HAS_DESCRIPTION": True,
                "MOEX_LISTING_ROWS": 10,
                "MOEX_HAS_ACTIVE_BOARD": True,
                "MOEX_HAS_CURRENT_LISTING": True,
            },
            {
                "LOOKUP_IDENTIFIER": "RU000A108SG6",
                "MOEX_SECID": "RU000A108SG6",
                "MOEX_ISIN": "RU000A108SG6",
                "MOEX_ISSUENAME": "Погашенная облигация",
                "MOEX_GROUP": "stock_bonds",
                "MOEX_GROUPNAME": "Облигации",
                "MOEX_MATDATE": "2024-12-18",
                "MOEX_HAS_DESCRIPTION": True,
                "MOEX_LISTING_ROWS": 22,
                "MOEX_HAS_ACTIVE_BOARD": False,
                "MOEX_HAS_CURRENT_LISTING": False,
            },
            {
                "LOOKUP_IDENTIFIER": "RU000DELIST1",
                "MOEX_SECID": "DEL1",
                "MOEX_ISIN": "RU000DELIST1",
                "MOEX_ISSUENAME": "Delisted stock",
                "MOEX_GROUP": "stock_shares",
                "MOEX_GROUPNAME": "Акции",
                "MOEX_MATDATE": pd.NA,
                "MOEX_HAS_DESCRIPTION": True,
                "MOEX_LISTING_ROWS": 3,
                "MOEX_HAS_ACTIVE_BOARD": False,
                "MOEX_HAS_CURRENT_LISTING": False,
            },
            {
                "LOOKUP_IDENTIFIER": "RU000ARCHIV1",
                "MOEX_SECID": "ARCH1",
                "MOEX_ISIN": "RU000ARCHIV1",
                "MOEX_ISSUENAME": "Archived stock",
                "MOEX_GROUP": "stock_shares",
                "MOEX_GROUPNAME": "Акции",
                "MOEX_MATDATE": pd.NA,
                "MOEX_HAS_DESCRIPTION": True,
                "MOEX_LISTING_ROWS": 5,
                "MOEX_HAS_ACTIVE_BOARD": True,
                "MOEX_HAS_CURRENT_LISTING": True,
            },
        ]
    )

    registry = build_instrument_registry(current_portfolio, imported, moex_lookup, observed_at_utc="2026-04-08T14:12:00Z")
    status_by_id = dict(zip(registry["REGISTRY_IDENTIFIER"].astype(str), registry["ARCHIVE_STATUS"].astype(str)))

    assert status_by_id["RU0009029540"] == "active"
    assert status_by_id["RU000A108SG6"] == "redeemed"
    assert status_by_id["RU000DELIST1"] == "delisted"
    assert status_by_id["RU000ARCHIV1"] == "archived"
    unknown_row = registry[registry["REGISTRY_KEY"].astype(str).str.startswith("NAME:")].iloc[0]
    assert unknown_row["ARCHIVE_STATUS"] == "unknown"


def test_attach_registry_to_portfolio_applies_status_to_current_positions() -> None:
    portfolio = pd.DataFrame(
        [
            {
                "SECID": "SBER",
                "UNIFIED_ISIN": "RU0009029540",
                "UNIFIED_NAME": "Сбербанк",
            }
        ]
    )
    registry = pd.DataFrame(
        [
            {
                "REGISTRY_IDENTIFIER": "RU0009029540",
                "ARCHIVE_STATUS": "active",
                "ARCHIVE_STATUS_SOURCE": "BCS live",
                "ARCHIVE_STATUS_NOTE": "Бумага присутствует в текущем live snapshot BCS.",
            }
        ]
    )

    result = attach_registry_to_portfolio(portfolio, registry)
    row = result.iloc[0]
    assert row["ARCHIVE_STATUS"] == "active"
    assert row["ARCHIVE_STATUS_SOURCE"] == "BCS live"


def test_instrument_registry_cache_roundtrip() -> None:
    registry = pd.DataFrame(
        [
            {
                "REGISTRY_KEY": "ID:RU0009029540",
                "REGISTRY_IDENTIFIER": "RU0009029540",
                "SECID": "SBER",
                "ISIN": "RU0009029540",
                "LAST_KNOWN_NAME": "Сбербанк",
                "INSTRUMENT_TYPE": "STOCK",
                "ARCHIVE_STATUS": "active",
            }
        ]
    )
    with TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir)
        meta = save_instrument_registry_cache(registry, base_dir=base_dir)
        loaded, loaded_meta = load_instrument_registry_cache(base_dir=base_dir)

    assert meta["rows"] == 1
    assert len(loaded) == 1
    assert loaded.iloc[0]["REGISTRY_IDENTIFIER"] == "RU0009029540"
    assert loaded_meta["rows"] == 1


if __name__ == "__main__":
    test_build_instrument_registry_assigns_statuses_deterministically()
    test_attach_registry_to_portfolio_applies_status_to_current_positions()
    test_instrument_registry_cache_roundtrip()
    print("ok")
