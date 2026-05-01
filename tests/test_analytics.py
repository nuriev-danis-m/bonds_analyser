from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from bond_analyzer.analytics import enrich_bonds_dataframe


def _load_app_module():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("bond_screener_app_test", app_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _base_bond_row(secid: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "SECID": secid,
        "ISIN": f"{secid}ISIN",
        "SECNAME": f"Тест {secid}",
        "SHORTNAME": secid,
        "BOARDID": "TQOB",
        "INSTRID": "EICB",
        "CURRENCYID": "RUB",
        "BONDTYPE": "Фикс с известным купоном",
        "BONDSUBTYPE": "До погашения",
        "OFFERDATE": pd.NA,
        "MATDATE": "2027-01-06",
        "NEXTCOUPON": "2027-01-06",
        "OFFER": 100.0,
        "ACCRUEDINT": 0.0,
        "COUPONVALUE": 100.0,
        "COUPONPERCENT": 10.0,
        "COUPONPERIOD": 365,
        "FACEVALUE": 1000.0,
        "FACEVALUEONSETTLEDATE": 1000.0,
        "MARKETPRICE": 100.0,
        "YIELD": 10.0,
        "NUMTRADES": 1,
        "VALTODAY": 1_000_000.0,
        "BIDDEPTHT": 1,
        "OFFERDEPTHT": 1,
        "LISTLEVEL": 1,
        "ISSUESIZEPLACED": 1_000_000,
        "LOTSIZE": 1,
    }
    row.update(overrides)
    return row


def test_custom_purchase_calc_uses_t_plus_two_and_weekend_redemption() -> None:
    df = pd.DataFrame(
        [
            _base_bond_row(
                "BOND_WEEKEND",
                MATDATE="2026-05-02",
                NEXTCOUPON="2026-05-02",
            )
        ]
    )
    ratings_df = pd.DataFrame([{"SECID": "BOND_WEEKEND", "RATING": "BBB-"}])

    result = enrich_bonds_dataframe(df, ratings_df=ratings_df, as_of_date=pd.Timestamp("2026-04-23"))
    row = result.iloc[0]

    assert bool(row["custom_calc_is_eligible"]) is True
    assert row["custom_settlement_date"] == pd.Timestamp("2026-04-27")
    assert row["custom_redemption_date"] == pd.Timestamp("2026-05-04")
    assert row["custom_days_to_redemption"] == 7
    assert pd.isna(row["custom_calc_reason"])


def test_custom_purchase_calc_includes_accrued_and_matches_single_cashflow_yield() -> None:
    df = pd.DataFrame(
        [
            _base_bond_row(
                "BOND_YIELD",
                ACCRUEDINT=5.0,
            )
        ]
    )
    ratings_df = pd.DataFrame([{"SECID": "BOND_YIELD", "RATING": "A-"}])

    result = enrich_bonds_dataframe(df, ratings_df=ratings_df, as_of_date=pd.Timestamp("2026-01-05"))
    row = result.iloc[0]

    expected_days = (pd.Timestamp("2027-01-06") - pd.Timestamp("2026-01-07")).days
    expected_ytm_pct = (((1100.0 / 1005.0) ** (365.25 / expected_days)) - 1.0) * 100.0

    assert bool(row["custom_calc_is_eligible"]) is True
    assert row["purchase_price_dirty_pct_nominal"] == 100.5
    assert abs(float(row["custom_ytm_pct"]) - expected_ytm_pct) < 1e-6


def test_custom_purchase_calc_sets_readable_reasons_for_ineligible_rows() -> None:
    df = pd.DataFrame(
        [
            _base_bond_row("HAS_OFFER", OFFERDATE="2026-07-01"),
            _base_bond_row("FLOATING", BONDTYPE="Флоатер"),
            _base_bond_row("LOW_RATING"),
            _base_bond_row("NO_OFFER_PRICE", OFFER=pd.NA),
        ]
    )
    ratings_df = pd.DataFrame(
        [
            {"SECID": "HAS_OFFER", "RATING": "A"},
            {"SECID": "FLOATING", "RATING": "A"},
            {"SECID": "LOW_RATING", "RATING": "BB+"},
            {"SECID": "NO_OFFER_PRICE", "RATING": "BBB-"},
        ]
    )

    result = enrich_bonds_dataframe(df, ratings_df=ratings_df, as_of_date=pd.Timestamp("2026-01-05"))
    by_secid = result.set_index("SECID")

    assert pd.isna(by_secid.loc["HAS_OFFER", "custom_ytm_pct"])
    assert by_secid.loc["HAS_OFFER", "custom_calc_reason"] == "Есть оферта"

    assert pd.isna(by_secid.loc["FLOATING", "custom_ytm_pct"])
    assert by_secid.loc["FLOATING", "custom_calc_reason"] == "Неподходящий тип купона/выпуска"

    assert pd.isna(by_secid.loc["LOW_RATING", "custom_ytm_pct"])
    assert by_secid.loc["LOW_RATING", "custom_calc_reason"] == "Рейтинг ниже BBB-"

    assert pd.isna(by_secid.loc["NO_OFFER_PRICE", "custom_ytm_pct"])
    assert by_secid.loc["NO_OFFER_PRICE", "custom_calc_reason"] == "Нет цены OFFER в стакане"


def test_custom_purchase_calc_uses_best_offer_across_duplicate_secid_rows() -> None:
    df = pd.DataFrame(
        [
            _base_bond_row("DUPLICATE", BOARDID="TQOB", OFFER=pd.NA),
            _base_bond_row("DUPLICATE", BOARDID="TQCB", OFFER=101.0),
            _base_bond_row("DUPLICATE", BOARDID="TQIR", OFFER=99.0),
        ]
    )
    ratings_df = pd.DataFrame([{"SECID": "DUPLICATE", "RATING": "A"}])

    result = enrich_bonds_dataframe(df, ratings_df=ratings_df, as_of_date=pd.Timestamp("2026-01-05"))

    assert result["offer_price_pct_nominal"].tolist() == [99.0, 99.0, 99.0]
    assert result["custom_ytm_pct"].dropna().nunique() == 1
    assert result["custom_calc_reason"].isna().all()
    assert result["custom_calc_is_eligible"].map(bool).all()


def test_app_exposes_custom_yield_column_and_sort_option() -> None:
    module = _load_app_module()

    assert module.DISPLAY_COLUMNS["custom_ytm_pct"] == "Своя доходность, %"
    assert module.SORT_OPTIONS["Своя доходность (стакан/T+2)"] == "custom_ytm_pct"
    assert "custom_ytm_pct" in module.DEFAULT_DISPLAY_COLUMNS
