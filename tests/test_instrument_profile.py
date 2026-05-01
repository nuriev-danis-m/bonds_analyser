from __future__ import annotations

import pandas as pd

from bond_analyzer.instrument_profile import build_unified_profile_view, build_unified_security_profile


def test_build_unified_security_profile_prefers_smartlab_moex_bcs_pdf_in_order() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "RU000A108SG6",
                "instrumentType": "BONDS",
                "SMARTLAB_NAME": "ВТБ БО-01",
                "SHORTNAME": "ВТБ обл",
                "SECNAME": "ВТБ Банк облигация 01",
                "BCS_DISPLAY_NAME": "VTB bond",
                "purchase_position_name_pdf": "ВТБ PDF name",
                "BCS_ISIN": "RU000A108SG6",
                "ISIN": "RU000A108SG6_MOEX",
                "BCS_ISSUER_NAME": "Банк ВТБ (ПАО)",
                "SMARTLAB_SECTION": "Corporate",
                "RATING_SOURCE": "SMARTLAB_DETAIL",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "purchase_date_source": "BCS PDF",
                "SMARTLAB_URL": "https://smart-lab.ru/q/bonds/RU000A108SG6/",
                "BOARDID": "TQCB",
                "rating": "AA",
                "BCS_RATING": "A",
                "purchase_date": "2026-04-01",
            }
        ]
    )

    result = build_unified_security_profile(df)
    row = result.iloc[0]
    assert row["UNIFIED_NAME"] == "ВТБ БО-01"
    assert row["UNIFIED_NAME_SOURCE"] == "Smart-Lab detail"
    assert row["UNIFIED_ISIN"] == "RU000A108SG6"
    assert row["UNIFIED_ISIN_SOURCE"] == "BCS"
    assert row["UNIFIED_ISSUER"] == "Банк ВТБ (ПАО)"
    assert row["UNIFIED_ISSUER_SOURCE"] == "BCS"
    assert row["UNIFIED_SECTOR"] == "Corporate"
    assert row["UNIFIED_SECTOR_SOURCE"] == "Smart-Lab"
    sources = str(row["UNIFIED_PROFILE_SOURCES"])
    assert "Smart-Lab" in sources
    assert "BCS" in sources


def test_build_unified_security_profile_uses_stock_sector_chain() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "GAZP",
                "instrumentType": "STOCK",
                "displayName": "Газпром",
                "BCS_DISPLAY_NAME": "Газпром ПАО",
                "SECTOR_NAME": "Нефть и газ",
                "SECTOR_SOURCE": "MOEX indices",
                "portfolio_bucket": "Нефть и газ",
                "ISIN": "RU0007661625",
            }
        ]
    )

    result = build_unified_security_profile(df)
    row = result.iloc[0]
    assert row["UNIFIED_NAME"] == "Газпром ПАО"
    assert row["UNIFIED_NAME_SOURCE"] == "BCS displayName"
    assert row["UNIFIED_ISIN"] == "RU0007661625"
    assert row["UNIFIED_ISIN_SOURCE"] == "MOEX"
    assert row["UNIFIED_SECTOR"] == "Нефть и газ"
    assert row["UNIFIED_SECTOR_SOURCE"] == "MOEX indices"


def test_build_unified_profile_view_contains_value_and_source_columns() -> None:
    row = pd.Series(
        {
            "SECID": "RU000A108SG6",
            "UNIFIED_NAME": "ВТБ БО-01",
            "UNIFIED_NAME_SOURCE": "Smart-Lab detail",
            "UNIFIED_ISIN": "RU000A108SG6",
            "UNIFIED_ISIN_SOURCE": "BCS",
            "UNIFIED_ISSUER": "Банк ВТБ (ПАО)",
            "UNIFIED_ISSUER_SOURCE": "BCS",
            "UNIFIED_SECTOR": "Corporate",
            "UNIFIED_SECTOR_SOURCE": "Smart-Lab",
            "UNIFIED_PROFILE_SOURCES": "Smart-Lab, BCS",
            "rating": "AA",
            "RATING_SOURCE": "SMARTLAB_DETAIL",
            "MOEX_ISSUE_RATING": "AA-",
            "MOEX_ISSUE_RATING_SOURCE": "MOEX issue ratings (АКРА)",
            "MOEX_ISSUER_RATING": "AAA",
            "MOEX_ISSUER_RATING_SOURCE": "MOEX issuer ratings (НКР)",
            "BCS_RATING": "A",
            "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
            "purchase_date": "2026-04-01",
            "purchase_date_source": "BCS PDF",
            "SMARTLAB_URL": "https://smart-lab.ru/q/bonds/RU000A108SG6/",
            "BOARDID": "TQCB",
            "BCS_ISSUER_NAME": "Банк ВТБ (ПАО)",
            "BCS_BUSINESS_SECTOR": pd.NA,
        }
    )

    view = build_unified_profile_view(row)
    assert list(view.columns) == ["Поле", "Значение", "Источник"]
    assert "Название" in view["Поле"].tolist()
    name_row = view[view["Поле"].astype(str).eq("Название")].iloc[0]
    assert name_row["Значение"] == "ВТБ БО-01"
    assert name_row["Источник"] == "Smart-Lab detail"
    moex_issue_row = view[view["Поле"].astype(str).eq("MOEX рейтинг выпуска")].iloc[0]
    assert moex_issue_row["Значение"] == "AA-"
    assert moex_issue_row["Источник"] == "MOEX issue ratings (АКРА)"
    moex_issuer_row = view[view["Поле"].astype(str).eq("MOEX рейтинг эмитента")].iloc[0]
    assert moex_issuer_row["Значение"] == "AAA"
    assert moex_issuer_row["Источник"] == "MOEX issuer ratings (НКР)"


if __name__ == "__main__":
    test_build_unified_security_profile_prefers_smartlab_moex_bcs_pdf_in_order()
    test_build_unified_security_profile_uses_stock_sector_chain()
    test_build_unified_profile_view_contains_value_and_source_columns()
    print("ok")
