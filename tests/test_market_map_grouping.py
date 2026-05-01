from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from bond_analyzer.portfolio_transformers import finalize_portfolio
from bond_analyzer.ui_shared import format_bond_group_label, format_currency_label, format_smartlab_section_label


def _load_bcs_page_module():
    page_path = Path(__file__).resolve().parents[1] / "pages" / "02_BCS_Portfolio.py"
    spec = importlib.util.spec_from_file_location("bcs_portfolio_page_test", page_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_format_bond_group_label_uses_fallback_when_smartlab_section_missing() -> None:
    assert format_bond_group_label(None, bond_type="Флоатер", issuer_type="Корпоративный") == "Corporate / floaters"
    assert format_bond_group_label(None, bond_type="Амортизируемые облигации", issuer_type="Корпоративный") == "Corporate / amortizing"
    assert format_bond_group_label(None, bond_type="Валютные облигации", issuer_type="Государственный") == "OFZ / FX"
    assert format_bond_group_label("ofz", bond_type="Флоатер", issuer_type="Корпоративный") == "OFZ"


def test_finalize_portfolio_does_not_leave_bond_na_bucket() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "RU000A0JR4U9",
                "instrumentType": "BONDS",
                "SMARTLAB_SECTION": pd.NA,
                "BONDTYPE": "Флоатер",
                "issuer_type": "Корпоративный",
                "currentValueRub": 100_000.0,
                "currency": "RUB",
            }
        ]
    )

    result = finalize_portfolio(
        df,
        total_portfolio_value=100_000.0,
        currency_label=format_currency_label,
        smartlab_section_label=format_smartlab_section_label,
        bond_mask=lambda data: data["instrumentType"].astype(str).eq("BONDS"),
        position_name_resolver=lambda row: str(row.get("SECID")),
    )

    assert result.loc[0, "portfolio_bucket"] == "Corporate / floaters"
    assert result.loc[0, "portfolio_bucket"] != "Bond / n/a"


def test_build_bond_market_map_uses_human_readable_group_for_missing_section() -> None:
    module = _load_bcs_page_module()
    universe = pd.DataFrame(
        [
            {
                "SECID": "RU000A0JR4U9",
                "SHORTNAME": "ГлДорога 3",
                "SECNAME": "Главная дорога АО об.сер. 03",
                "turnover_rub": 10_000_000.0,
                "valuation_signal": "Близко к fair",
                "rating": "A",
                "ytm_pct": 12.4,
                "yield_gap_bps": 15.0,
                "SMARTLAB_SECTION": pd.NA,
                "BONDTYPE": "Флоатер",
                "issuer_type": "Корпоративный",
                "BOARDID": "TQCB",
            }
        ]
    )

    result = module._build_bond_market_map(universe)

    assert result.loc[0, "map_group"] == "Corporate / floaters"
    assert "n/a" not in str(result.loc[0, "map_group"]).lower()


def test_bcs_workspace_rating_source_ui_keeps_only_smartlab_and_moex() -> None:
    module = _load_bcs_page_module()

    assert module.PORTFOLIO_RATING_SOURCE_MODE_OPTIONS == [
        module.RATING_SOURCE_MODE_SMARTLAB,
        module.RATING_SOURCE_MODE_MOEX,
    ]
    assert module._coerce_portfolio_rating_source_mode("AUTO") == module.RATING_SOURCE_MODE_MOEX
    assert module._coerce_portfolio_rating_source_mode("smartlab") == module.RATING_SOURCE_MODE_SMARTLAB
