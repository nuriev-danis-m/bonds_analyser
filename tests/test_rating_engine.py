from __future__ import annotations

import pandas as pd

from bond_analyzer.rating_engine import (
    RATING_SOURCE_MODE_AUTO,
    RATING_SOURCE_MODE_BCS,
    RATING_SOURCE_MODE_MOEX,
    RATING_SOURCE_MODE_SMARTLAB,
    apply_rating_selection,
)


def test_apply_rating_selection_auto_prefers_smartlab_then_moex_then_bcs() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "AAA1",
                "rating": "AA",
                "RATING_SOURCE": "SMARTLAB_DETAIL",
                "MOEX_ISSUE_RATING": "A",
                "MOEX_ISSUE_RATING_SOURCE": "MOEX issue ratings (АКРА)",
                "MOEX_CCI_RATING": "A",
                "BCS_RATING": "BBB",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "BCS_CREDIT_RATING": "low",
            },
            {
                "SECID": "BBB2",
                "rating": pd.NA,
                "RATING_SOURCE": pd.NA,
                "MOEX_ISSUE_RATING": pd.NA,
                "MOEX_ISSUER_RATING": "BBB+",
                "MOEX_ISSUER_RATING_SOURCE": "MOEX issuer ratings (НКР)",
                "MOEX_CCI_RATING": "BBB+",
                "BCS_RATING": "BB",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "BCS_CREDIT_RATING": "middle",
            },
            {
                "SECID": "CCC3",
                "rating": pd.NA,
                "RATING_SOURCE": pd.NA,
                "MOEX_CCI_RATING": pd.NA,
                "BCS_RATING": "A",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "BCS_CREDIT_RATING": "min",
            },
        ]
    )

    result = apply_rating_selection(df, RATING_SOURCE_MODE_AUTO)
    assert result.loc[0, "ISSUE_RATING"] == "AA"
    assert result.loc[0, "ISSUE_RATING_SOURCE"] == "Smart-Lab detail"
    assert result.loc[0, "ISSUER_RATING"] == "A"
    assert result.loc[1, "ISSUE_RATING"] == "BBB+"
    assert result.loc[1, "ISSUE_RATING_SOURCE"] == "MOEX issuer ratings (НКР)"
    assert result.loc[1, "ISSUER_RATING"] == "BBB+"
    assert result.loc[2, "ISSUE_RATING"] == "A"
    assert result.loc[2, "ISSUE_RATING_SOURCE"] == "BCS_API_HEURISTIC"
    assert result.loc[2, "ISSUER_RATING"] == "AA"


def test_apply_rating_selection_explicit_modes_do_not_fallback() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "AAA1",
                "rating": "AA",
                "RATING_SOURCE": "SMARTLAB_SCRAPE",
                "MOEX_CCI_RATING": pd.NA,
                "MOEX_ISSUE_RATING": pd.NA,
                "MOEX_ISSUER_RATING": "A-",
                "MOEX_ISSUER_RATING_SOURCE": "MOEX issuer ratings (АКРА)",
                "BCS_RATING": "BBB",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "BCS_CREDIT_RATING": "high",
            }
        ]
    )

    smartlab = apply_rating_selection(df, RATING_SOURCE_MODE_SMARTLAB)
    assert smartlab.loc[0, "ISSUE_RATING"] == "AA"
    assert smartlab.loc[0, "ISSUE_RATING_SOURCE"] == "Smart-Lab scrape"

    moex = apply_rating_selection(df, RATING_SOURCE_MODE_MOEX)
    assert moex.loc[0, "ISSUE_RATING"] == "A-"
    assert moex.loc[0, "ISSUE_RATING_SOURCE"] == "MOEX issuer ratings (АКРА)"

    bcs = apply_rating_selection(df, RATING_SOURCE_MODE_BCS)
    assert bcs.loc[0, "ISSUE_RATING"] == "BBB"
    assert bcs.loc[0, "ISSUE_RATING_SOURCE"] == "BCS_API_HEURISTIC"


def test_apply_rating_selection_keeps_legacy_columns_in_sync() -> None:
    df = pd.DataFrame(
        [
            {
                "SECID": "AAA1",
                "rating": pd.NA,
                "RATING_SOURCE": pd.NA,
                "MOEX_ISSUE_RATING": pd.NA,
                "MOEX_ISSUER_RATING": "A-",
                "MOEX_ISSUER_RATING_SOURCE": "MOEX issuer ratings (НКР)",
                "MOEX_CCI_RATING": "A-",
                "BCS_RATING": "BBB",
                "BCS_RATING_SOURCE": "BCS_API_HEURISTIC",
                "BCS_CREDIT_RATING": "max",
            }
        ]
    )

    result = apply_rating_selection(df, RATING_SOURCE_MODE_MOEX)
    row = result.iloc[0]
    assert row["ISSUE_RATING"] == "A-"
    assert row["rating"] == "A-"
    assert row["RATING_SOURCE"] == "MOEX issuer ratings (НКР)"
    assert float(row["rating_score"]) > 0
    assert row["RATING_SELECTION_MODE"] == "MOEX"
    assert row["ISSUER_RATING"] == "A-"
    assert row["ISSUER_RATING_SOURCE"] == "MOEX issuer ratings (НКР)"


if __name__ == "__main__":
    test_apply_rating_selection_auto_prefers_smartlab_then_moex_then_bcs()
    test_apply_rating_selection_explicit_modes_do_not_fallback()
    test_apply_rating_selection_keeps_legacy_columns_in_sync()
    print("ok")
