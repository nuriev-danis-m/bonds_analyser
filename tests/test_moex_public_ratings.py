from __future__ import annotations

import json

import pandas as pd

from bond_analyzer.moex_client import MoexIssClient
from bond_analyzer.portfolio_enrichment import attach_moex_cci_ratings, prepare_moex_cci_ratings


class _FakeMoexIssClient(MoexIssClient):
    def __init__(self) -> None:
        super().__init__(base_url="https://example.com")

    def search_securities(self, query: str) -> pd.DataFrame:  # type: ignore[override]
        if query == "RU000A105HE0":
            return pd.DataFrame(
                [
                    {
                        "secid": "RU000A105HE0",
                        "isin": "RU000A105HE0",
                        "emitent_id": 269,
                        "emitent_title": "Банк ВТБ (ПАО)",
                        "is_traded": 0,
                        "primary_boardid": "TQCB",
                        "type": "exchange_bond",
                        "group": "stock_bonds",
                    }
                ]
            )
        return pd.DataFrame()

    def _get_json(self, path: str, params: dict[str, object] | None = None) -> dict[str, object]:  # type: ignore[override]
        if path == "/iss/cci/rating/companies/ecbd_269.json":
            return {
                "cci_rating_companies": {
                    "columns": [
                        "agency_id",
                        "agency_name_short_ru",
                        "rating_book_id",
                        "rating_level_id",
                        "rating_date",
                        "rating_publicate_date",
                        "rating_level_name_short_ru",
                    ],
                    "data": [
                        [3, "АКРА", 1, 1, "2025-08-26 00:00:00", "2025-08-26 00:00:00", "AAA(RU)"],
                        [4, "Эксперт РА", 18, 233, "2025-04-11 00:00:00", "2025-04-11 00:00:00", "ruAAA"],
                        [5, "НКР", 29, 400, "2025-11-07 00:00:00", "2025-11-07 00:00:00", "AAA.ru"],
                    ],
                }
            }
        if path == "/iss/cci/rating/companies/ecbd_269/securities/isin_RU000A105HE0.json":
            return {
                "cci_rating_securities": {
                    "columns": [
                        "agency_id",
                        "agency_name_short_ru",
                        "rating_book_id",
                        "rating_level_id",
                        "rating_date",
                        "rating_publicate_date",
                        "rating_level_name_short_ru",
                    ],
                    "data": [],
                }
            }
        raise AssertionError(path)


def test_fetch_public_credit_ratings_for_identifier_uses_multi_agency_issuer_rows() -> None:
    client = _FakeMoexIssClient()

    result = client.fetch_public_credit_ratings_for_identifier("RU000A105HE0")

    assert result["SECID"] == "RU000A105HE0"
    assert result["ISIN"] == "RU000A105HE0"
    assert result["MOEX_ISSUE_RATING_COUNT"] == 0
    assert result["MOEX_ISSUER_RATING_COUNT"] == 3
    assert result["MOEX_ISSUER_RATING"] == "AAA"
    assert result["MOEX_CCI_RATING"] == "AAA"
    assert result["MOEX_CCI_RATING_SCOPE"] == "issuer"
    assert result["MOEX_ISSUER_RATING_AGENCIES"] == "АКРА, Эксперт РА, НКР"
    rows = json.loads(result["MOEX_ISSUER_RATING_ROWS_JSON"])
    assert len(rows) == 3
    assert rows[0]["agency_name_short_ru"] == "АКРА"


def test_prepare_and_attach_moex_public_credit_ratings_keep_extended_columns() -> None:
    raw = pd.DataFrame(
        [
            {
                "SECID": "RU000A105HE0",
                "ISIN": "RU000A105HE0",
                "MOEX_CCI_RATING": "AAA(RU)",
                "MOEX_CCI_RATING_SOURCE": "MOEX issuer ratings (НКР)",
                "MOEX_CCI_RATING_SCOPE": "issuer",
                "MOEX_ISSUE_RATING": pd.NA,
                "MOEX_ISSUE_RATING_SOURCE": pd.NA,
                "MOEX_ISSUE_RATING_COUNT": 0,
                "MOEX_ISSUE_RATING_AGENCIES": pd.NA,
                "MOEX_ISSUE_RATING_ROWS_JSON": "[]",
                "MOEX_ISSUER_RATING": "AAA.ru",
                "MOEX_ISSUER_RATING_SOURCE": "MOEX issuer ratings (НКР)",
                "MOEX_ISSUER_RATING_COUNT": 3,
                "MOEX_ISSUER_RATING_AGENCIES": "АКРА, Эксперт РА, НКР",
                "MOEX_ISSUER_RATING_ROWS_JSON": '[{"agency_name_short_ru":"НКР"}]',
            }
        ]
    )
    prepared = prepare_moex_cci_ratings(raw)
    portfolio = pd.DataFrame([{"SECID": "RU000A105HE0", "UNIFIED_ISIN": "RU000A105HE0"}])

    result = attach_moex_cci_ratings(portfolio, prepared)

    assert result.loc[0, "MOEX_CCI_RATING"] == "AAA"
    assert result.loc[0, "MOEX_ISSUER_RATING"] == "AAA"
    assert result.loc[0, "MOEX_ISSUER_RATING_COUNT"] == 3
    assert result.loc[0, "MOEX_ISSUER_RATING_AGENCIES"] == "АКРА, Эксперт РА, НКР"


if __name__ == "__main__":
    test_fetch_public_credit_ratings_for_identifier_uses_multi_agency_issuer_rows()
    test_prepare_and_attach_moex_public_credit_ratings_keep_extended_columns()
    print("ok")
