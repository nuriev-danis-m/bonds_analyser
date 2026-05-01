from __future__ import annotations

from typing import Any

import pandas as pd

from bond_analyzer.analytics import RATING_SCALE, normalize_rating
from bond_analyzer.bcs_client import BCS_TO_INTERNAL_RATING


RATING_SOURCE_MODE_AUTO = "AUTO"
RATING_SOURCE_MODE_SMARTLAB = "SMARTLAB"
RATING_SOURCE_MODE_BCS = "BCS"
RATING_SOURCE_MODE_MOEX = "MOEX"
RATING_SOURCE_MODE_OPTIONS = [
    RATING_SOURCE_MODE_AUTO,
    RATING_SOURCE_MODE_SMARTLAB,
    RATING_SOURCE_MODE_BCS,
    RATING_SOURCE_MODE_MOEX,
]
RATING_SOURCE_MODE_LABELS = {
    RATING_SOURCE_MODE_AUTO: "Auto (Smart-Lab -> MOEX -> BCS)",
    RATING_SOURCE_MODE_SMARTLAB: "Smart-Lab",
    RATING_SOURCE_MODE_BCS: "BCS",
    RATING_SOURCE_MODE_MOEX: "MOEX",
}
RATING_PROFILE_COLUMNS = [
    "ISSUE_RATING",
    "ISSUE_RATING_SOURCE",
    "ISSUER_RATING",
    "ISSUER_RATING_SOURCE",
    "RATING_SELECTION_MODE",
]

RATING_TO_SCORE = {name: len(RATING_SCALE) - idx for idx, name in enumerate(RATING_SCALE)}


def apply_rating_selection(df: pd.DataFrame, source_mode: str = RATING_SOURCE_MODE_AUTO) -> pd.DataFrame:
    data = df.copy()
    normalized_mode = _normalize_mode(source_mode)

    if data.empty:
        for column in RATING_PROFILE_COLUMNS:
            data[column] = pd.NA
        return data

    rows: list[dict[str, Any]] = []
    for _, row in data.iterrows():
        smartlab_issue = _smartlab_issue_candidate(row)
        moex_issue = _moex_issue_candidate(row)
        bcs_issue = _candidate(row.get("BCS_RATING"), row.get("BCS_RATING_SOURCE") or "BCS heuristic")
        issuer_rating, issuer_source = _resolve_issuer_rating(row)

        if normalized_mode == RATING_SOURCE_MODE_SMARTLAB:
            selected_issue, selected_source = smartlab_issue
        elif normalized_mode == RATING_SOURCE_MODE_MOEX:
            selected_issue, selected_source = moex_issue
        elif normalized_mode == RATING_SOURCE_MODE_BCS:
            selected_issue, selected_source = bcs_issue
        else:
            selected_issue, selected_source = _first_present([smartlab_issue, moex_issue, bcs_issue])

        rows.append(
            {
                "ISSUE_RATING": selected_issue,
                "ISSUE_RATING_SOURCE": selected_source,
                "ISSUER_RATING": issuer_rating,
                "ISSUER_RATING_SOURCE": issuer_source,
                "RATING_SELECTION_MODE": normalized_mode,
            }
        )

    profile_df = pd.DataFrame(rows, index=data.index)
    for column in RATING_PROFILE_COLUMNS:
        if column not in profile_df.columns:
            profile_df[column] = pd.NA
        data[column] = profile_df[column]

    data["rating"] = data["ISSUE_RATING"]
    data["RATING_SOURCE"] = data["ISSUE_RATING_SOURCE"]
    data["rating_raw"] = data["ISSUE_RATING"]
    data["rating_score"] = data["ISSUE_RATING"].map(RATING_TO_SCORE).astype("float64")
    return data


def _normalize_mode(source_mode: str | None) -> str:
    text = _text_or_none(source_mode)
    if text is None:
        return RATING_SOURCE_MODE_AUTO
    normalized = text.strip().upper()
    if normalized in set(RATING_SOURCE_MODE_OPTIONS):
        return normalized
    return RATING_SOURCE_MODE_AUTO


def _smartlab_issue_candidate(row: pd.Series) -> tuple[Any, Any]:
    rating_source = _text_or_none(row.get("RATING_SOURCE"))
    if rating_source and "smartlab" in rating_source.lower():
        return _candidate(row.get("rating"), _smartlab_source_label(rating_source))
    return pd.NA, pd.NA


def _resolve_issuer_rating(row: pd.Series) -> tuple[Any, Any]:
    moex_issuer = _candidate(row.get("MOEX_ISSUER_RATING"), row.get("MOEX_ISSUER_RATING_SOURCE") or "MOEX issuer ratings")
    if _text_or_none(moex_issuer[0]) is not None:
        return moex_issuer
    credit_bucket = _text_or_none(row.get("BCS_CREDIT_RATING"))
    if credit_bucket and credit_bucket in BCS_TO_INTERNAL_RATING:
        return BCS_TO_INTERNAL_RATING[credit_bucket], "BCS credit risk class"
    return pd.NA, pd.NA


def _moex_issue_candidate(row: pd.Series) -> tuple[Any, Any]:
    issue_candidate = _candidate(row.get("MOEX_ISSUE_RATING"), row.get("MOEX_ISSUE_RATING_SOURCE") or "MOEX issue ratings")
    if _text_or_none(issue_candidate[0]) is not None:
        return issue_candidate

    issuer_candidate = _candidate(row.get("MOEX_ISSUER_RATING"), row.get("MOEX_ISSUER_RATING_SOURCE") or "MOEX issuer ratings")
    if _text_or_none(issuer_candidate[0]) is not None:
        return issuer_candidate

    return _candidate(row.get("MOEX_CCI_RATING"), row.get("MOEX_CCI_RATING_SOURCE") or "MOEX ratings")


def _first_present(candidates: list[tuple[Any, Any]]) -> tuple[Any, Any]:
    for value, source in candidates:
        if _text_or_none(value) is not None:
            return value, source
    return pd.NA, pd.NA


def _candidate(value: Any, source: Any) -> tuple[Any, Any]:
    rating = normalize_rating(value)
    if rating is None:
        return pd.NA, pd.NA
    source_text = _text_or_none(source)
    return rating, source_text or pd.NA


def _smartlab_source_label(value: str) -> str:
    text = value.strip().upper()
    if text == "SMARTLAB_DETAIL":
        return "Smart-Lab detail"
    if text == "SMARTLAB_SCRAPE":
        return "Smart-Lab scrape"
    return "Smart-Lab"


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text
