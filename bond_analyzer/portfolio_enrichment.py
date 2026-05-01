from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from bond_analyzer.analytics import normalize_rating
from bond_analyzer.rating_engine import (
    RATING_SOURCE_MODE_AUTO,
    RATING_SOURCE_MODE_BCS,
    RATING_SOURCE_MODE_LABELS,
    RATING_SOURCE_MODE_MOEX,
    RATING_SOURCE_MODE_SMARTLAB,
)


MOEX_RATING_MERGE_COLUMNS = [
    "MOEX_CCI_RATING",
    "MOEX_CCI_RATING_SOURCE",
    "MOEX_CCI_RATING_SCOPE",
    "MOEX_ISSUE_RATING",
    "MOEX_ISSUE_RATING_SOURCE",
    "MOEX_ISSUE_RATING_COUNT",
    "MOEX_ISSUE_RATING_AGENCIES",
    "MOEX_ISSUE_RATING_ROWS_JSON",
    "MOEX_ISSUER_RATING",
    "MOEX_ISSUER_RATING_SOURCE",
    "MOEX_ISSUER_RATING_COUNT",
    "MOEX_ISSUER_RATING_AGENCIES",
    "MOEX_ISSUER_RATING_ROWS_JSON",
]


def attach_bcs_instrument_metadata(df: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    if df.empty or meta is None or meta.empty:
        return df.copy()

    data = df.copy()
    bcs_meta = meta.copy()
    bcs_meta = bcs_meta.rename(columns={"ISIN": "BCS_ISIN"})
    merge_columns = [column for column in bcs_meta.columns if column == "SECID" or column not in data.columns]
    if "SECID" not in merge_columns:
        merge_columns.insert(0, "SECID")
    return data.merge(bcs_meta[merge_columns].drop_duplicates(subset=["SECID"], keep="first"), on="SECID", how="left")


def normalize_registry_identifier(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip().replace(" ", "").upper()
    if not text or text == "NAN":
        return None
    return text


def collect_registry_identifiers(portfolio: pd.DataFrame, imported_reports: dict[str, pd.DataFrame] | None) -> list[str]:
    identifiers: list[str] = []
    if portfolio is not None and not portfolio.empty:
        for column in ["UNIFIED_ISIN", "BCS_ISIN", "SECID"]:
            if column in portfolio.columns:
                identifiers.extend(value for value in (normalize_registry_identifier(item) for item in portfolio[column].tolist()) if value)
    bundle = imported_reports or {}
    for frame_name in ["open_positions", "closed_positions"]:
        frame = bundle.get(frame_name, pd.DataFrame()).copy() if isinstance(bundle, dict) else pd.DataFrame()
        if frame.empty:
            continue
        for column in ["suggested_ticker", "parsed_ticker", "ticker"]:
            if column in frame.columns:
                identifiers.extend(value for value in (normalize_registry_identifier(item) for item in frame[column].tolist()) if value)
    return sorted(dict.fromkeys(identifiers))


def load_moex_archive_lookup(
    identifiers: list[str],
    *,
    archive_loader: Callable[[str], dict[str, Any]],
) -> pd.DataFrame:
    if not identifiers:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for identifier in identifiers:
        try:
            info = archive_loader(identifier)
        except Exception:
            continue
        if info:
            rows.append(info)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def prepare_moex_cci_ratings(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["SECID", "ISIN", *MOEX_RATING_MERGE_COLUMNS])

    data = df.copy()
    data.columns = [str(column).upper() for column in data.columns]

    if {"MOEX_CCI_RATING", "MOEX_ISSUER_RATING"} & set(data.columns):
        prepared = data.copy()
        for column in ["SECID", "ISIN"]:
            if column not in prepared.columns:
                prepared[column] = pd.NA
            prepared[column] = prepared[column].astype("string").str.strip()
        for column in ["MOEX_CCI_RATING", "MOEX_ISSUE_RATING", "MOEX_ISSUER_RATING"]:
            if column in prepared.columns:
                prepared[column] = prepared[column].apply(normalize_rating)
            else:
                prepared[column] = pd.NA
        for column in MOEX_RATING_MERGE_COLUMNS:
            if column not in prepared.columns:
                prepared[column] = pd.NA
        prepared = prepared[
            prepared["MOEX_CCI_RATING"].notna() | prepared["MOEX_ISSUE_RATING"].notna() | prepared["MOEX_ISSUER_RATING"].notna()
        ].copy()
        if prepared.empty:
            return pd.DataFrame(columns=["SECID", "ISIN", *MOEX_RATING_MERGE_COLUMNS])
        return prepared.drop_duplicates(subset=[column for column in ["SECID", "ISIN"] if column in prepared.columns], keep="first")

    secid_col = _first_existing_column(list(data.columns), ["SECID", "SECURITY_ID", "SECURITYID", "SEC_CODE"])
    isin_col = _first_existing_column(list(data.columns), ["ISIN", "SECURITY_ISIN", "ISIN_CODE"])
    rating_col = _first_existing_column(
        list(data.columns),
        ["RATING", "RATING_LEVEL", "RATING_VALUE", "RATING_CODE", "AGGREGATE_RATING", "COMPOSITE_RATING", "LEVEL_NAME"],
    )
    if rating_col is None:
        return pd.DataFrame(columns=["SECID", "ISIN", *MOEX_RATING_MERGE_COLUMNS])

    prepared = pd.DataFrame(index=data.index)
    prepared["SECID"] = data[secid_col] if secid_col else pd.Series(index=data.index, dtype="object")
    prepared["ISIN"] = data[isin_col] if isin_col else pd.Series(index=data.index, dtype="object")
    prepared["MOEX_CCI_RATING"] = data[rating_col].apply(normalize_rating)
    prepared["MOEX_CCI_RATING_SOURCE"] = "MOEX ratings"
    prepared["MOEX_CCI_RATING_SCOPE"] = "issue"
    prepared["MOEX_ISSUE_RATING"] = prepared["MOEX_CCI_RATING"]
    prepared["MOEX_ISSUE_RATING_SOURCE"] = prepared["MOEX_CCI_RATING_SOURCE"]
    prepared["MOEX_ISSUE_RATING_COUNT"] = 1
    prepared["MOEX_ISSUE_RATING_AGENCIES"] = pd.NA
    prepared["MOEX_ISSUE_RATING_ROWS_JSON"] = pd.NA
    prepared["MOEX_ISSUER_RATING"] = pd.NA
    prepared["MOEX_ISSUER_RATING_SOURCE"] = pd.NA
    prepared["MOEX_ISSUER_RATING_COUNT"] = 0
    prepared["MOEX_ISSUER_RATING_AGENCIES"] = pd.NA
    prepared["MOEX_ISSUER_RATING_ROWS_JSON"] = pd.NA
    prepared = prepared[prepared["MOEX_CCI_RATING"].notna()].copy()
    if prepared.empty:
        return pd.DataFrame(columns=["SECID", "ISIN", *MOEX_RATING_MERGE_COLUMNS])
    if "SECID" in prepared.columns:
        prepared["SECID"] = prepared["SECID"].astype(str).str.strip()
    if "ISIN" in prepared.columns:
        prepared["ISIN"] = prepared["ISIN"].astype(str).str.strip()
    return prepared.drop_duplicates(subset=[column for column in ["SECID", "ISIN"] if column in prepared.columns], keep="first")


def attach_moex_cci_ratings(df: pd.DataFrame, cci: pd.DataFrame | None) -> pd.DataFrame:
    data = df.copy()
    for column in MOEX_RATING_MERGE_COLUMNS:
        if column not in data.columns:
            data[column] = pd.NA
    if data.empty or cci is None or cci.empty:
        return data

    secid_frame = cci.copy()
    if "SECID" in secid_frame.columns:
        secid_frame = secid_frame[secid_frame["SECID"].astype(str).str.strip().ne("")].copy()
    if not secid_frame.empty and "SECID" in secid_frame.columns:
        secid_merge = secid_frame[["SECID", *MOEX_RATING_MERGE_COLUMNS]].drop_duplicates(subset=["SECID"], keep="first")
        data = data.merge(secid_merge, on="SECID", how="left", suffixes=("", "_SECID"))
        for column in MOEX_RATING_MERGE_COLUMNS:
            data[column] = data[column].combine_first(data.get(f"{column}_SECID"))
            data = data.drop(columns=[f"{column}_SECID"], errors="ignore")

    isin_key = "UNIFIED_ISIN" if "UNIFIED_ISIN" in data.columns else "ISIN"
    if isin_key in data.columns and "ISIN" in cci.columns:
        isin_merge = cci[["ISIN", *MOEX_RATING_MERGE_COLUMNS]].copy()
        isin_merge = isin_merge[isin_merge["ISIN"].astype(str).str.strip().ne("")].drop_duplicates(subset=["ISIN"], keep="first")
        data = data.merge(isin_merge, left_on=isin_key, right_on="ISIN", how="left", suffixes=("", "_ISIN"))
        for column in MOEX_RATING_MERGE_COLUMNS:
            data[column] = data[column].combine_first(data.get(f"{column}_ISIN"))
            data = data.drop(columns=[f"{column}_ISIN"], errors="ignore")
        data = data.drop(columns=["ISIN_ISIN"], errors="ignore")

    return data


def build_rating_selection_warnings(
    portfolio: pd.DataFrame,
    rating_source_mode: str,
    *,
    bond_mask: Callable[[pd.DataFrame], pd.Series],
) -> pd.DataFrame:
    if portfolio.empty:
        return pd.DataFrame(columns=["Тикер", "Название", "Режим", "Проблема"])

    bond_portfolio = portfolio[bond_mask(portfolio)].copy()
    if bond_portfolio.empty:
        return pd.DataFrame(columns=["Тикер", "Название", "Режим", "Проблема"])

    mode = str(rating_source_mode or RATING_SOURCE_MODE_AUTO).upper()
    rows: list[dict[str, Any]] = []
    for _, row in bond_portfolio.iterrows():
        if pd.notna(row.get("ISSUE_RATING")):
            continue
        secid = str(row.get("SECID") or "").strip()
        name = str(row.get("UNIFIED_NAME") or row.get("POSITION_NAME") or "").strip()
        if mode == RATING_SOURCE_MODE_SMARTLAB:
            problem = "По выбранному источнику Smart-Lab рейтинг выпуска не найден."
        elif mode == RATING_SOURCE_MODE_MOEX:
            problem = "По выбранному источнику MOEX рейтинг выпуска/эмитента не найден."
        elif mode == RATING_SOURCE_MODE_BCS:
            problem = "По выбранному источнику BCS рейтинг выпуска не найден."
        else:
            problem = "Auto не нашел рейтинг выпуска ни в Smart-Lab, ни в MOEX, ни в BCS."
        rows.append(
            {
                "Тикер": secid or pd.NA,
                "Название": name or pd.NA,
                "Режим": RATING_SOURCE_MODE_LABELS.get(mode, mode),
                "Проблема": problem,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["Тикер", "Название", "Режим", "Проблема"])
    return pd.DataFrame(rows)


def _first_existing_column(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {str(column).upper(): column for column in columns}
    for candidate in candidates:
        found = lookup.get(str(candidate).upper())
        if found is not None:
            return found
    return None
