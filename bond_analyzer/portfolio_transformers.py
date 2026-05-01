from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from bond_analyzer.ui_shared import format_bond_group_label


DEFAULT_BOND_LIKE_TYPES = {"BONDS", "EURO_BONDS"}


def prepare_portfolio_positions(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["SECID"] = data["SECID"].astype(str)
    numeric_columns = [
        "quantity",
        "currentValueRub",
        "balanceValueRub",
        "unrealizedPL",
        "unrealizedPercentPL",
        "currentPrice",
        "faceValue",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["bcs_price_pct_nominal"] = np.where(
        data["faceValue"].fillna(0) > 0,
        data["currentPrice"] / data["faceValue"] * 100.0,
        np.nan,
    )
    return data


def prepare_other_portfolio(
    df: pd.DataFrame,
    *,
    currency_label: Callable[[Any], str],
    position_name_resolver: Callable[[pd.Series], str],
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    data = df.copy()
    data["portfolio_bucket"] = data["instrumentType"].fillna("n/a")
    data["currency"] = data.get("currency", pd.Series(index=data.index, dtype="object")).apply(currency_label)
    data["POSITION_NAME"] = data.apply(position_name_resolver, axis=1)
    return data


def attach_universe_to_positions(positions: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    if positions.empty or universe.empty:
        return positions.copy()

    pos = positions.copy()
    pos["board"] = pos.get("board", pd.Series(index=pos.index, dtype="string")).fillna("").astype(str)

    market = universe.copy()
    market["BOARDID"] = market.get("BOARDID", pd.Series(index=market.index, dtype="string")).fillna("").astype(str)
    market["turnover_rub"] = pd.to_numeric(market.get("turnover_rub"), errors="coerce").fillna(-1.0)

    preferred = market.merge(
        pos[["SECID", "board"]].drop_duplicates(),
        left_on=["SECID", "BOARDID"],
        right_on=["SECID", "board"],
        how="left",
    )
    preferred["board_match"] = preferred["board"].notna().astype(int)
    preferred = preferred.sort_values(["SECID", "board_match", "turnover_rub"], ascending=[True, False, False])
    best = preferred.drop_duplicates(subset=["SECID"], keep="first").drop(columns=["board"], errors="ignore")
    return pos.merge(best, on="SECID", how="left", suffixes=("", "_ISS"))


def enrich_stock_portfolio(
    df: pd.DataFrame,
    *,
    stock_meta: pd.DataFrame | None = None,
    first_not_null: Callable[[pd.DataFrame, list[str]], pd.Series],
    indices_loader: Callable[[str], pd.DataFrame],
    sector_inferer: Callable[[pd.DataFrame], str],
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    data = df.copy()
    if stock_meta is not None and not stock_meta.empty:
        meta = stock_meta.copy()
        meta["SECID"] = meta["SECID"].astype(str)
        meta = meta.rename(
            columns={
                "businessSector": "BCS_BUSINESS_SECTOR",
                "businessSectorId": "BCS_BUSINESS_SECTOR_ID",
                "issuerName": "BCS_ISSUER_NAME",
                "dividendYield": "BCS_DIVIDEND_YIELD",
                "mktcap": "BCS_MKTCAP",
            }
        )
        data = data.merge(meta, on="SECID", how="left")

    data["instrumentType"] = first_not_null(data, ["instrumentType", "instrumentType_x", "instrumentType_y", "instrumentType_ISS"]).fillna("STOCK")
    data["SECTOR_NAME"] = data.get("SECTOR_NAME", pd.Series(index=data.index, dtype="object"))
    data["SECTOR_SOURCE"] = pd.Series(pd.NA, index=data.index, dtype="object")
    if "BCS_BUSINESS_SECTOR" in data.columns:
        bcs_sector = data["BCS_BUSINESS_SECTOR"].fillna("").astype(str).str.strip()
        bcs_mask = bcs_sector.ne("")
        data.loc[bcs_mask, "SECTOR_NAME"] = bcs_sector[bcs_mask]
        data.loc[bcs_mask, "SECTOR_SOURCE"] = "BCS"

    for secid in data["SECID"].dropna().astype(str).unique().tolist():
        current_sector = data.loc[data["SECID"].eq(secid), "SECTOR_NAME"].dropna().astype(str).str.strip()
        if not current_sector.empty and any(value and value.lower() != "n/a" for value in current_sector):
            continue
        try:
            indices = indices_loader(secid)
        except Exception:
            indices = pd.DataFrame()
        sector = sector_inferer(indices)
        if sector and sector != "n/a":
            data.loc[data["SECID"].eq(secid), "SECTOR_NAME"] = sector
            data.loc[data["SECID"].eq(secid), "SECTOR_SOURCE"] = "MOEX indices"

    data["portfolio_bucket"] = data["SECTOR_NAME"].fillna("Акции / без сектора")
    return data


def finalize_portfolio(
    df: pd.DataFrame,
    total_portfolio_value: float,
    *,
    currency_label: Callable[[Any], str],
    smartlab_section_label: Callable[[Any], str],
    bond_mask: Callable[[pd.DataFrame], pd.Series],
    position_name_resolver: Callable[[pd.Series], str],
) -> pd.DataFrame:
    data = df.copy()
    data["currency"] = data.get("currency", pd.Series(index=data.index, dtype="object")).apply(currency_label)
    if "SMARTLAB_SECTION" in data.columns:
        data["SMARTLAB_SECTION"] = data["SMARTLAB_SECTION"].apply(smartlab_section_label)
    else:
        data["SMARTLAB_SECTION"] = pd.NA

    if "portfolio_bucket" not in data.columns:
        data["portfolio_bucket"] = pd.NA
    bond_bucket = bond_mask(data)
    if bond_bucket.any():
        data.loc[bond_bucket, "portfolio_bucket"] = data.loc[bond_bucket].apply(
            lambda row: format_bond_group_label(
                row.get("SMARTLAB_SECTION"),
                bond_type=row.get("BONDTYPE"),
                issuer_type=row.get("issuer_type"),
                secid=row.get("SECID"),
            ),
            axis=1,
        )
    data["portfolio_bucket"] = data["portfolio_bucket"].fillna(data["instrumentType"].fillna("n/a"))
    data["portfolio_weight_pct"] = data["currentValueRub"] / max(total_portfolio_value, 1.0) * 100.0
    data["POSITION_NAME"] = data.apply(position_name_resolver, axis=1)
    return data


def position_name_from_row(row: pd.Series) -> str:
    for key in ("SHORTNAME_SIGNAL", "SHORTNAME", "displayName", "SECNAME", "SECID"):
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return "n/a"


def build_cash_summary(cash: pd.DataFrame, *, currency_label: Callable[[Any], str]) -> pd.DataFrame:
    if cash.empty:
        return pd.DataFrame()
    frame = cash.copy()
    frame["currency"] = frame["currency"].apply(currency_label)
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["currentValueRub"] = pd.to_numeric(frame["currentValueRub"], errors="coerce")
    summary = frame.groupby("currency", as_index=False)[["quantity", "currentValueRub"]].sum()
    return summary.sort_values("currentValueRub", ascending=False)


def instrument_type_series(df: pd.DataFrame, *, bond_like_types: set[str] | None = None) -> pd.Series:
    return df.get("instrumentType", pd.Series(index=df.index, dtype="object")).fillna("").astype(str).str.upper()


def bond_instrument_mask(df: pd.DataFrame, *, bond_like_types: set[str] | None = None) -> pd.Series:
    bond_types = bond_like_types or DEFAULT_BOND_LIKE_TYPES
    return instrument_type_series(df, bond_like_types=bond_types).isin(bond_types)


def stock_instrument_mask(df: pd.DataFrame, *, bond_like_types: set[str] | None = None) -> pd.Series:
    return instrument_type_series(df, bond_like_types=bond_like_types).eq("STOCK")


def slice_by_instrument(df: pd.DataFrame, instrument_type: str, *, bond_like_types: set[str] | None = None) -> pd.DataFrame:
    if df.empty or "instrumentType" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    kind = str(instrument_type or "").strip().upper()
    if kind == "BONDS":
        mask = bond_instrument_mask(df, bond_like_types=bond_like_types)
    elif kind == "STOCK":
        mask = stock_instrument_mask(df, bond_like_types=bond_like_types)
    else:
        mask = instrument_type_series(df, bond_like_types=bond_like_types).eq(kind)
    return df.loc[mask].copy()
