from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

import numpy as np
import pandas as pd


PERFORMANCE_HISTORY_COLUMNS = [
    "account_id",
    "source_name",
    "period_start",
    "period_end",
    "assets_start",
    "assets_end",
    "deposits",
    "withdrawals",
    "payouts",
    "fees",
    "financial_result_rub",
    "financial_result_pct_effective",
    "net_funding_rub",
]

LIVE_ACCOUNT_SUMMARY_COLUMNS = ["account_id", "current_live_value_rub", "live_positions_count", "live_cash_rows"]
PERFORMANCE_SERIES_COLUMNS = [
    "date",
    "account_id",
    "trade_cashflow_rub",
    "payout_cashflow_rub",
    "implied_funding_rub",
    "net_cashflow_rub",
    "cash_rub",
    "market_value_rub",
    "equity_rub",
    "cumulative_funding_rub",
    "pnl_rub",
    "return_pct",
]
PERFORMANCE_ISSUE_COLUMNS = ["identifier", "instrument_name", "reason"]
PERFORMANCE_EVENT_COLUMNS = ["date", "identifier", "secid", "instrument_name", "event_type", "cashflow_rub", "quantity"]


@dataclass
class AccountPerformanceResult:
    account_id: str
    series: pd.DataFrame
    trade_events: pd.DataFrame
    payout_events: pd.DataFrame
    unresolved_positions: pd.DataFrame
    diagnostics: dict[str, Any]


def build_account_performance_history(
    imported_reports: dict[str, pd.DataFrame],
    *,
    selected_accounts: list[str] | None = None,
) -> pd.DataFrame:
    metadata = imported_reports.get("metadata", pd.DataFrame()).copy()
    account_summary = imported_reports.get("account_summary", pd.DataFrame()).copy()
    if metadata.empty or account_summary.empty:
        return pd.DataFrame(columns=PERFORMANCE_HISTORY_COLUMNS)

    history = account_summary.merge(
        metadata[
            [
                column
                for column in [
                    "source_name",
                    "account_id",
                    "period_start",
                    "period_end",
                    "warnings_count",
                ]
                if column in metadata.columns
            ]
        ],
        on=["source_name", "account_id"],
        how="left",
    )
    if selected_accounts:
        allowed = {str(value) for value in selected_accounts if str(value).strip()}
        history = history[history.get("account_id", pd.Series(index=history.index, dtype="object")).astype(str).isin(allowed)].copy()
    if history.empty:
        return pd.DataFrame(columns=PERFORMANCE_HISTORY_COLUMNS)

    history["period_start"] = pd.to_datetime(history.get("period_start"), errors="coerce")
    history["period_end"] = pd.to_datetime(history.get("period_end"), errors="coerce")
    for column in [
        "assets_start",
        "assets_end",
        "deposits",
        "withdrawals",
        "payouts",
        "fees",
        "financial_result",
        "financial_result_pct",
    ]:
        if column in history.columns:
            history[column] = pd.to_numeric(history[column], errors="coerce")

    history["net_funding_rub"] = (
        pd.to_numeric(history.get("deposits"), errors="coerce").fillna(0.0)
        - pd.to_numeric(history.get("withdrawals"), errors="coerce").fillna(0.0)
    )
    history["financial_result_rub"] = pd.to_numeric(history.get("financial_result"), errors="coerce")
    pct_from_pdf = pd.to_numeric(history.get("financial_result_pct"), errors="coerce")
    pct_fallback = np.where(
        history["net_funding_rub"].abs() > 0.0,
        history["financial_result_rub"] / history["net_funding_rub"] * 100.0,
        np.nan,
    )
    history["financial_result_pct_effective"] = pd.Series(pct_from_pdf, index=history.index).fillna(pd.Series(pct_fallback, index=history.index))
    history = history.drop_duplicates(subset=["account_id", "period_end", "source_name"], keep="last")
    history = history.sort_values(["account_id", "period_end", "source_name"], ascending=[True, True, True], na_position="last")
    return history.reset_index(drop=True)


def build_live_account_value_summary(portfolio_raw: pd.DataFrame) -> pd.DataFrame:
    if portfolio_raw.empty or "account" not in portfolio_raw.columns:
        return pd.DataFrame(columns=LIVE_ACCOUNT_SUMMARY_COLUMNS)

    data = portfolio_raw.copy()
    data["account_id"] = data.get("account", pd.Series(index=data.index, dtype="object")).astype(str)
    data["type"] = data.get("type", pd.Series(index=data.index, dtype="object")).astype(str)
    data["currentValueRub"] = pd.to_numeric(data.get("currentValueRub"), errors="coerce").fillna(0.0)
    grouped = (
        data.groupby("account_id", as_index=False)
        .agg(
            current_live_value_rub=("currentValueRub", "sum"),
            live_positions_count=("type", lambda values: int(pd.Series(values).astype(str).eq("depoLimit").sum())),
            live_cash_rows=("type", lambda values: int(pd.Series(values).astype(str).eq("moneyLimit").sum())),
        )
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    return grouped


def build_account_performance_result(
    imported_reports: dict[str, pd.DataFrame],
    *,
    account_id: str,
    end_date: date,
    reference_loader: Callable[[str], dict[str, Any]],
    price_history_loader: Callable[[str, str, str, str], pd.DataFrame],
    bondization_loader: Callable[[str], dict[str, pd.DataFrame]],
    dividends_loader: Callable[[str], pd.DataFrame],
    live_portfolio_raw: pd.DataFrame | None = None,
) -> AccountPerformanceResult:
    open_positions = _latest_open_positions(imported_reports, account_id=account_id)
    closed_positions = _deduplicated_closed_positions(imported_reports, account_id=account_id)

    normalized_open = _normalize_position_frame(open_positions, status="open")
    normalized_closed = _normalize_position_frame(closed_positions, status="closed")
    positions = pd.concat([normalized_open, normalized_closed], ignore_index=True, sort=False)

    if positions.empty:
        return _empty_performance_result(
            account_id=account_id,
            live_portfolio_raw=live_portfolio_raw,
            unresolved_positions=pd.DataFrame(columns=PERFORMANCE_ISSUE_COLUMNS),
            positions_total=0,
            resolved_positions=0,
        )

    references, unresolved = _resolve_position_references(positions, reference_loader=reference_loader)
    if references.empty:
        return _empty_performance_result(
            account_id=account_id,
            live_portfolio_raw=live_portfolio_raw,
            unresolved_positions=unresolved,
            positions_total=int(len(positions)),
            resolved_positions=0,
        )

    positions = positions.merge(references, on="identifier", how="inner")
    positions["open_date"] = pd.to_datetime(positions["open_date"], errors="coerce").dt.normalize()
    positions["close_date"] = pd.to_datetime(positions["close_date"], errors="coerce").dt.normalize()
    positions = positions.dropna(subset=["open_date"])
    if positions.empty:
        return _empty_performance_result(
            account_id=account_id,
            live_portfolio_raw=live_portfolio_raw,
            unresolved_positions=unresolved,
            positions_total=int(len(positions)),
            resolved_positions=int(len(positions["identifier"].dropna().unique())),
        )

    start_ts = pd.to_datetime(positions["open_date"], errors="coerce").min()
    end_ts = pd.Timestamp(end_date).normalize()
    if pd.isna(start_ts) or end_ts < start_ts:
        return _empty_performance_result(
            account_id=account_id,
            live_portfolio_raw=live_portfolio_raw,
            unresolved_positions=unresolved,
            positions_total=int(len(positions)),
            resolved_positions=int(len(positions["identifier"].dropna().unique())),
        )

    calendar = pd.date_range(start=start_ts, end=end_ts, freq="D")
    trade_events = _build_trade_events(positions)
    quantity_by_security = _build_quantity_series(positions, calendar)
    price_history, price_issues = _load_price_history(
        positions,
        start_ts,
        end_ts,
        calendar,
        price_history_loader=price_history_loader,
    )
    payout_events, payout_issues = _build_payout_events(
        positions,
        quantity_by_security,
        start_ts,
        end_ts,
        bondization_loader=bondization_loader,
        dividends_loader=dividends_loader,
    )

    unresolved_all = (
        pd.concat([unresolved, price_issues, payout_issues], ignore_index=True, sort=False)
        .drop_duplicates()
        .reset_index(drop=True)
    )
    series = _build_equity_series(
        account_id=account_id,
        calendar=calendar,
        quantity_by_security=quantity_by_security,
        price_history=price_history,
        trade_events=trade_events,
        payout_events=payout_events,
    )
    diagnostics = _build_live_gap_diagnostics(
        account_id,
        live_portfolio_raw,
        float(series["equity_rub"].iloc[-1]) if not series.empty else 0.0,
        float(series["cash_rub"].iloc[-1]) if not series.empty else 0.0,
        float(series["market_value_rub"].iloc[-1]) if not series.empty else 0.0,
    )
    diagnostics.update(
        {
            "positions_total": int(len(positions)),
            "resolved_positions": int(len(positions["identifier"].dropna().unique())),
            "unresolved_positions": int(len(unresolved_all)),
            "start_date": start_ts.date().isoformat(),
            "end_date": end_ts.date().isoformat(),
        }
    )

    return AccountPerformanceResult(
        account_id=account_id,
        series=series,
        trade_events=trade_events,
        payout_events=payout_events,
        unresolved_positions=unresolved_all,
        diagnostics=diagnostics,
    )


def _empty_performance_result(
    *,
    account_id: str,
    live_portfolio_raw: pd.DataFrame | None,
    unresolved_positions: pd.DataFrame,
    positions_total: int,
    resolved_positions: int,
) -> AccountPerformanceResult:
    diagnostics = _build_live_gap_diagnostics(account_id, live_portfolio_raw, 0.0, 0.0, 0.0)
    diagnostics.update(
        {
            "positions_total": int(positions_total),
            "resolved_positions": int(resolved_positions),
            "unresolved_positions": int(len(unresolved_positions)),
            "start_date": pd.NA,
            "end_date": pd.NA,
        }
    )
    return AccountPerformanceResult(
        account_id=account_id,
        series=pd.DataFrame(columns=PERFORMANCE_SERIES_COLUMNS),
        trade_events=pd.DataFrame(columns=PERFORMANCE_EVENT_COLUMNS),
        payout_events=pd.DataFrame(columns=PERFORMANCE_EVENT_COLUMNS),
        unresolved_positions=unresolved_positions.reset_index(drop=True),
        diagnostics=diagnostics,
    )


def _latest_open_positions(imported_reports: dict[str, pd.DataFrame], *, account_id: str) -> pd.DataFrame:
    metadata = imported_reports.get("metadata", pd.DataFrame()).copy()
    open_positions = imported_reports.get("open_positions", pd.DataFrame()).copy()
    if metadata.empty or open_positions.empty:
        return pd.DataFrame()

    meta = metadata.copy()
    meta = meta[meta.get("account_id", pd.Series(index=meta.index, dtype="object")).astype(str).eq(str(account_id))].copy()
    if meta.empty:
        return pd.DataFrame()
    meta["period_end_dt"] = pd.to_datetime(meta.get("period_end"), errors="coerce")
    latest_period_end = meta["period_end_dt"].max()
    if pd.notna(latest_period_end):
        meta = meta[meta["period_end_dt"].eq(latest_period_end)].copy()
    latest_hashes = set(meta.get("report_hash", pd.Series(dtype="object")).dropna().astype(str).tolist())

    data = open_positions.copy()
    data = data[data.get("account_id", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(account_id))].copy()
    if data.empty:
        return pd.DataFrame()
    if latest_hashes and "report_hash" in data.columns:
        data = data[data["report_hash"].astype(str).isin(latest_hashes)].copy()
    return data.reset_index(drop=True)


def _deduplicated_closed_positions(imported_reports: dict[str, pd.DataFrame], *, account_id: str) -> pd.DataFrame:
    data = imported_reports.get("closed_positions", pd.DataFrame()).copy()
    if data.empty:
        return pd.DataFrame()
    data = data[data.get("account_id", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(account_id))].copy()
    if data.empty:
        return pd.DataFrame()

    data["identifier"] = data.apply(_position_identifier, axis=1)
    data["open_date_dt"] = pd.to_datetime(data.get("open_date"), errors="coerce")
    data["close_date_dt"] = pd.to_datetime(data.get("close_date"), errors="coerce")
    data["quantity_num"] = pd.to_numeric(data.get("quantity"), errors="coerce")
    data["buy_price_num"] = pd.to_numeric(data.get("buy_price_per_unit"), errors="coerce")
    data["sell_price_num"] = pd.to_numeric(data.get("sell_price_per_unit"), errors="coerce")
    data["report_period_end_dt"] = pd.to_datetime(data.get("report_period_end"), errors="coerce")
    dedup_columns = ["account_id", "identifier", "open_date_dt", "close_date_dt", "quantity_num", "buy_price_num", "sell_price_num"]
    data = data.sort_values(["report_period_end_dt", "source_name"], ascending=[False, False], na_position="last")
    data = data.drop_duplicates(subset=dedup_columns, keep="first")
    return data.reset_index(drop=True)


def _normalize_position_frame(frame: pd.DataFrame, *, status: str) -> pd.DataFrame:
    columns = [
        "identifier",
        "instrument_name",
        "asset_type",
        "open_date",
        "close_date",
        "quantity",
        "buy_total",
        "sell_total",
        "currency",
        "status",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    data = frame.copy()
    data["identifier"] = data.apply(_position_identifier, axis=1)
    data["instrument_name"] = data.get("instrument_name", pd.Series(index=data.index, dtype="object"))
    data["asset_type"] = data.get("asset_type", pd.Series(index=data.index, dtype="object"))
    data["open_date"] = pd.to_datetime(
        data.get("open_date", pd.Series(index=data.index, dtype="object")),
        errors="coerce",
    ).dt.normalize()
    data["close_date"] = pd.to_datetime(
        data.get("close_date", pd.Series(index=data.index, dtype="object")),
        errors="coerce",
    ).dt.normalize()
    data["quantity"] = pd.to_numeric(data.get("quantity"), errors="coerce")
    data["buy_total"] = pd.to_numeric(data.get("buy_total"), errors="coerce")
    data["sell_total"] = pd.to_numeric(data.get("sell_total"), errors="coerce")
    data["currency"] = data.get("currency", pd.Series(index=data.index, dtype="object")).astype(str).str.upper()
    data["status"] = status

    data = data[data["identifier"].notna()].copy()
    data = data[data["currency"].eq("RUB")].copy()
    data = data[data["quantity"].fillna(0).gt(0)].copy()
    data = data[data["open_date"].notna()].copy()
    data = data[data["buy_total"].fillna(0).gt(0)].copy()
    if status == "closed":
        data = data[data["close_date"].notna()].copy()
        data = data[data["sell_total"].fillna(0).gt(0)].copy()

    return data[columns].reset_index(drop=True)


def _position_identifier(row: pd.Series) -> str | Any:
    for key in ["suggested_ticker", "parsed_ticker", "ticker"]:
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return pd.NA


def _resolve_position_references(
    positions: pd.DataFrame,
    *,
    reference_loader: Callable[[str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []
    for identifier in sorted(positions["identifier"].dropna().astype(str).unique().tolist()):
        try:
            reference = reference_loader(identifier) or {}
        except Exception as err:  # noqa: BLE001
            unresolved_rows.append({"identifier": identifier, "instrument_name": pd.NA, "reason": f"reference lookup failed: {err}"})
            continue

        secid = _text_or_none(reference.get("SECID"))
        market = _market_from_reference(reference)
        if not secid or not market:
            unresolved_rows.append({"identifier": identifier, "instrument_name": pd.NA, "reason": "MOEX не вернул торговый SECID/market"})
            continue

        resolved_rows.append(
            {
                "identifier": identifier,
                "secid": secid,
                "isin": _text_or_none(reference.get("ISIN")) or pd.NA,
                "market": market,
                "emitent_title": _text_or_none(reference.get("EMITENT_TITLE")) or pd.NA,
            }
        )

    resolved = pd.DataFrame(resolved_rows)
    unresolved = pd.DataFrame(unresolved_rows, columns=PERFORMANCE_ISSUE_COLUMNS)
    return resolved, unresolved


def _market_from_reference(reference: dict[str, Any]) -> str | None:
    group_text = _text_or_none(reference.get("GROUP")) or ""
    type_text = _text_or_none(reference.get("TYPE")) or ""
    combined = f"{group_text} {type_text}".lower()
    if "bond" in combined:
        return "bonds"
    if "share" in combined or "stock" in combined:
        return "shares"
    return None


def _build_trade_events(positions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in positions.iterrows():
        rows.append(
            {
                "date": row["open_date"],
                "identifier": row["identifier"],
                "secid": row["secid"],
                "instrument_name": row["instrument_name"],
                "event_type": "buy",
                "cashflow_rub": -float(pd.to_numeric(row["buy_total"], errors="coerce") or 0.0),
                "quantity": float(pd.to_numeric(row["quantity"], errors="coerce") or 0.0),
            }
        )
        if str(row.get("status")) == "closed" and pd.notna(row.get("close_date")):
            rows.append(
                {
                    "date": row["close_date"],
                    "identifier": row["identifier"],
                    "secid": row["secid"],
                    "instrument_name": row["instrument_name"],
                    "event_type": "sell",
                    "cashflow_rub": float(pd.to_numeric(row["sell_total"], errors="coerce") or 0.0),
                    "quantity": float(pd.to_numeric(row["quantity"], errors="coerce") or 0.0),
                }
            )
    if not rows:
        return pd.DataFrame(columns=PERFORMANCE_EVENT_COLUMNS)
    data = pd.DataFrame(rows)
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    return data.sort_values(["date", "event_type", "secid"]).reset_index(drop=True)


def _build_quantity_series(positions: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    events: list[dict[str, Any]] = []
    for _, row in positions.iterrows():
        qty = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if qty <= 0:
            continue
        events.append({"date": row["open_date"], "secid": row["secid"], "quantity_delta": qty})
        if str(row.get("status")) == "closed" and pd.notna(row.get("close_date")):
            events.append({"date": row["close_date"], "secid": row["secid"], "quantity_delta": -qty})
    if not events:
        return pd.DataFrame(index=calendar)

    frame = pd.DataFrame(events)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    grouped = frame.groupby(["date", "secid"], as_index=False)["quantity_delta"].sum()
    pivot = grouped.pivot(index="date", columns="secid", values="quantity_delta").fillna(0.0)
    pivot = pivot.reindex(calendar, fill_value=0.0).sort_index()
    return pivot.cumsum()


def _load_price_history(
    positions: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    calendar: pd.DatetimeIndex,
    *,
    price_history_loader: Callable[[str, str, str, str], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    issues: list[dict[str, Any]] = []

    references = positions[["identifier", "instrument_name", "secid", "market"]].drop_duplicates()
    for _, ref in references.iterrows():
        secid = str(ref["secid"])
        market = str(ref["market"])
        try:
            history = price_history_loader(secid, market, start_ts.date().isoformat(), end_ts.date().isoformat())
        except Exception as err:  # noqa: BLE001
            issues.append({"identifier": ref["identifier"], "instrument_name": ref["instrument_name"], "reason": f"history load failed: {err}"})
            continue
        prepared = _prepare_price_history(history, secid=secid, market=market, calendar=calendar)
        if prepared.empty:
            issues.append({"identifier": ref["identifier"], "instrument_name": ref["instrument_name"], "reason": "MOEX history пустая или без RUB close"})
            continue
        frames.append(prepared)

    price_history = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "secid", "close_rub"])
    issues_df = pd.DataFrame(issues, columns=PERFORMANCE_ISSUE_COLUMNS)
    return price_history, issues_df


def _prepare_price_history(history: pd.DataFrame, *, secid: str, market: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame()
    data = history.copy()
    data.columns = [str(column).upper() for column in data.columns]
    if "TRADEDATE" not in data.columns:
        return pd.DataFrame()

    date_series = pd.to_datetime(data["TRADEDATE"], errors="coerce").dt.normalize()
    price_series = None
    for column in ["CLOSE", "LEGALCLOSEPRICE", "MARKETPRICE3", "MARKETPRICE2", "WAPRICE", "ADMITTEDQUOTE", "OPEN"]:
        if column not in data.columns:
            continue
        candidate = pd.to_numeric(data[column], errors="coerce")
        if candidate.notna().any():
            price_series = candidate
            break
    if price_series is None:
        return pd.DataFrame()

    currency_col = data.get("CURRENCYID", pd.Series(index=data.index, dtype="object")).astype(str).str.upper()
    valid_currency = currency_col.isin({"RUB", "SUR", "RUR"}) | currency_col.eq("NAN")
    data = pd.DataFrame({"date": date_series, "close_rub": price_series, "valid_currency": valid_currency})
    data = data.dropna(subset=["date", "close_rub"])
    data = data[data["valid_currency"]].copy()
    if data.empty:
        return pd.DataFrame()

    data = data.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    data = data.reindex(calendar)
    data["close_rub"] = pd.to_numeric(data["close_rub"], errors="coerce").ffill().bfill()
    data = data.dropna(subset=["close_rub"]).reset_index().rename(columns={"index": "date"})
    data["secid"] = secid
    data["market"] = market
    return data[["date", "secid", "market", "close_rub"]]


def _build_payout_events(
    positions: pd.DataFrame,
    quantity_by_security: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    bondization_loader: Callable[[str], dict[str, pd.DataFrame]],
    dividends_loader: Callable[[str], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    references = positions[["identifier", "instrument_name", "secid", "market", "asset_type"]].drop_duplicates()

    for _, ref in references.iterrows():
        secid = str(ref["secid"])
        asset_type = _text_or_none(ref.get("asset_type")) or ""
        if secid not in quantity_by_security.columns:
            continue
        quantity_series = quantity_by_security[secid]

        if "облига" in asset_type.lower():
            try:
                payload = bondization_loader(secid) or {}
            except Exception as err:  # noqa: BLE001
                issues.append(
                    {
                        "identifier": ref["identifier"],
                        "instrument_name": ref["instrument_name"],
                        "reason": f"bondization load failed: {err}",
                    }
                )
                continue
            rows.extend(_bond_payout_rows(ref, payload, quantity_series, start_ts, end_ts))
        else:
            try:
                dividends = dividends_loader(secid)
            except Exception as err:  # noqa: BLE001
                issues.append(
                    {
                        "identifier": ref["identifier"],
                        "instrument_name": ref["instrument_name"],
                        "reason": f"dividends load failed: {err}",
                    }
                )
                continue
            rows.extend(_dividend_payout_rows(ref, dividends, quantity_series, start_ts, end_ts))

    if not rows:
        return (
            pd.DataFrame(columns=PERFORMANCE_EVENT_COLUMNS),
            pd.DataFrame(issues, columns=PERFORMANCE_ISSUE_COLUMNS),
        )
    events = pd.DataFrame(rows)
    events["date"] = pd.to_datetime(events["date"], errors="coerce").dt.normalize()
    events = events.dropna(subset=["date"])
    return (
        events.sort_values(["date", "event_type", "secid"]).reset_index(drop=True),
        pd.DataFrame(issues, columns=PERFORMANCE_ISSUE_COLUMNS),
    )


def _bond_payout_rows(
    ref: pd.Series,
    payload: dict[str, pd.DataFrame],
    quantity_series: pd.Series,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    coupons = payload.get("coupons", pd.DataFrame()).copy()
    if not coupons.empty:
        coupons["event_date"] = pd.to_datetime(coupons.get("coupondate"), errors="coerce").dt.normalize()
        coupons["per_unit_cashflow"] = pd.to_numeric(coupons.get("value_rub"), errors="coerce").fillna(pd.to_numeric(coupons.get("value"), errors="coerce"))
        coupons = coupons[(coupons["event_date"] >= start_ts) & (coupons["event_date"] <= end_ts)]
        for _, row in coupons.dropna(subset=["event_date", "per_unit_cashflow"]).iterrows():
            qty = float(quantity_series.get(row["event_date"], 0.0))
            if qty <= 0:
                continue
            rows.append(
                {
                    "date": row["event_date"],
                    "identifier": ref["identifier"],
                    "secid": ref["secid"],
                    "instrument_name": ref["instrument_name"],
                    "event_type": "coupon",
                    "cashflow_rub": float(row["per_unit_cashflow"]) * qty,
                    "quantity": qty,
                }
            )

    amortizations = payload.get("amortizations", pd.DataFrame()).copy()
    if not amortizations.empty:
        amortizations["event_date"] = pd.to_datetime(amortizations.get("amortdate"), errors="coerce").dt.normalize()
        amortizations["per_unit_cashflow"] = pd.to_numeric(amortizations.get("value_rub"), errors="coerce").fillna(pd.to_numeric(amortizations.get("value"), errors="coerce"))
        amortizations = amortizations[(amortizations["event_date"] >= start_ts) & (amortizations["event_date"] <= end_ts)]
        for _, row in amortizations.dropna(subset=["event_date", "per_unit_cashflow"]).iterrows():
            qty = float(quantity_series.get(row["event_date"], 0.0))
            if qty <= 0:
                continue
            rows.append(
                {
                    "date": row["event_date"],
                    "identifier": ref["identifier"],
                    "secid": ref["secid"],
                    "instrument_name": ref["instrument_name"],
                    "event_type": "principal",
                    "cashflow_rub": float(row["per_unit_cashflow"]) * qty,
                    "quantity": qty,
                }
            )
    return rows


def _dividend_payout_rows(
    ref: pd.Series,
    dividends: pd.DataFrame,
    quantity_series: pd.Series,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> list[dict[str, Any]]:
    if dividends.empty:
        return []
    data = dividends.copy()
    data["event_date"] = pd.to_datetime(data.get("registryclosedate"), errors="coerce").dt.normalize()
    data["per_unit_cashflow"] = pd.to_numeric(data.get("value"), errors="coerce")
    data["currencyid"] = data.get("currencyid", pd.Series(index=data.index, dtype="object")).astype(str).str.upper()
    data = data[(data["event_date"] >= start_ts) & (data["event_date"] <= end_ts)]
    data = data[data["currencyid"].isin({"RUB", "SUR", "RUR"})]

    rows: list[dict[str, Any]] = []
    for _, row in data.dropna(subset=["event_date", "per_unit_cashflow"]).iterrows():
        qty = float(quantity_series.get(row["event_date"], 0.0))
        if qty <= 0:
            continue
        rows.append(
            {
                "date": row["event_date"],
                "identifier": ref["identifier"],
                "secid": ref["secid"],
                "instrument_name": ref["instrument_name"],
                "event_type": "dividend",
                "cashflow_rub": float(row["per_unit_cashflow"]) * qty,
                "quantity": qty,
            }
        )
    return rows


def _build_equity_series(
    *,
    account_id: str,
    calendar: pd.DatetimeIndex,
    quantity_by_security: pd.DataFrame,
    price_history: pd.DataFrame,
    trade_events: pd.DataFrame,
    payout_events: pd.DataFrame,
) -> pd.DataFrame:
    if len(calendar) == 0:
        return pd.DataFrame(columns=PERFORMANCE_SERIES_COLUMNS)

    if price_history.empty or quantity_by_security.empty:
        market_value = pd.Series(0.0, index=calendar, dtype="float64")
    else:
        prices = price_history.pivot(index="date", columns="secid", values="close_rub").reindex(calendar).ffill().bfill().fillna(0.0)
        common_cols = [column for column in quantity_by_security.columns if column in prices.columns]
        if not common_cols:
            market_value = pd.Series(0.0, index=calendar, dtype="float64")
        else:
            market_value = (quantity_by_security[common_cols].fillna(0.0) * prices[common_cols].fillna(0.0)).sum(axis=1)

    trade_daily = (
        trade_events.groupby("date", as_index=True)["cashflow_rub"].sum().reindex(calendar, fill_value=0.0)
        if not trade_events.empty
        else pd.Series(0.0, index=calendar, dtype="float64")
    )
    payout_daily = (
        payout_events.groupby("date", as_index=True)["cashflow_rub"].sum().reindex(calendar, fill_value=0.0)
        if not payout_events.empty
        else pd.Series(0.0, index=calendar, dtype="float64")
    )

    rows: list[dict[str, Any]] = []
    cash_balance = 0.0
    cumulative_funding = 0.0
    for point in calendar:
        trade_cashflow = float(trade_daily.get(point, 0.0))
        payout_cashflow = float(payout_daily.get(point, 0.0))
        cash_balance += trade_cashflow + payout_cashflow
        implied_funding = 0.0
        if cash_balance < 0:
            implied_funding = -cash_balance
            cash_balance = 0.0
            cumulative_funding += implied_funding
        equity = float(cash_balance + market_value.get(point, 0.0))
        pnl = equity - cumulative_funding
        return_pct = pnl / cumulative_funding * 100.0 if cumulative_funding > 0 else np.nan
        rows.append(
            {
                "date": point,
                "account_id": account_id,
                "trade_cashflow_rub": trade_cashflow,
                "payout_cashflow_rub": payout_cashflow,
                "implied_funding_rub": implied_funding,
                "net_cashflow_rub": trade_cashflow + payout_cashflow + implied_funding,
                "cash_rub": cash_balance,
                "market_value_rub": float(market_value.get(point, 0.0)),
                "equity_rub": equity,
                "cumulative_funding_rub": cumulative_funding,
                "pnl_rub": pnl,
                "return_pct": return_pct,
            }
        )
    return pd.DataFrame(rows, columns=PERFORMANCE_SERIES_COLUMNS)


def _build_live_gap_diagnostics(
    account_id: str,
    live_portfolio_raw: pd.DataFrame | None,
    modeled_equity_rub: float,
    modeled_cash_rub: float,
    modeled_market_value_rub: float,
) -> dict[str, Any]:
    live_total_value_rub = 0.0
    live_cash_rub = 0.0
    if isinstance(live_portfolio_raw, pd.DataFrame) and not live_portfolio_raw.empty:
        data = live_portfolio_raw.copy()
        if "account" in data.columns:
            data = data[data.get("account", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(account_id))].copy()
        if not data.empty:
            data["currentValueRub"] = pd.to_numeric(data.get("currentValueRub"), errors="coerce").fillna(0.0)
            live_total_value_rub = float(data["currentValueRub"].sum())
            if "type" in data.columns:
                live_cash_rub = float(data.loc[data["type"].astype(str).eq("moneyLimit"), "currentValueRub"].sum())
    return {
        "live_total_value_rub": live_total_value_rub,
        "live_cash_rub": live_cash_rub,
        "modeled_equity_rub": modeled_equity_rub,
        "modeled_cash_rub": modeled_cash_rub,
        "modeled_market_value_rub": modeled_market_value_rub,
        "live_vs_modeled_gap_rub": live_total_value_rub - modeled_equity_rub,
        "live_cash_gap_rub": live_cash_rub - modeled_cash_rub,
    }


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
