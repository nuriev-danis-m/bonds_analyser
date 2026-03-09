from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd

from bond_analyzer.analytics import RATING_SCALE

DCF_DEFAULT_GAP_THRESHOLD_PCT = 1.5


@dataclass
class RiskFreeCurve:
    tenor_years: np.ndarray
    yields_pct: np.ndarray
    trade_date: pd.Timestamp | None
    source: str

    def yield_for_years(self, years: float | np.ndarray | pd.Series) -> np.ndarray:
        if len(self.tenor_years) == 0:
            return np.zeros(len(np.atleast_1d(years)))

        x = np.asarray(years, dtype=float)
        x = np.nan_to_num(x, nan=float(self.tenor_years.min()))
        x = np.clip(x, float(self.tenor_years.min()), float(self.tenor_years.max()))
        return np.interp(x, self.tenor_years, self.yields_pct)


def run_dcf_valuation(
    universe_df: pd.DataFrame,
    target_df: pd.DataFrame,
    zcyc_df: pd.DataFrame,
    bondization_fetcher: Callable[[str], dict[str, pd.DataFrame]] | None,
    *,
    use_detailed_cashflows: bool = True,
    recovery_rate: float = 0.4,
    gap_threshold_pct: float = DCF_DEFAULT_GAP_THRESHOLD_PCT,
    valuation_date: pd.Timestamp | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    max_workers: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if target_df.empty:
        return pd.DataFrame(), {"curve_source": "n/a", "curve_points": 0}

    curve = build_risk_free_curve(zcyc_df)
    valuation_ts = (
        pd.Timestamp.utcnow().tz_convert(None).normalize()
        if valuation_date is None
        else _to_naive_timestamp(valuation_date).normalize()
    )

    modeled = _attach_spread_model(universe_df, target_df, curve)

    total = int(len(modeled))
    resolved_workers = _resolve_dcf_workers(max_workers=max_workers, total=total, use_detailed_cashflows=use_detailed_cashflows)
    tasks = [(idx, row.copy()) for idx, (_, row) in enumerate(modeled.iterrows(), start=1)]
    rows = _run_dcf_tasks(
        tasks=tasks,
        curve=curve,
        valuation_ts=valuation_ts,
        bondization_fetcher=bondization_fetcher,
        use_detailed_cashflows=use_detailed_cashflows,
        recovery_rate=float(recovery_rate),
        gap_threshold_pct=float(gap_threshold_pct),
        total=total,
        progress_callback=progress_callback,
        max_workers=resolved_workers,
    )

    result_df = pd.DataFrame(rows)
    metadata = {
        "curve_source": curve.source,
        "curve_points": int(len(curve.tenor_years)),
        "curve_trade_date": None if curve.trade_date is None else curve.trade_date.date().isoformat(),
        "target_count": total,
        "processed_count": int(len(result_df)),
        "success_count": int(result_df["dcf_gap_pct"].notna().sum()) if not result_df.empty else 0,
        "parallel_workers": int(resolved_workers),
    }
    return result_df, metadata


def build_risk_free_curve(zcyc_df: pd.DataFrame) -> RiskFreeCurve:
    frame = zcyc_df.copy()
    if frame.empty:
        return RiskFreeCurve(
            tenor_years=np.array([0.25, 1.0, 3.0, 5.0, 10.0]),
            yields_pct=np.array([12.0, 12.0, 12.0, 12.0, 12.0]),
            trade_date=None,
            source="Fallback static",
        )

    for col in [
        "crtduration",
        "clcyield",
        "crtyield",
        "trdyield",
        "askyield",
        "bidyield",
        "bidduration",
        "askduration",
    ]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    if "tradedate" in frame.columns:
        frame["tradedate"] = pd.to_datetime(frame["tradedate"], errors="coerce")
    if "expdate" in frame.columns:
        frame["expdate"] = pd.to_datetime(frame["expdate"], errors="coerce")

    duration = _first_not_null(frame, ["crtduration", "bidduration", "askduration"])
    if duration.notna().sum() == 0 and {"tradedate", "expdate"} <= set(frame.columns):
        duration = (frame["expdate"] - frame["tradedate"]).dt.days

    yields = _first_not_null(frame, ["clcyield", "crtyield", "trdyield", "askyield", "bidyield"])
    tenors = duration / 365.25

    curve_df = pd.DataFrame({"tenor_years": tenors, "yield_pct": yields}).dropna()
    curve_df = curve_df[
        curve_df["tenor_years"].between(0.05, 40, inclusive="both")
        & curve_df["yield_pct"].between(0.01, 60, inclusive="both")
    ]
    if curve_df.empty:
        return RiskFreeCurve(
            tenor_years=np.array([0.25, 1.0, 3.0, 5.0, 10.0]),
            yields_pct=np.array([12.0, 12.0, 12.0, 12.0, 12.0]),
            trade_date=None,
            source="Fallback static",
        )

    curve_df["tenor_round"] = curve_df["tenor_years"].round(4)
    grouped = (
        curve_df.groupby("tenor_round", as_index=False)["yield_pct"]
        .median()
        .rename(columns={"tenor_round": "tenor_years"})
        .sort_values("tenor_years")
    )
    trade_date = None
    if "tradedate" in frame.columns and frame["tradedate"].notna().any():
        trade_date = pd.to_datetime(frame["tradedate"].dropna().iloc[0], errors="coerce")

    return RiskFreeCurve(
        tenor_years=grouped["tenor_years"].to_numpy(dtype=float),
        yields_pct=grouped["yield_pct"].to_numpy(dtype=float),
        trade_date=trade_date,
        source="MOEX ZCYC securities curve",
    )


def _attach_spread_model(universe_df: pd.DataFrame, target_df: pd.DataFrame, curve: RiskFreeCurve) -> pd.DataFrame:
    universe = _prepare_for_spread(universe_df.copy(), curve)
    target = _prepare_for_spread(target_df.copy(), curve)

    eligible = universe[
        universe["ytm_pct"].between(0.1, 60, inclusive="both")
        & universe["years_to_maturity"].between(0.05, 40, inclusive="both")
        & universe["raw_credit_spread_bps"].between(-300, 7000, inclusive="both")
    ].copy()

    stages = [
        (
            "stage_1",
            ["CURRENCYID", "issuer_type", "BONDTYPE", "rating_bucket", "maturity_bucket"],
            "валюта+эмитент+тип+рейтинг+срок",
        ),
        ("stage_2", ["CURRENCYID", "issuer_type", "BONDTYPE", "maturity_bucket"], "валюта+эмитент+тип+срок"),
        ("stage_3", ["CURRENCYID", "BONDTYPE", "maturity_bucket"], "валюта+тип+срок"),
        ("stage_4", ["CURRENCYID", "maturity_bucket"], "валюта+срок"),
        ("stage_5", ["maturity_bucket"], "рынок+срок"),
    ]

    target["dcf_base_spread_bps"] = np.nan
    target["dcf_spread_peer_count"] = np.nan
    target["dcf_spread_source"] = pd.Series(pd.NA, index=target.index, dtype="string")

    for _, keys, source_name in stages:
        agg = (
            eligible.groupby(keys, dropna=False, observed=False)["raw_credit_spread_bps"]
            .agg(["median", "count"])
            .reset_index()
            .rename(columns={"median": "stage_spread_bps", "count": "stage_peer_count"})
        )

        enriched = target.merge(agg, on=keys, how="left")
        stage_spread = pd.to_numeric(enriched["stage_spread_bps"], errors="coerce")
        stage_count = pd.to_numeric(enriched["stage_peer_count"], errors="coerce")
        fill_mask = target["dcf_base_spread_bps"].isna() & stage_spread.notna()
        if fill_mask.any():
            target.loc[fill_mask, "dcf_base_spread_bps"] = stage_spread[fill_mask]
            target.loc[fill_mask, "dcf_spread_peer_count"] = stage_count[fill_mask]
            target.loc[fill_mask, "dcf_spread_source"] = source_name

    market_spread_median = float(eligible["raw_credit_spread_bps"].median()) if not eligible.empty else 350.0
    target["dcf_base_spread_bps"] = target["dcf_base_spread_bps"].fillna(target["raw_credit_spread_bps"])
    target["dcf_base_spread_bps"] = target["dcf_base_spread_bps"].fillna(market_spread_median)
    target["dcf_base_spread_bps"] = target["dcf_base_spread_bps"].clip(-100, 8000)

    liq_score = pd.to_numeric(target.get("liquidity_score"), errors="coerce").fillna(45.0)
    target["dcf_liquidity_spread_bps"] = ((45.0 - liq_score) * 2.2).clip(-70, 320)

    listlevel = pd.to_numeric(target.get("LISTLEVEL"), errors="coerce")
    target["dcf_listlevel_spread_bps"] = np.select(
        [listlevel == 1, listlevel == 2, listlevel == 3],
        [-25.0, 0.0, 45.0],
        default=80.0,
    )

    rating = target.get("rating", pd.Series(index=target.index, dtype="string")).fillna("NR").astype(str)
    target["dcf_unrated_spread_bps"] = np.where(rating.eq("NR"), 60.0, 0.0)

    issuer_type = target.get("issuer_type", pd.Series(index=target.index, dtype="string")).fillna("").astype(str)
    smartlab_section = target.get("SMARTLAB_SECTION", pd.Series(index=target.index, dtype="string")).fillna("").astype(str)
    secname = target.get("SECNAME", pd.Series(index=target.index, dtype="string")).fillna("").astype(str)

    is_government = issuer_type.str.contains("Государственный", regex=False)
    is_subfed = issuer_type.str.contains("Муниципаль", regex=False)
    is_smartlab_treasury = smartlab_section.str.lower().isin(["ofz", "subfed"])
    is_ofz_name = secname.str.lower().str.contains("офз", regex=False)
    treasury_mask = is_government | is_subfed | is_smartlab_treasury | is_ofz_name

    target.loc[treasury_mask, "dcf_base_spread_bps"] = 0.0
    target.loc[treasury_mask, "dcf_liquidity_spread_bps"] = 0.0
    target.loc[treasury_mask, "dcf_unrated_spread_bps"] = 0.0
    target.loc[treasury_mask, "dcf_listlevel_spread_bps"] = 0.0
    target.loc[treasury_mask, "dcf_spread_source"] = "treasury_override"

    target["dcf_final_spread_bps"] = (
        target["dcf_base_spread_bps"]
        + target["dcf_liquidity_spread_bps"]
        + target["dcf_listlevel_spread_bps"]
        + target["dcf_unrated_spread_bps"]
    ).clip(-100, 9000)

    return target


def _prepare_for_spread(df: pd.DataFrame, curve: RiskFreeCurve) -> pd.DataFrame:
    data = df.copy()
    data["ytm_pct"] = pd.to_numeric(data.get("ytm_pct"), errors="coerce")
    data["years_to_maturity"] = pd.to_numeric(data.get("years_to_maturity"), errors="coerce")

    rf = curve.yield_for_years(data["years_to_maturity"].fillna(1.0))
    data["dcf_rf_yield_pct"] = rf
    data["raw_credit_spread_bps"] = (data["ytm_pct"] - data["dcf_rf_yield_pct"]) * 100

    data["rating_bucket"] = data.get("rating", pd.Series(index=data.index, dtype="string")).fillna("NR")
    data["rating_bucket"] = data["rating_bucket"].where(data["rating_bucket"].isin(RATING_SCALE), "NR")
    data["maturity_bucket"] = pd.cut(
        data["years_to_maturity"],
        bins=[0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 100],
        include_lowest=True,
        right=False,
    )
    return data


def _value_single_bond(
    row: pd.Series,
    curve: RiskFreeCurve,
    valuation_date: pd.Timestamp,
    bondization_fetcher: Callable[[str], dict[str, pd.DataFrame]] | None,
    *,
    use_detailed_cashflows: bool,
    recovery_rate: float,
    gap_threshold_pct: float,
) -> dict[str, Any]:
    secid = str(row.get("SECID", ""))
    boardid = str(row.get("BOARDID", ""))
    face_value = _infer_face_value(row)
    accrued = _safe_float(row.get("ACCRUEDINT"), 0.0)
    spread_bps = _safe_float(row.get("dcf_final_spread_bps"), 0.0)
    years_to_maturity = _safe_float(row.get("years_to_maturity"), 0.0)
    rf_mat = float(curve.yield_for_years(np.array([max(years_to_maturity, 0.05)]))[0])

    cashflows = pd.DataFrame(columns=["cash_date", "cashflow"])
    cashflow_source = "synthetic"
    if use_detailed_cashflows and bondization_fetcher is not None and secid:
        try:
            payload = bondization_fetcher(secid)
            detailed = _future_cashflows_from_bondization(payload, valuation_date)
            if not detailed.empty:
                cashflows = detailed
                cashflow_source = "bondization"
        except Exception:  # noqa: BLE001
            cashflows = pd.DataFrame(columns=["cash_date", "cashflow"])

    if cashflows.empty:
        cashflows = _future_cashflows_synthetic(row, valuation_date, face_value)
        cashflow_source = "synthetic" if not cashflows.empty else "none"

    dirty_price_pct = np.nan
    clean_price_pct = np.nan
    if not cashflows.empty and face_value > 0:
        pv = _present_value(cashflows, curve, spread_bps, valuation_date)
        dirty_price_pct = (pv / face_value) * 100
        clean_price_pct = dirty_price_pct - ((accrued / face_value) * 100)

    market_price_pct = _safe_float(row.get("price_pct_nominal"), np.nan)
    dcf_gap_pct = clean_price_pct - market_price_pct if np.isfinite(clean_price_pct) and np.isfinite(market_price_pct) else np.nan
    dcf_signal = _classify_dcf_gap(dcf_gap_pct, gap_threshold_pct)

    hazard = max(spread_bps / 10000, 0.0) / max(1.0 - float(recovery_rate), 0.01)
    implied_pd_1y = (1 - np.exp(-hazard * 1.0)) * 100
    implied_pd_to_mat = (1 - np.exp(-hazard * max(years_to_maturity, 0.01))) * 100

    return {
        "SECID": secid,
        "BOARDID": boardid,
        "dcf_rf_mat_yield_pct": rf_mat,
        "dcf_base_spread_bps": _safe_float(row.get("dcf_base_spread_bps"), np.nan),
        "dcf_liquidity_spread_bps": _safe_float(row.get("dcf_liquidity_spread_bps"), np.nan),
        "dcf_listlevel_spread_bps": _safe_float(row.get("dcf_listlevel_spread_bps"), np.nan),
        "dcf_unrated_spread_bps": _safe_float(row.get("dcf_unrated_spread_bps"), np.nan),
        "dcf_final_spread_bps": spread_bps,
        "dcf_discount_rate_mat_pct": rf_mat + spread_bps / 100.0,
        "dcf_clean_price_pct": clean_price_pct,
        "dcf_dirty_price_pct": dirty_price_pct,
        "dcf_gap_pct": dcf_gap_pct,
        "dcf_signal": dcf_signal,
        "dcf_peer_spread_source": row.get("dcf_spread_source"),
        "dcf_peer_spread_count": row.get("dcf_spread_peer_count"),
        "dcf_cashflow_source": cashflow_source,
        "dcf_num_cashflows": int(len(cashflows)),
        "implied_pd_1y_pct": implied_pd_1y,
        "implied_pd_to_mat_pct": implied_pd_to_mat,
    }


def _future_cashflows_from_bondization(payload: dict[str, pd.DataFrame], valuation_date: pd.Timestamp) -> pd.DataFrame:
    coupons = payload.get("coupons", pd.DataFrame()).copy()
    amorts = payload.get("amortizations", pd.DataFrame()).copy()

    coupon_flows = pd.DataFrame(columns=["cash_date", "cashflow"])
    if not coupons.empty and {"coupondate", "value"} <= set(coupons.columns):
        coupons["coupondate"] = pd.to_datetime(coupons["coupondate"], errors="coerce")
        coupons["value"] = pd.to_numeric(coupons["value"], errors="coerce")
        coupon_flows = coupons[coupons["coupondate"] > valuation_date][["coupondate", "value"]].dropna()
        coupon_flows = coupon_flows.rename(columns={"coupondate": "cash_date", "value": "cashflow"})

    amort_flows = pd.DataFrame(columns=["cash_date", "cashflow"])
    if not amorts.empty and {"amortdate"} <= set(amorts.columns):
        amorts["amortdate"] = pd.to_datetime(amorts["amortdate"], errors="coerce")
        amorts["value"] = pd.to_numeric(
            amorts["value"] if "value" in amorts.columns else pd.Series(np.nan, index=amorts.index),
            errors="coerce",
        )
        amorts["facevalue"] = pd.to_numeric(
            amorts["facevalue"] if "facevalue" in amorts.columns else pd.Series(np.nan, index=amorts.index),
            errors="coerce",
        )
        amorts["valueprc"] = pd.to_numeric(
            amorts["valueprc"] if "valueprc" in amorts.columns else pd.Series(np.nan, index=amorts.index),
            errors="coerce",
        )
        fallback_value = amorts["facevalue"] * (amorts["valueprc"] / 100.0)
        amorts["cashflow_value"] = amorts["value"].fillna(fallback_value)
        amort_flows = amorts[amorts["amortdate"] > valuation_date][["amortdate", "cashflow_value"]].dropna()
        amort_flows = amort_flows.rename(columns={"amortdate": "cash_date", "cashflow_value": "cashflow"})

    combined = pd.concat([coupon_flows, amort_flows], ignore_index=True)
    if combined.empty:
        return combined

    combined["cashflow"] = pd.to_numeric(combined["cashflow"], errors="coerce")
    combined = combined.dropna(subset=["cash_date", "cashflow"])
    combined = combined[combined["cashflow"] > 0]
    combined = combined.groupby("cash_date", as_index=False)["cashflow"].sum().sort_values("cash_date")
    return combined


def _future_cashflows_synthetic(row: pd.Series, valuation_date: pd.Timestamp, face_value: float) -> pd.DataFrame:
    matdate = pd.to_datetime(row.get("MATDATE"), errors="coerce")
    if pd.isna(matdate) or matdate <= valuation_date:
        return pd.DataFrame(columns=["cash_date", "cashflow"])

    coupon_value = pd.to_numeric(row.get("COUPONVALUE"), errors="coerce")
    if pd.isna(coupon_value) or coupon_value <= 0:
        coupon_percent = pd.to_numeric(row.get("COUPONPERCENT"), errors="coerce")
        coupon_period = pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce")
        if pd.notna(coupon_percent) and pd.notna(coupon_period):
            coupon_value = face_value * (coupon_percent / 100.0) * (coupon_period / 365.25)
        else:
            coupon_value = 0.0

    period_days = int(pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce") or 182)
    period_days = max(period_days, 30)
    next_coupon = pd.to_datetime(row.get("NEXTCOUPON"), errors="coerce")
    if pd.isna(next_coupon) or next_coupon <= valuation_date:
        next_coupon = valuation_date + timedelta(days=period_days)

    flows: list[tuple[pd.Timestamp, float]] = []
    cursor = next_coupon
    for _ in range(600):
        if cursor > matdate:
            break
        if coupon_value > 0:
            flows.append((cursor.normalize(), float(coupon_value)))
        cursor = cursor + timedelta(days=period_days)

    flows.append((matdate.normalize(), float(face_value)))
    synthetic = pd.DataFrame(flows, columns=["cash_date", "cashflow"])
    synthetic = synthetic.groupby("cash_date", as_index=False)["cashflow"].sum().sort_values("cash_date")
    synthetic = synthetic[synthetic["cash_date"] > valuation_date]
    return synthetic


def _present_value(
    cashflows: pd.DataFrame,
    curve: RiskFreeCurve,
    spread_bps: float,
    valuation_date: pd.Timestamp,
) -> float:
    terms = ((cashflows["cash_date"] - valuation_date).dt.days / 365.25).clip(lower=1 / 365.25)
    rf = curve.yield_for_years(terms.to_numpy())
    discount_rate = np.clip(rf + spread_bps / 100.0, 0.01, 200.0)
    discount_factors = np.power(1.0 + discount_rate / 100.0, terms.to_numpy())
    pv = float(np.sum(cashflows["cashflow"].to_numpy(dtype=float) / discount_factors))
    return pv


def _infer_face_value(row: pd.Series) -> float:
    for key in ["facevalue_effective", "FACEVALUEONSETTLEDATE", "FACEVALUE", "INITIALFACEVALUE"]:
        value = pd.to_numeric(row.get(key), errors="coerce")
        if pd.notna(value) and value > 0:
            return float(value)
    return 1000.0


def _classify_dcf_gap(gap_pct: float | int | None, threshold_pct: float) -> str:
    if gap_pct is None or pd.isna(gap_pct):
        return "Нет оценки"
    if float(gap_pct) >= float(threshold_pct):
        return "Недооценена (DCF)"
    if float(gap_pct) <= -float(threshold_pct):
        return "Переоценена (DCF)"
    return "Близко к fair (DCF)"


def _first_not_null(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [col for col in columns if col in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index)
    return df[existing].bfill(axis=1).iloc[:, 0]


def _safe_float(value: Any, default: float) -> float:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return float(default)
    return float(numeric)


def _to_naive_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


def _resolve_dcf_workers(max_workers: int | None, total: int, use_detailed_cashflows: bool) -> int:
    if total <= 1:
        return 1
    if max_workers is not None:
        return max(1, min(int(max_workers), total))

    cpu = os.cpu_count() or 4
    suggested = cpu * (2 if use_detailed_cashflows else 1)
    return max(1, min(int(suggested), total, 12))


def _run_dcf_tasks(
    *,
    tasks: list[tuple[int, pd.Series]],
    curve: RiskFreeCurve,
    valuation_ts: pd.Timestamp,
    bondization_fetcher: Callable[[str], dict[str, pd.DataFrame]] | None,
    use_detailed_cashflows: bool,
    recovery_rate: float,
    gap_threshold_pct: float,
    total: int,
    progress_callback: Callable[[int, int, str], None] | None,
    max_workers: int,
) -> list[dict[str, Any]]:
    if max_workers <= 1:
        rows: list[dict[str, Any]] = []
        for idx, row in tasks:
            result = _value_single_bond(
                row=row,
                curve=curve,
                valuation_date=valuation_ts,
                bondization_fetcher=bondization_fetcher,
                use_detailed_cashflows=use_detailed_cashflows,
                recovery_rate=float(recovery_rate),
                gap_threshold_pct=float(gap_threshold_pct),
            )
            rows.append(result)
            if progress_callback is not None:
                progress_callback(idx, total, str(row.get("SECID", "")))
        return rows

    ordered_results: list[tuple[int, dict[str, Any]]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dcf") as executor:
        futures = {
            executor.submit(
                _value_single_bond,
                row=row,
                curve=curve,
                valuation_date=valuation_ts,
                bondization_fetcher=bondization_fetcher,
                use_detailed_cashflows=use_detailed_cashflows,
                recovery_rate=float(recovery_rate),
                gap_threshold_pct=float(gap_threshold_pct),
            ): (idx, str(row.get("SECID", "")))
            for idx, row in tasks
        }

        for future in as_completed(futures):
            idx, secid = futures[future]
            ordered_results.append((idx, future.result()))
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total, secid)

    ordered_results.sort(key=lambda item: item[0])
    return [result for _, result in ordered_results]
