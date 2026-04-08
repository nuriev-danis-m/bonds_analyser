from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd


RATING_SCALE = [
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB+",
    "BB",
    "BB-",
    "B+",
    "B",
    "B-",
    "CCC+",
    "CCC",
    "CCC-",
    "CC",
    "C",
    "D",
    "NR",
]

RATING_PATTERN = re.compile(
    r"(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB-|BB|B\+|B-|B|CCC\+|CCC-|CCC|CC|C|D)"
)

DEFAULT_FAIR_GAP_BPS = 35.0


def enrich_bonds_dataframe(df: pd.DataFrame, ratings_df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = df.copy()

    numeric_columns = [
        "YIELDATWAPRICE",
        "YIELD",
        "YIELDATPREVWAPRICE",
        "CLOSEYIELD",
        "MARKETPRICE",
        "WAPRICE",
        "PREVPRICE",
        "DURATION",
        "VALTODAY_RUR",
        "VALTODAY",
        "NUMTRADES",
        "BIDDEPTHT",
        "OFFERDEPTHT",
        "COUPONPERCENT",
        "COUPONVALUE",
        "COUPONPERIOD",
        "LOTSIZE",
        "ISSUESIZEPLACED",
        "ISSUESIZE",
        "FACEVALUEONSETTLEDATE",
        "FACEVALUE",
        "LISTLEVEL",
    ]
    _to_numeric(data, numeric_columns)

    date_columns = [
        "MATDATE",
        "NEXTCOUPON",
        "OFFERDATE",
        "BUYBACKDATE",
        "CALLOPTIONDATE",
        "PUTOPTIONDATE",
        "SETTLEDATE",
        "DATEYIELDFROMISSUER",
    ]
    _to_datetime(data, date_columns)

    data["ytm_pct"] = _first_non_zero_numeric(
        data,
        ["YIELDATWAPRICE", "YIELD", "YIELDATPREVWAPRICE", "CLOSEYIELD"],
    )
    data["price_pct_nominal"] = _first_not_null(
        data,
        ["MARKETPRICE", "WAPRICE", "PREVPRICE"],
    )
    data["duration_days"] = _first_not_null(data, ["DURATION", "CALLOPTIONDURATION"])
    data["turnover_rub"] = _first_not_null(data, ["VALTODAY_RUR", "VALTODAY"])
    data["issue_size_units"] = _first_not_null(data, ["ISSUESIZEPLACED", "ISSUESIZE"])
    data["facevalue_effective"] = _first_not_null(data, ["FACEVALUEONSETTLEDATE", "FACEVALUE"])
    data["issue_volume_nominal"] = data["issue_size_units"] * data["facevalue_effective"]
    data["issue_volume_bln"] = data["issue_volume_nominal"] / 1_000_000_000

    today = pd.Timestamp(datetime.now(timezone.utc).date())
    data["days_to_maturity"] = (data["MATDATE"] - today).dt.days
    data["years_to_maturity"] = data["days_to_maturity"] / 365.25
    data["days_to_offer"] = (data["OFFERDATE"] - today).dt.days
    data["days_to_offer"] = data["days_to_offer"].where(data["days_to_offer"] >= 0)

    depth = data["BIDDEPTHT"].fillna(0) + data["OFFERDEPTHT"].fillna(0)
    turnover_rank = data["turnover_rub"].fillna(0).rank(pct=True)
    trades_rank = data["NUMTRADES"].fillna(0).rank(pct=True)
    depth_rank = depth.rank(pct=True)
    data["liquidity_score"] = (0.55 * turnover_rank + 0.35 * trades_rank + 0.10 * depth_rank) * 100

    data["issuer_type"] = data.apply(_derive_issuer_type, axis=1)
    data["is_index_linked"] = _contains_any(data.get("BONDTYPE"), ["индекс", "инфляц"], data.index) | _contains_any(
        data.get("BONDSUBTYPE"), ["индекс", "инфляц"], data.index
    )
    data["is_amortizing"] = _contains_any(data.get("BONDTYPE"), ["амортиз"], data.index)
    data["is_floating_coupon"] = _contains_any(data.get("BONDTYPE"), ["флоатер", "плава"], data.index) | _contains_any(
        data.get("BONDSUBTYPE"), ["флоатер", "плава"], data.index
    )
    data["is_structured"] = _contains_any(data.get("BONDTYPE"), ["структур"], data.index)
    data["is_convertible"] = _contains_any(data.get("BONDTYPE"), ["конверт"], data.index)
    data["is_perpetual"] = _contains_any(data.get("BONDSUBTYPE"), ["бессроч"], data.index)
    data["has_offer"] = data["OFFERDATE"].notna()
    data["has_buyback"] = data["BUYBACKDATE"].notna()
    data["has_call_option"] = data["CALLOPTIONDATE"].notna()
    data["has_put_option"] = data["PUTOPTIONDATE"].notna()

    if ratings_df is not None and not ratings_df.empty:
        data = _merge_ratings(data, ratings_df)
    else:
        data["rating_raw"] = pd.NA
        data["rating"] = pd.NA
        data["rating_score"] = pd.Series(float("nan"), index=data.index, dtype="float64")

    data = _add_valuation_signals(data)

    score_base = data["ytm_pct"].rank(pct=True).fillna(0)
    liq_base = data["liquidity_score"].rank(pct=True).fillna(0)
    rating_base = (data["rating_score"].fillna(0) / max(1, len(RATING_SCALE))).fillna(0)
    risk_penalty = data["years_to_maturity"].clip(lower=0).fillna(0).rank(pct=True)
    valuation_base = data["yield_gap_bps"].clip(-300, 300).fillna(0).rank(pct=True)
    data["composite_score"] = (
        (0.45 * score_base)
        + (0.25 * liq_base)
        + (0.15 * rating_base)
        + (0.15 * valuation_base)
        - (0.10 * risk_penalty)
    ) * 100

    return data


def min_rating_score(rating: str) -> int | None:
    normalized = normalize_rating(rating)
    if normalized is None:
        return None

    scale_map = {name: len(RATING_SCALE) - idx for idx, name in enumerate(RATING_SCALE)}
    return scale_map.get(normalized)


def normalize_rating(value: str | float | int | None) -> str | None:
    if value is None or pd.isna(value):
        return None

    raw = str(value).strip().upper()
    if not raw:
        return None

    cleaned = raw.replace("(RU)", "").replace("RU", "").replace(" ", "")
    if "БЕЗ" in raw or cleaned in {"NR", "N/R", "NOTRATED"}:
        return "NR"

    match = RATING_PATTERN.search(cleaned)
    if not match:
        return None
    return match.group(1)


def classify_valuation_signal(yield_gap_bps: float | int | None, min_gap_bps: float = DEFAULT_FAIR_GAP_BPS) -> str:
    if yield_gap_bps is None or pd.isna(yield_gap_bps):
        return "Нет оценки"
    if float(yield_gap_bps) >= min_gap_bps:
        return "Недооценена"
    if float(yield_gap_bps) <= -min_gap_bps:
        return "Переоценена"
    return "Близко к fair"


def _merge_ratings(df: pd.DataFrame, ratings_df: pd.DataFrame) -> pd.DataFrame:
    ratings = ratings_df.copy()
    ratings.columns = [str(col).upper() for col in ratings.columns]

    secid_col = _first_existing(ratings.columns, ["SECID", "SECURITY_ID", "SECURITYID", "SEC_CODE"])
    isin_col = _first_existing(ratings.columns, ["ISIN", "SECURITY_ISIN", "ISIN_CODE"])
    rating_col = _first_existing(
        ratings.columns,
        [
            "RATING",
            "RATING_LEVEL",
            "RATING_VALUE",
            "RATING_CODE",
            "AGGREGATE_RATING",
            "COMPOSITE_RATING",
            "LEVEL_NAME",
        ],
    )

    if rating_col is None:
        df["rating_raw"] = pd.NA
        df["rating"] = pd.NA
        df["rating_score"] = pd.NA
        return df

    merged = df
    if secid_col is not None:
        sec_frame = ratings[[secid_col, rating_col]].copy()
        sec_frame.columns = ["SECID", "rating_raw_from_secid"]
        merged = merged.merge(sec_frame.drop_duplicates("SECID"), on="SECID", how="left")
    else:
        merged["rating_raw_from_secid"] = pd.NA

    if isin_col is not None and "ISIN" in merged.columns:
        isin_frame = ratings[[isin_col, rating_col]].copy()
        isin_frame.columns = ["ISIN", "rating_raw_from_isin"]
        merged = merged.merge(isin_frame.drop_duplicates("ISIN"), on="ISIN", how="left")
    else:
        merged["rating_raw_from_isin"] = pd.NA

    merged["rating_raw"] = merged["rating_raw_from_secid"].combine_first(merged["rating_raw_from_isin"])
    merged["rating"] = merged["rating_raw"].apply(normalize_rating)
    merged["rating"] = merged["rating"].fillna("NR")

    scale_map = {name: len(RATING_SCALE) - idx for idx, name in enumerate(RATING_SCALE)}
    merged["rating_score"] = merged["rating"].map(scale_map)
    merged = merged.drop(columns=["rating_raw_from_secid", "rating_raw_from_isin"], errors="ignore")
    return merged


def _add_valuation_signals(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    maturity_bins = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 100]
    data["maturity_bucket"] = pd.cut(
        data["years_to_maturity"],
        bins=maturity_bins,
        include_lowest=True,
        right=False,
    )
    data["rating_bucket"] = data["rating"].fillna("NR")
    data["rating_bucket"] = data["rating_bucket"].where(data["rating_bucket"].isin(RATING_SCALE), "NR")

    valuation_quality_mask = (
        data["ytm_pct"].between(0.1, 60, inclusive="both")
        & data["years_to_maturity"].between(0.05, 40, inclusive="both")
        & data["price_pct_nominal"].between(40, 200, inclusive="both")
        & data["maturity_bucket"].notna()
    )
    data["valuation_is_eligible"] = valuation_quality_mask
    data["valuation_exclusion_reason"] = pd.Series(pd.NA, index=data.index, dtype="string")
    data.loc[~data["ytm_pct"].between(0.1, 60, inclusive="both"), "valuation_exclusion_reason"] = "YTM вне диапазона [0.1; 60]"
    data.loc[
        data["valuation_exclusion_reason"].isna() & ~data["years_to_maturity"].between(0.05, 40, inclusive="both"),
        "valuation_exclusion_reason",
    ] = "Срок вне диапазона [0.05; 40] лет"
    data.loc[
        data["valuation_exclusion_reason"].isna() & ~data["price_pct_nominal"].between(40, 200, inclusive="both"),
        "valuation_exclusion_reason",
    ] = "Цена вне диапазона [40; 200] % номинала"
    data.loc[data["valuation_exclusion_reason"].isna() & data["maturity_bucket"].isna(), "valuation_exclusion_reason"] = (
        "Нет bucket срока"
    )
    eligible = data[valuation_quality_mask].copy()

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

    fair_cols: list[str] = []
    std_cols: list[str] = []
    count_cols: list[str] = []
    source_cols: list[str] = []

    for name, keys, source_name in stages:
        fair_col = f"{name}_fair_yield_pct"
        std_col = f"{name}_yield_std_pct"
        count_col = f"{name}_peer_count"
        source_col = f"{name}_source_name"

        agg = (
            eligible.groupby(keys, dropna=False, observed=False)["ytm_pct"]
            .agg(["median", "std", "count"])
            .reset_index()
            .rename(columns={"median": fair_col, "std": std_col, "count": count_col})
        )
        agg[source_col] = source_name
        data = data.merge(agg, on=keys, how="left")

        fair_cols.append(fair_col)
        std_cols.append(std_col)
        count_cols.append(count_col)
        source_cols.append(source_col)

    data["fair_yield_pct"] = data[fair_cols].bfill(axis=1).iloc[:, 0]
    data["peer_yield_std_pct"] = data[std_cols].bfill(axis=1).iloc[:, 0]
    data["peer_group_size"] = data[count_cols].bfill(axis=1).iloc[:, 0]
    data["fair_yield_source"] = pd.Series(pd.NA, index=data.index, dtype="string")
    for source_col in source_cols:
        data["fair_yield_source"] = data["fair_yield_source"].fillna(data[source_col])

    data["yield_gap_bps"] = (data["ytm_pct"] - data["fair_yield_pct"]) * 100
    data["yield_gap_bps"] = data["yield_gap_bps"].where(valuation_quality_mask)
    data["mispricing_abs_bps"] = data["yield_gap_bps"].abs()

    safe_std = data["peer_yield_std_pct"].where(data["peer_yield_std_pct"] >= 0.05, 0.05)
    data["mispricing_z"] = ((data["ytm_pct"] - data["fair_yield_pct"]) / safe_std).where(valuation_quality_mask)
    data["valuation_signal"] = data["yield_gap_bps"].apply(classify_valuation_signal)

    duration_years = data["duration_days"] / 365.25
    yield_shift = (data["fair_yield_pct"] - data["ytm_pct"]) / 100
    fair_price = data["price_pct_nominal"] * (1 - duration_years * yield_shift)
    data["fair_price_pct_nominal"] = fair_price.where(valuation_quality_mask)
    data["potential_price_upside_pct"] = data["fair_price_pct_nominal"] - data["price_pct_nominal"]

    data["valuation_confidence"] = "Нет оценки"
    has_fair = data["fair_yield_pct"].notna()
    high_conf = has_fair & (data["peer_group_size"] >= 20) & (data["mispricing_abs_bps"] >= 50)
    medium_conf = has_fair & (data["peer_group_size"] >= 8) & (data["mispricing_abs_bps"] >= 35)
    low_conf = has_fair & ~(high_conf | medium_conf)
    data.loc[high_conf, "valuation_confidence"] = "Высокая"
    data.loc[medium_conf, "valuation_confidence"] = "Средняя"
    data.loc[low_conf, "valuation_confidence"] = "Низкая"

    drop_cols = fair_cols + std_cols + count_cols + source_cols
    return data.drop(columns=drop_cols, errors="ignore")


def _first_not_null(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [col for col in columns if col in df.columns]
    if not existing:
        return pd.Series([pd.NA] * len(df), index=df.index)
    return df[existing].bfill(axis=1).iloc[:, 0]


def _first_non_zero_numeric(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [col for col in columns if col in df.columns]
    if not existing:
        return pd.Series([pd.NA] * len(df), index=df.index)

    numeric = df[existing].apply(pd.to_numeric, errors="coerce")
    return numeric.where(numeric.ne(0)).bfill(axis=1).iloc[:, 0]


def _to_numeric(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")


def _to_datetime(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column].replace({"0000-00-00": pd.NA, "0000-00-00 00:00:00": pd.NA}),
                errors="coerce",
            )


def _derive_issuer_type(row: pd.Series) -> str:
    instrid = str(row.get("INSTRID", "")).upper()
    sector = str(row.get("SECTORID", "")).upper()
    secname = str(row.get("SECNAME", "")).lower()

    if instrid.startswith("GO") or "офз" in secname:
        return "Государственный"
    if instrid.startswith("MU") or "муницип" in secname:
        return "Муниципальный"
    if "CORP" in instrid or "CB" in instrid:
        return "Корпоративный"
    if sector and sector != "NONE":
        return f"Сектор {sector}"
    return "Корпоративный/прочее"


def _contains_any(series: pd.Series | None, needles: list[str], index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)
    text = series.fillna("").astype(str).str.lower()
    mask = pd.Series(False, index=text.index)
    for needle in needles:
        mask = mask | text.str.contains(needle, regex=False)
    return mask


def _first_existing(columns: list[str] | pd.Index, candidates: list[str]) -> str | None:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None
