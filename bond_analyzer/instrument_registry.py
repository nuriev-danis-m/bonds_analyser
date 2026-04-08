from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


CACHE_DIR = Path.home() / ".cache" / "moexbonds"
REGISTRY_FILE = CACHE_DIR / "instrument_registry.csv"
META_FILE = CACHE_DIR / "instrument_registry_meta.json"

REGISTRY_COLUMNS = [
    "REGISTRY_KEY",
    "REGISTRY_IDENTIFIER",
    "SECID",
    "ISIN",
    "LAST_KNOWN_NAME",
    "INSTRUMENT_TYPE",
    "LIVE_ACCOUNTS",
    "PDF_ACCOUNTS",
    "SEEN_IN_LIVE",
    "SEEN_IN_PDF_OPEN",
    "SEEN_IN_PDF_CLOSED",
    "LAST_PDF_PERIOD_END",
    "LAST_LIVE_SEEN_AT_UTC",
    "MOEX_SECID",
    "MOEX_ISIN",
    "MOEX_ISSUENAME",
    "MOEX_GROUP",
    "MOEX_GROUPNAME",
    "MOEX_MATDATE",
    "MOEX_HAS_DESCRIPTION",
    "MOEX_LISTING_ROWS",
    "MOEX_HAS_ACTIVE_BOARD",
    "MOEX_HAS_CURRENT_LISTING",
    "ARCHIVE_STATUS",
    "ARCHIVE_STATUS_SOURCE",
    "ARCHIVE_STATUS_NOTE",
    "REGISTRY_UPDATED_AT_UTC",
]

BOND_LIKE_TYPES = {"BONDS", "EURO_BONDS"}


def build_instrument_registry(
    current_portfolio: pd.DataFrame,
    imported_reports: dict[str, pd.DataFrame] | None,
    moex_archive_lookup: pd.DataFrame | None = None,
    *,
    observed_at_utc: str | None = None,
) -> pd.DataFrame:
    observed_at = observed_at_utc or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    observations = _collect_observations(current_portfolio, imported_reports, observed_at)
    if observations.empty:
        result = pd.DataFrame(columns=REGISTRY_COLUMNS)
        return result

    grouped_rows: list[dict[str, Any]] = []
    for _, frame in observations.groupby("REGISTRY_KEY", dropna=False):
        grouped_rows.append(_aggregate_registry_group(frame, observed_at))
    registry = pd.DataFrame(grouped_rows)

    lookup = _prepare_moex_archive_lookup(moex_archive_lookup)
    if not lookup.empty:
        registry = registry.merge(lookup, left_on="REGISTRY_IDENTIFIER", right_on="LOOKUP_IDENTIFIER", how="left")
        registry = registry.drop(columns=["LOOKUP_IDENTIFIER"], errors="ignore")
    else:
        for column in [
            "MOEX_SECID",
            "MOEX_ISIN",
            "MOEX_ISSUENAME",
            "MOEX_GROUP",
            "MOEX_GROUPNAME",
            "MOEX_MATDATE",
            "MOEX_HAS_DESCRIPTION",
            "MOEX_LISTING_ROWS",
            "MOEX_HAS_ACTIVE_BOARD",
            "MOEX_HAS_CURRENT_LISTING",
        ]:
            registry[column] = pd.NA

    status_rows = [_classify_registry_row(row) for _, row in registry.iterrows()]
    status_df = pd.DataFrame(status_rows, index=registry.index)
    for column in ["ARCHIVE_STATUS", "ARCHIVE_STATUS_SOURCE", "ARCHIVE_STATUS_NOTE"]:
        registry[column] = status_df[column]

    registry["REGISTRY_UPDATED_AT_UTC"] = observed_at
    for column in REGISTRY_COLUMNS:
        if column not in registry.columns:
            registry[column] = pd.NA
    return registry[REGISTRY_COLUMNS].sort_values(["ARCHIVE_STATUS", "LAST_KNOWN_NAME", "REGISTRY_IDENTIFIER"], na_position="last").reset_index(drop=True)


def attach_registry_to_portfolio(portfolio: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    data = portfolio.copy()
    for column in ["ARCHIVE_STATUS", "ARCHIVE_STATUS_SOURCE", "ARCHIVE_STATUS_NOTE"]:
        if column not in data.columns:
            data[column] = pd.NA
    if data.empty or registry.empty:
        return data

    annotated = data.copy()
    annotated["REGISTRY_IDENTIFIER"] = annotated.apply(
        lambda row: _preferred_identifier(
            isin=row.get("UNIFIED_ISIN"),
            secid=row.get("SECID"),
            fallback=row.get("BCS_ISIN"),
        ),
        axis=1,
    )
    merge_columns = [
        "REGISTRY_IDENTIFIER",
        "ARCHIVE_STATUS",
        "ARCHIVE_STATUS_SOURCE",
        "ARCHIVE_STATUS_NOTE",
    ]
    merged = annotated.merge(
        registry[merge_columns].drop_duplicates(subset=["REGISTRY_IDENTIFIER"], keep="first"),
        on="REGISTRY_IDENTIFIER",
        how="left",
        suffixes=("", "_REG"),
    )
    for column in ["ARCHIVE_STATUS", "ARCHIVE_STATUS_SOURCE", "ARCHIVE_STATUS_NOTE"]:
        merged[column] = merged[column].combine_first(merged.get(f"{column}_REG"))
        merged = merged.drop(columns=[f"{column}_REG"], errors="ignore")
    return merged.drop(columns=["REGISTRY_IDENTIFIER"], errors="ignore")


def build_registry_warnings(registry: pd.DataFrame) -> pd.DataFrame:
    if registry.empty:
        return pd.DataFrame(columns=["Идентификатор", "Название", "Статус", "Проблема"])

    rows: list[dict[str, Any]] = []
    for _, row in registry.iterrows():
        status = _text_or_none(row.get("ARCHIVE_STATUS")) or "unknown"
        if status not in {"unknown", "delisted", "redeemed"}:
            continue
        if status == "unknown":
            problem = "Не удалось достаточно надежно определить статус бумаги по live/PDF/MOEX."
        elif status == "delisted":
            problem = "По MOEX listing не видно текущего листинга или торгуемых режимов."
        else:
            problem = "Для bond-like бумаги известна прошедшая дата погашения."
        rows.append(
            {
                "Идентификатор": row.get("REGISTRY_IDENTIFIER"),
                "Название": row.get("LAST_KNOWN_NAME"),
                "Статус": status,
                "Проблема": problem,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["Идентификатор", "Название", "Статус", "Проблема"])
    return pd.DataFrame(rows)


def load_instrument_registry_cache(*, base_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    registry_file = (base_dir or CACHE_DIR) / REGISTRY_FILE.name
    meta_file = (base_dir or CACHE_DIR) / META_FILE.name
    if not registry_file.exists():
        return pd.DataFrame(), {}

    try:
        data = pd.read_csv(registry_file)
    except Exception:
        return pd.DataFrame(), {}

    meta: dict[str, Any] = {}
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return data, meta


def save_instrument_registry_cache(df: pd.DataFrame, *, base_dir: Path | None = None) -> dict[str, Any]:
    target_dir = base_dir or CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    registry_file = target_dir / REGISTRY_FILE.name
    meta_file = target_dir / META_FILE.name
    df.to_csv(registry_file, index=False, encoding="utf-8")
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    meta = {
        "updated_at_utc": now,
        "rows": int(len(df)),
        "statuses": sorted(set(df.get("ARCHIVE_STATUS", pd.Series(dtype="object")).dropna().astype(str).tolist())),
    }
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _collect_observations(
    current_portfolio: pd.DataFrame,
    imported_reports: dict[str, pd.DataFrame] | None,
    observed_at_utc: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if current_portfolio is not None and not current_portfolio.empty:
        for _, row in current_portfolio.iterrows():
            identifier = _preferred_identifier(
                isin=row.get("UNIFIED_ISIN"),
                secid=row.get("SECID"),
                fallback=row.get("BCS_ISIN"),
            )
            key = _registry_key(identifier, row.get("UNIFIED_NAME"), row.get("POSITION_NAME"))
            rows.append(
                {
                    "REGISTRY_KEY": key,
                    "REGISTRY_IDENTIFIER": identifier,
                    "SECID": _normalize_code(row.get("SECID")),
                    "ISIN": _normalize_code(row.get("UNIFIED_ISIN") or row.get("BCS_ISIN") or row.get("ISIN")),
                    "LAST_KNOWN_NAME": _first_text(row.get("UNIFIED_NAME"), row.get("POSITION_NAME"), row.get("displayName")),
                    "INSTRUMENT_TYPE": _infer_instrument_type(row.get("instrumentType"), None, None, None),
                    "LIVE_ACCOUNT": _text_or_none(row.get("account")),
                    "PDF_ACCOUNT": None,
                    "SEEN_IN_LIVE": True,
                    "SEEN_IN_PDF_OPEN": False,
                    "SEEN_IN_PDF_CLOSED": False,
                    "LAST_PDF_PERIOD_END": None,
                    "LAST_LIVE_SEEN_AT_UTC": observed_at_utc,
                }
            )

    bundle = imported_reports or {}
    for frame_name, is_open, is_closed in [("open_positions", True, False), ("closed_positions", False, True)]:
        frame = bundle.get(frame_name, pd.DataFrame()).copy() if isinstance(bundle, dict) else pd.DataFrame()
        if frame.empty:
            continue
        for _, row in frame.iterrows():
            identifier = _preferred_identifier(
                isin=row.get("ticker"),
                secid=row.get("suggested_ticker"),
                fallback=row.get("parsed_ticker") or row.get("ticker"),
            )
            key = _registry_key(identifier, row.get("instrument_name"))
            rows.append(
                {
                    "REGISTRY_KEY": key,
                    "REGISTRY_IDENTIFIER": identifier,
                    "SECID": _normalize_code(row.get("suggested_ticker") or row.get("parsed_ticker")),
                    "ISIN": _normalize_code(row.get("ticker") if _looks_like_isin(row.get("ticker")) else None),
                    "LAST_KNOWN_NAME": _first_text(row.get("instrument_name")),
                    "INSTRUMENT_TYPE": _infer_instrument_type(None, row.get("asset_type"), None, None),
                    "LIVE_ACCOUNT": None,
                    "PDF_ACCOUNT": _text_or_none(row.get("account_id")),
                    "SEEN_IN_LIVE": False,
                    "SEEN_IN_PDF_OPEN": is_open,
                    "SEEN_IN_PDF_CLOSED": is_closed,
                    "LAST_PDF_PERIOD_END": _text_or_none(row.get("report_period_end")),
                    "LAST_LIVE_SEEN_AT_UTC": None,
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _aggregate_registry_group(frame: pd.DataFrame, observed_at_utc: str) -> dict[str, Any]:
    identifier = _first_not_null(frame.get("REGISTRY_IDENTIFIER"))
    secid = _first_not_null(frame.get("SECID"))
    isin = _first_not_null(frame.get("ISIN"))
    name = _first_not_null(frame.get("LAST_KNOWN_NAME"))
    instrument_type = _first_not_null(frame.get("INSTRUMENT_TYPE"))
    if instrument_type is None:
        instrument_type = _infer_instrument_type(None, None, secid, isin)

    return {
        "REGISTRY_KEY": _first_not_null(frame.get("REGISTRY_KEY")),
        "REGISTRY_IDENTIFIER": identifier,
        "SECID": secid,
        "ISIN": isin or (identifier if _looks_like_isin(identifier) else None),
        "LAST_KNOWN_NAME": name,
        "INSTRUMENT_TYPE": instrument_type,
        "LIVE_ACCOUNTS": _join_unique(frame.get("LIVE_ACCOUNT")),
        "PDF_ACCOUNTS": _join_unique(frame.get("PDF_ACCOUNT")),
        "SEEN_IN_LIVE": bool(frame.get("SEEN_IN_LIVE", pd.Series(dtype="bool")).fillna(False).astype(bool).any()),
        "SEEN_IN_PDF_OPEN": bool(frame.get("SEEN_IN_PDF_OPEN", pd.Series(dtype="bool")).fillna(False).astype(bool).any()),
        "SEEN_IN_PDF_CLOSED": bool(frame.get("SEEN_IN_PDF_CLOSED", pd.Series(dtype="bool")).fillna(False).astype(bool).any()),
        "LAST_PDF_PERIOD_END": _max_text_date(frame.get("LAST_PDF_PERIOD_END")),
        "LAST_LIVE_SEEN_AT_UTC": _first_not_null(frame.get("LAST_LIVE_SEEN_AT_UTC")) or observed_at_utc,
    }


def _prepare_moex_archive_lookup(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    required = [
        "LOOKUP_IDENTIFIER",
        "MOEX_SECID",
        "MOEX_ISIN",
        "MOEX_ISSUENAME",
        "MOEX_GROUP",
        "MOEX_GROUPNAME",
        "MOEX_MATDATE",
        "MOEX_HAS_DESCRIPTION",
        "MOEX_LISTING_ROWS",
        "MOEX_HAS_ACTIVE_BOARD",
        "MOEX_HAS_CURRENT_LISTING",
    ]
    for column in required:
        if column not in data.columns:
            data[column] = pd.NA
    data["LOOKUP_IDENTIFIER"] = data["LOOKUP_IDENTIFIER"].apply(_normalize_code)
    data = data[data["LOOKUP_IDENTIFIER"].notna()].copy()
    return data[required].drop_duplicates(subset=["LOOKUP_IDENTIFIER"], keep="first")


def _classify_registry_row(row: pd.Series) -> dict[str, Any]:
    identifier = _text_or_none(row.get("REGISTRY_IDENTIFIER"))
    name = _text_or_none(row.get("LAST_KNOWN_NAME"))
    seen_in_live = bool(row.get("SEEN_IN_LIVE"))
    seen_in_pdf_open = bool(row.get("SEEN_IN_PDF_OPEN"))
    seen_in_pdf_closed = bool(row.get("SEEN_IN_PDF_CLOSED"))
    instrument_type = (_text_or_none(row.get("INSTRUMENT_TYPE")) or "").upper()
    matdate = pd.to_datetime(row.get("MOEX_MATDATE"), errors="coerce")
    today = pd.Timestamp(datetime.now(timezone.utc).date())

    if not identifier:
        return {
            "ARCHIVE_STATUS": "unknown",
            "ARCHIVE_STATUS_SOURCE": "registry",
            "ARCHIVE_STATUS_NOTE": "Недостаточно надежного идентификатора для статуса бумаги.",
        }

    if seen_in_live:
        return {
            "ARCHIVE_STATUS": "active",
            "ARCHIVE_STATUS_SOURCE": "BCS live",
            "ARCHIVE_STATUS_NOTE": "Бумага присутствует в текущем live snapshot BCS.",
        }

    if instrument_type in BOND_LIKE_TYPES and pd.notna(matdate) and matdate.normalize() < today:
        return {
            "ARCHIVE_STATUS": "redeemed",
            "ARCHIVE_STATUS_SOURCE": "MOEX MATDATE",
            "ARCHIVE_STATUS_NOTE": f"У bond-like бумаги известна прошедшая дата погашения {matdate.date().isoformat()}.",
        }

    has_description = _truthy(row.get("MOEX_HAS_DESCRIPTION"))
    has_active_board = _truthy(row.get("MOEX_HAS_ACTIVE_BOARD"))
    has_current_listing = _truthy(row.get("MOEX_HAS_CURRENT_LISTING"))
    if has_description and not has_active_board and not has_current_listing:
        return {
            "ARCHIVE_STATUS": "delisted",
            "ARCHIVE_STATUS_SOURCE": "MOEX listing",
            "ARCHIVE_STATUS_NOTE": "По MOEX listing не найдено текущих торгуемых режимов или действующего листинга.",
        }

    if seen_in_pdf_open or seen_in_pdf_closed:
        note = "Бумага сохранена в локальной истории BCS PDF."
        if has_active_board or has_current_listing:
            note = "Бумага есть в локальной истории BCS PDF; MOEX все еще знает текущий листинг/торгуемость."
        return {
            "ARCHIVE_STATUS": "archived",
            "ARCHIVE_STATUS_SOURCE": "BCS PDF history",
            "ARCHIVE_STATUS_NOTE": note,
        }

    return {
        "ARCHIVE_STATUS": "unknown",
        "ARCHIVE_STATUS_SOURCE": "registry",
        "ARCHIVE_STATUS_NOTE": "Статус не удалось надежно определить по текущим данным.",
    }


def _preferred_identifier(isin: Any, secid: Any, fallback: Any) -> str | None:
    for value in (isin, secid, fallback):
        normalized = _normalize_code(value)
        if normalized is not None:
            return normalized
    return None


def _registry_key(identifier: Any, *names: Any) -> str:
    normalized_identifier = _normalize_code(identifier)
    if normalized_identifier is not None:
        return f"ID:{normalized_identifier}"
    for value in names:
        normalized_name = _normalize_text(value)
        if normalized_name:
            return f"NAME:{normalized_name}"
    return "UNKNOWN"


def _normalize_code(value: Any) -> str | None:
    text = _text_or_none(value)
    if text is None:
        return None
    normalized = text.replace(" ", "").upper()
    return normalized or None


def _normalize_text(value: Any) -> str:
    text = _text_or_none(value)
    if text is None:
        return ""
    return " ".join(text.lower().split())


def _looks_like_isin(value: Any) -> bool:
    text = _normalize_code(value)
    if text is None:
        return False
    return len(text) == 12 and text[:2].isalpha() and text[2:].isalnum()


def _infer_instrument_type(instrument_type: Any, asset_type: Any, secid: Any, isin: Any) -> str | None:
    text = _text_or_none(instrument_type)
    if text is not None:
        upper = text.upper()
        if upper:
            return upper

    asset = _text_or_none(asset_type)
    if asset:
        lower = asset.lower()
        if "облига" in lower:
            return "BONDS"
        if "акци" in lower:
            return "STOCK"

    if _looks_like_isin(isin or secid):
        code = _normalize_code(isin or secid) or ""
        if code.startswith("RU000A") or code.startswith("XS"):
            return "BONDS"
    return None


def _join_unique(series: pd.Series | None) -> str | None:
    if series is None:
        return None
    values = [value for value in (_text_or_none(item) for item in series.tolist()) if value]
    if not values:
        return None
    return ", ".join(dict.fromkeys(values))


def _first_text(*values: Any) -> str | None:
    for value in values:
        text = _text_or_none(value)
        if text is not None:
            return text
    return None


def _first_not_null(series: pd.Series | None) -> Any:
    if series is None:
        return None
    for value in series.tolist():
        text = _text_or_none(value)
        if text is not None:
            return text
    return None


def _max_text_date(series: pd.Series | None) -> str | None:
    if series is None or series.empty:
        return None
    values = pd.to_datetime(series, errors="coerce").dropna()
    if values.empty:
        return _first_not_null(series)
    return values.max().date().isoformat()


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except TypeError:
        pass
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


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
