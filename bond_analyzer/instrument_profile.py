from __future__ import annotations

from typing import Any

import pandas as pd


UNIFIED_PROFILE_COLUMNS = [
    "UNIFIED_NAME",
    "UNIFIED_NAME_SOURCE",
    "UNIFIED_ISIN",
    "UNIFIED_ISIN_SOURCE",
    "UNIFIED_ISSUER",
    "UNIFIED_ISSUER_SOURCE",
    "UNIFIED_SECTOR",
    "UNIFIED_SECTOR_SOURCE",
    "UNIFIED_PROFILE_SOURCES",
]


def build_unified_security_profile(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        data = df.copy()
        for column in UNIFIED_PROFILE_COLUMNS:
            data[column] = pd.NA
        return data

    data = df.copy()
    rows: list[dict[str, Any]] = []
    for _, row in data.iterrows():
        name_value, name_source = _resolve_name(row)
        isin_value, isin_source = _resolve_isin(row)
        issuer_value, issuer_source = _resolve_issuer(row)
        sector_value, sector_source = _resolve_sector(row)

        source_values = [
            _text_or_none(row.get("RATING_SOURCE")),
            _text_or_none(row.get("BCS_RATING_SOURCE")),
            _text_or_none(row.get("purchase_date_source")),
        ]
        source_values = [_profile_source_label(value) for value in [name_source, isin_source, issuer_source, sector_source, *source_values]]
        profile_sources = ", ".join(dict.fromkeys(value for value in source_values if value))
        rows.append(
            {
                "UNIFIED_NAME": name_value,
                "UNIFIED_NAME_SOURCE": name_source,
                "UNIFIED_ISIN": isin_value,
                "UNIFIED_ISIN_SOURCE": isin_source,
                "UNIFIED_ISSUER": issuer_value,
                "UNIFIED_ISSUER_SOURCE": issuer_source,
                "UNIFIED_SECTOR": sector_value,
                "UNIFIED_SECTOR_SOURCE": sector_source,
                "UNIFIED_PROFILE_SOURCES": profile_sources or pd.NA,
            }
        )

    profile_df = pd.DataFrame(rows, index=data.index)
    for column in UNIFIED_PROFILE_COLUMNS:
        if column not in profile_df.columns:
            profile_df[column] = pd.NA
    for column in UNIFIED_PROFILE_COLUMNS:
        data[column] = profile_df[column]
    return data


def build_unified_profile_view(row: pd.Series | dict[str, Any]) -> pd.DataFrame:
    series = row if isinstance(row, pd.Series) else pd.Series(row)
    rows = [
        {"Поле": "Тикер", "Значение": _scalar_or_na(series.get("SECID")), "Источник": "BCS/live"},
        {"Поле": "Название", "Значение": _scalar_or_na(series.get("UNIFIED_NAME")), "Источник": _scalar_or_na(series.get("UNIFIED_NAME_SOURCE"))},
        {"Поле": "ISIN", "Значение": _scalar_or_na(series.get("UNIFIED_ISIN")), "Источник": _scalar_or_na(series.get("UNIFIED_ISIN_SOURCE"))},
        {"Поле": "Эмитент", "Значение": _scalar_or_na(series.get("UNIFIED_ISSUER")), "Источник": _scalar_or_na(series.get("UNIFIED_ISSUER_SOURCE"))},
        {"Поле": "Сектор/категория", "Значение": _scalar_or_na(series.get("UNIFIED_SECTOR")), "Источник": _scalar_or_na(series.get("UNIFIED_SECTOR_SOURCE"))},
        {"Поле": "Рейтинг выпуска", "Значение": _scalar_or_na(series.get("ISSUE_RATING", series.get("rating"))), "Источник": _scalar_or_na(series.get("ISSUE_RATING_SOURCE", series.get("RATING_SOURCE")))},
        {"Поле": "Рейтинг эмитента", "Значение": _scalar_or_na(series.get("ISSUER_RATING")), "Источник": _scalar_or_na(series.get("ISSUER_RATING_SOURCE"))},
        {"Поле": "MOEX рейтинг выпуска", "Значение": _scalar_or_na(series.get("MOEX_ISSUE_RATING")), "Источник": _scalar_or_na(series.get("MOEX_ISSUE_RATING_SOURCE"))},
        {"Поле": "MOEX рейтинг эмитента", "Значение": _scalar_or_na(series.get("MOEX_ISSUER_RATING")), "Источник": _scalar_or_na(series.get("MOEX_ISSUER_RATING_SOURCE"))},
        {"Поле": "MOEX выпуск: агентства", "Значение": _scalar_or_na(series.get("MOEX_ISSUE_RATING_AGENCIES")), "Источник": _scalar_or_na(series.get("MOEX_ISSUE_RATING_SOURCE"))},
        {"Поле": "MOEX эмитент: агентства", "Значение": _scalar_or_na(series.get("MOEX_ISSUER_RATING_AGENCIES")), "Источник": _scalar_or_na(series.get("MOEX_ISSUER_RATING_SOURCE"))},
        {"Поле": "Режим выбора рейтинга", "Значение": _scalar_or_na(series.get("RATING_SELECTION_MODE")), "Источник": "system"},
        {"Поле": "Legacy rating", "Значение": _scalar_or_na(series.get("rating")), "Источник": _scalar_or_na(series.get("RATING_SOURCE"))},
        {"Поле": "BCS heuristic rating", "Значение": _scalar_or_na(series.get("BCS_RATING")), "Источник": _scalar_or_na(series.get("BCS_RATING_SOURCE"))},
        {"Поле": "Дата покупки", "Значение": _scalar_or_na(series.get("purchase_date")), "Источник": _scalar_or_na(series.get("purchase_date_source"))},
        {"Поле": "Профиль собран из", "Значение": _scalar_or_na(series.get("UNIFIED_PROFILE_SOURCES")), "Источник": "system"},
        {"Поле": "Smart-Lab URL", "Значение": _scalar_or_na(series.get("SMARTLAB_URL")), "Источник": "Smart-Lab"},
        {"Поле": "MOEX board", "Значение": _scalar_or_na(series.get("BOARDID")), "Источник": "MOEX"},
        {"Поле": "BCS issuerName", "Значение": _scalar_or_na(series.get("BCS_ISSUER_NAME")), "Источник": "BCS"},
        {"Поле": "BCS sector", "Значение": _scalar_or_na(series.get("BCS_BUSINESS_SECTOR")), "Источник": "BCS"},
    ]
    return pd.DataFrame(rows)


def _resolve_name(row: pd.Series) -> tuple[Any, Any]:
    return _coalesce_with_source(
        [
            ("Smart-Lab detail", row.get("SMARTLAB_NAME")),
            ("Smart-Lab detail", row.get("SMARTLAB_SHORTNAME")),
            ("MOEX SHORTNAME", row.get("SHORTNAME")),
            ("MOEX SECNAME", row.get("SECNAME")),
            ("BCS displayName", row.get("BCS_DISPLAY_NAME")),
            ("BCS snapshot", row.get("displayName")),
            ("PDF", row.get("purchase_position_name_pdf")),
            ("Portfolio label", row.get("POSITION_NAME")),
            ("SECID", row.get("SECID")),
        ]
    )


def _resolve_isin(row: pd.Series) -> tuple[Any, Any]:
    return _coalesce_with_source(
        [
            ("BCS", row.get("BCS_ISIN")),
            ("Smart-Lab detail", row.get("SMARTLAB_ISIN")),
            ("MOEX", row.get("ISIN")),
        ]
    )


def _resolve_issuer(row: pd.Series) -> tuple[Any, Any]:
    return _coalesce_with_source(
        [
            ("BCS", row.get("BCS_ISSUER_NAME")),
            ("Portfolio label", row.get("issuerName")),
        ]
    )


def _resolve_sector(row: pd.Series) -> tuple[Any, Any]:
    instrument_type = _text_or_none(row.get("instrumentType"))
    if instrument_type and instrument_type.upper() in {"BONDS", "EURO_BONDS"}:
        return _coalesce_with_source(
            [
                ("Smart-Lab", row.get("SMARTLAB_SECTION")),
                ("Portfolio bucket", row.get("portfolio_bucket")),
            ]
        )
    return _coalesce_with_source(
        [
            (_text_or_none(row.get("SECTOR_SOURCE")) or "BCS", row.get("SECTOR_NAME")),
            ("BCS", row.get("BCS_BUSINESS_SECTOR")),
            ("Portfolio bucket", row.get("portfolio_bucket")),
        ]
    )


def _coalesce_with_source(candidates: list[tuple[str, Any]]) -> tuple[Any, Any]:
    for source, value in candidates:
        text = _text_or_none(value)
        if text is not None:
            return text, source
    return pd.NA, pd.NA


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


def _scalar_or_na(value: Any) -> Any:
    text = _text_or_none(value)
    return text if text is not None else pd.NA


def _profile_source_label(value: Any) -> str | None:
    text = _text_or_none(value)
    if text is None:
        return None
    normalized = text.strip()
    upper = normalized.upper()
    lower = normalized.lower()
    if "smart-lab" in lower or upper.startswith("SMARTLAB"):
        return "Smart-Lab"
    if lower.startswith("bcs") or upper.startswith("BCS_"):
        return "BCS"
    if lower.startswith("moex"):
        return "MOEX"
    if lower.startswith("portfolio"):
        return "Portfolio"
    if upper == "SECID":
        return "SECID"
    return normalized
