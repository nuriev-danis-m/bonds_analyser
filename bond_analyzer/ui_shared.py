from __future__ import annotations

from typing import Any

import pandas as pd


CURRENCY_LABELS = {
    "SUR": "RUB",
    "RUR": "RUB",
    "RUB": "RUB",
    "USD": "USD",
    "EUR": "EUR",
    "CNY": "CNY",
    "CHF": "CHF",
    "GBP": "GBP",
    "KZT": "KZT",
    "AED": "AED",
}

SMARTLAB_SECTION_LABELS = {
    "ofz": "OFZ",
    "subfed": "Subfed",
    "bonds": "Corporate",
    "cur_bonds": "Currency bonds",
    "other_bonds": "Other bonds",
}

SMARTLAB_DETAIL_LABELS = {
    "SMARTLAB_SHORTNAME": "Краткое имя",
    "SMARTLAB_NAME": "Полное имя",
    "SMARTLAB_ISIN": "ISIN",
    "SMARTLAB_SECID": "Код бумаги",
    "SMARTLAB_BOARDID": "Режим торгов",
    "SMARTLAB_GROUP": "Группа инструментов",
    "SMARTLAB_SECTOR": "Сектор",
    "SMARTLAB_PRICE_PCT": "Котировка, %",
    "SMARTLAB_YTM_PCT": "Доходность, %",
    "SMARTLAB_DAY_CHANGE_PCT": "Изм. за день, %",
    "SMARTLAB_TURNOVER_MN_RUB": "Оборот дня, млн RUB",
    "SMARTLAB_TURNOVER_UNITS": "Оборот дня, шт",
    "SMARTLAB_NOMINAL": "Номинал",
    "SMARTLAB_CURRENCY": "Валюта",
    "SMARTLAB_MATURITY_DATE": "Дата погашения",
    "SMARTLAB_OFFER_DATE": "Дата оферты",
    "SMARTLAB_DURATION_DAYS": "Дюрация, дней",
    "SMARTLAB_NEXT_COUPON_DATE": "Следующий купон",
    "SMARTLAB_COUPON_RUB": "Купон, RUB",
    "SMARTLAB_ANNUAL_COUPON_RUB": "Годовой купон, RUB",
    "SMARTLAB_COUPON_RATE_PCT": "Ставка купона",
    "SMARTLAB_CURRENT_COUPON_YIELD_PCT": "Текущая дох. купона",
    "SMARTLAB_ACCRUED_INTEREST": "НКД",
    "SMARTLAB_ISSUE_DATE": "Дата размещения",
    "SMARTLAB_ISSUE_SIZE_UNITS": "Размер выпуска, шт",
    "SMARTLAB_OUTSTANDING_UNITS": "В обращении, шт",
    "SMARTLAB_LISTLEVEL": "Уровень листинга",
    "SMARTLAB_LOTSIZE": "Размер лота",
    "SMARTLAB_MIN_PRICE_STEP": "Шаг цены",
    "SMARTLAB_QUAL_ONLY": "Только для квалов",
    "SMARTLAB_BOARD_DESCRIPTION": "Где торгуется",
    "SMARTLAB_STATUS": "Статус",
    "SMARTLAB_DETAIL_URL": "URL Smart-Lab",
}

SMARTLAB_DETAIL_ORDER = [
    "SMARTLAB_SHORTNAME",
    "SMARTLAB_NAME",
    "SMARTLAB_ISIN",
    "SMARTLAB_SECID",
    "SMARTLAB_BOARDID",
    "SMARTLAB_GROUP",
    "SMARTLAB_SECTOR",
    "SMARTLAB_PRICE_PCT",
    "SMARTLAB_YTM_PCT",
    "SMARTLAB_DAY_CHANGE_PCT",
    "SMARTLAB_TURNOVER_MN_RUB",
    "SMARTLAB_TURNOVER_UNITS",
    "SMARTLAB_NOMINAL",
    "SMARTLAB_CURRENCY",
    "SMARTLAB_MATURITY_DATE",
    "SMARTLAB_OFFER_DATE",
    "SMARTLAB_DURATION_DAYS",
    "SMARTLAB_NEXT_COUPON_DATE",
    "SMARTLAB_COUPON_RUB",
    "SMARTLAB_ANNUAL_COUPON_RUB",
    "SMARTLAB_COUPON_RATE_PCT",
    "SMARTLAB_CURRENT_COUPON_YIELD_PCT",
    "SMARTLAB_ACCRUED_INTEREST",
    "SMARTLAB_ISSUE_DATE",
    "SMARTLAB_ISSUE_SIZE_UNITS",
    "SMARTLAB_OUTSTANDING_UNITS",
    "SMARTLAB_LISTLEVEL",
    "SMARTLAB_LOTSIZE",
    "SMARTLAB_MIN_PRICE_STEP",
    "SMARTLAB_QUAL_ONLY",
    "SMARTLAB_BOARD_DESCRIPTION",
    "SMARTLAB_STATUS",
    "SMARTLAB_DETAIL_URL",
]

SEARCH_DIAGNOSTIC_COLUMNS = [
    "SECID",
    "ISIN",
    "SHORTNAME",
    "rating",
    "OFFERDATE",
    "PUTOPTIONDATE",
    "CALLOPTIONDATE",
    "has_offer",
    "has_put_option",
    "has_call_option",
    "is_amortizing",
    "is_floating_coupon",
    "is_index_linked",
]


def format_currency_label(value: Any) -> str:
    if _is_missing(value):
        return "n/a"
    code = str(value).strip().upper()
    if not code:
        return "n/a"
    return CURRENCY_LABELS.get(code, code)


def format_smartlab_section_label(value: Any) -> str:
    if _is_missing(value):
        return "n/a"
    key = str(value).strip().lower()
    if not key:
        return "n/a"
    return SMARTLAB_SECTION_LABELS.get(key, key)


def format_bond_group_label(
    section: Any,
    *,
    bond_type: Any = None,
    issuer_type: Any = None,
    secid: Any = None,
) -> str:
    section_label = format_smartlab_section_label(section)
    if section_label != "n/a":
        return section_label

    bond_type_text = display_optional_value(bond_type).strip().lower()
    issuer_type_text = display_optional_value(issuer_type).strip().lower()
    secid_text = display_optional_value(secid).strip().upper()

    if "субфед" in issuer_type_text or "муницип" in issuer_type_text or "регион" in issuer_type_text:
        return "Subfed"
    if "государ" in issuer_type_text:
        if "валют" in bond_type_text:
            return "OFZ / FX"
        return "OFZ"
    if secid_text.startswith("SU"):
        return "OFZ"

    if "валют" in bond_type_text:
        return "Currency bonds"
    if "структур" in bond_type_text:
        return "Structured"
    if "флоат" in bond_type_text:
        return "Corporate / floaters"
    if "амортиз" in bond_type_text:
        return "Corporate / amortizing"
    if "конверт" in bond_type_text:
        return "Convertible"
    if "фикс" in bond_type_text:
        return "Corporate"

    return "Corporate / other"


def is_blank_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    return str(value).strip() == ""


def display_optional_value(value: Any) -> str:
    return "n/a" if is_blank_value(value) else str(value)


def prepare_smartlab_detail_frame(details: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for key in SMARTLAB_DETAIL_ORDER:
        value = details.get(key)
        if is_blank_value(value):
            continue
        rows.append({"Поле": SMARTLAB_DETAIL_LABELS.get(key, key), "Значение": value})
        seen_keys.add(key)

    extra_keys = [
        key
        for key in details
        if key.startswith("SMARTLAB_") and key not in seen_keys and key not in {"SMARTLAB_SUMMARY", "SMARTLAB_TITLE", "SMARTLAB_FETCHED_AT_UTC"}
    ]
    for key in sorted(extra_keys):
        value = details.get(key)
        if is_blank_value(value):
            continue
        rows.append({"Поле": SMARTLAB_DETAIL_LABELS.get(key, key), "Значение": value})

    return pd.DataFrame(rows)


def prepare_search_diagnostic_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    view = df[[column for column in SEARCH_DIAGNOSTIC_COLUMNS if column in df.columns]].copy()
    for column in ["has_offer", "has_put_option", "has_call_option", "is_amortizing", "is_floating_coupon", "is_index_linked"]:
        if column in view.columns:
            view[column] = view[column].fillna(False).map(lambda value: "Да" if bool(value) else "Нет")

    date_columns = [column for column in ["OFFERDATE", "PUTOPTIONDATE", "CALLOPTIONDATE"] if column in view.columns]
    for column in date_columns:
        view[column] = pd.to_datetime(view[column], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")

    rename_map = {
        "SECID": "Тикер",
        "ISIN": "ISIN",
        "SHORTNAME": "Название",
        "rating": "Рейтинг",
        "OFFERDATE": "Дата оферты",
        "PUTOPTIONDATE": "Дата put",
        "CALLOPTIONDATE": "Дата call",
        "has_offer": "Есть оферта",
        "has_put_option": "Puttable",
        "has_call_option": "Callable",
        "is_amortizing": "Амортизация",
        "is_floating_coupon": "Плавающий купон",
        "is_index_linked": "Индексируемая",
    }
    return view.rename(columns=rename_map)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False
