from __future__ import annotations

import html
import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bond_analyzer.analytics import RATING_SCALE, enrich_bonds_dataframe, normalize_rating
from bond_analyzer.bcs_client import BcsApiError, BcsTradeApiClient
from bond_analyzer.bcs_report_parser import pdftotext_available
from bond_analyzer.bcs_report_store import (
    import_bcs_report,
    load_imported_bcs_reports,
    reconcile_live_portfolio_with_imported_reports,
)
from bond_analyzer.codex_cli import (
    CodexCliError,
    get_codex_cli_status,
    run_codex_financial_analysis,
)
from bond_analyzer.dcf import DCF_DEFAULT_GAP_THRESHOLD_PCT, run_dcf_valuation
from bond_analyzer.instrument_profile import build_unified_profile_view
from bond_analyzer.market_data import (
    fetch_bondization,
    fetch_bonds_snapshot,
    fetch_public_credit_ratings,
    fetch_security_archive_info,
    fetch_security_dividends,
    fetch_security_indices,
    fetch_security_price_history,
    fetch_security_reference,
    fetch_shares_snapshot,
    fetch_smartlab_bond_details,
    fetch_zcyc_snapshot,
)
from bond_analyzer.moex_client import IssApiError
from bond_analyzer.performance_engine import build_account_performance_result, build_live_account_value_summary
from bond_analyzer.portfolio_enrichment import (
    attach_bcs_instrument_metadata,
    attach_moex_cci_ratings,
    build_rating_selection_warnings,
    collect_registry_identifiers,
    load_moex_archive_lookup,
    prepare_moex_cci_ratings,
)
from bond_analyzer.portfolio_transformers import (
    attach_universe_to_positions,
    bond_instrument_mask,
    build_cash_summary,
    enrich_stock_portfolio,
    finalize_portfolio,
    position_name_from_row,
    prepare_other_portfolio,
    prepare_portfolio_positions,
    slice_by_instrument,
    stock_instrument_mask,
)
from bond_analyzer.rating_engine import (
    RATING_SOURCE_MODE_LABELS,
    RATING_SOURCE_MODE_MOEX,
    RATING_SOURCE_MODE_SMARTLAB,
)
from bond_analyzer.secure_store import (
    CredentialStoreError,
    BcsCredentialProfile,
    BcsCredentials,
    clear_bcs_credentials,
    keyring_available,
    list_bcs_credentials,
    load_bcs_credential_profile,
    save_bcs_credentials,
    set_default_bcs_credentials,
)
from bond_analyzer.smartlab_cache import load_smartlab_ratings_cache
from bond_analyzer.smartlab_client import SmartlabFetchError, SmartlabRatingsClient
from bond_analyzer.tax_engine import (
    TAX_LEGAL_NOTES,
    TAX_REGIME_IIS_NEW,
    TAX_REGIME_IIS_OLD,
    TAX_REGIME_LABELS,
    TAX_REGIME_OPTIONS,
    TAX_REGIME_ORDINARY,
    apply_tax_regime_defaults,
    build_closed_positions_tax_summary,
    build_russian_tax_year_summary,
    build_tax_law_input_frame,
    calc_russian_invest_tax,
    extract_available_tax_years,
    filter_tax_payments_by_period,
    infer_tax_regime_for_account,
    merge_tax_law_input_frames,
    resolve_tax_period_defaults,
)
from bond_analyzer.ui_shared import format_bond_group_label, format_currency_label, format_smartlab_section_label
from bond_analyzer.workspace_builder import (
    WorkspaceBuildDeps,
    apply_payment_summary_to_state,
    build_portfolio_page_state,
)
from bond_analyzer.workspace_context import (
    PortfolioPageState,
    build_workspace_title,
    load_bcs_instrument_metadata_for_profiles,
)
from bond_analyzer.workspace_pdf_reports import render_pdf_reports_tab
from bond_analyzer.workspace_service import (
    WorkspaceSessionRequest,
    WorkspaceSnapshotRequest,
    build_workspace_session,
    load_workspace_snapshots,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
BCS_DIALOG_API = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)


DISPLAY_COLUMNS = {
    "SECID": "Тикер",
    "POSITION_NAME": "Название",
    "instrumentType": "Тип инструмента",
    "portfolio_bucket": "Корзина",
    "SMARTLAB_SECTION": "Категория Smart-Lab",
    "SECTOR_NAME": "Сектор",
    "rating": "Рейтинг",
    "ISSUE_RATING": "Рейтинг выпуска",
    "ISSUE_RATING_SOURCE": "Источник рейтинга выпуска",
    "ISSUER_RATING": "Рейтинг эмитента",
    "ISSUER_RATING_SOURCE": "Источник рейтинга эмитента",
    "RATING_SELECTION_MODE": "Режим выбора рейтинга",
    "ARCHIVE_STATUS": "Статус в registry",
    "ARCHIVE_STATUS_SOURCE": "Источник статуса registry",
    "ARCHIVE_STATUS_NOTE": "Комментарий статуса registry",
    "quantity": "Количество",
    "purchase_date": "Дата покупки (PDF)",
    "purchase_date_source": "Источник даты покупки",
    "purchase_qty_pdf": "Количество по PDF",
    "reconciliation_status": "Статус сверки PDF",
    "reconciliation_note": "Комментарий сверки PDF",
    "UNIFIED_ISSUER": "Эмитент",
    "UNIFIED_SECTOR": "Сектор/категория",
    "UNIFIED_PROFILE_SOURCES": "Источники профиля",
    "BCS_RATING": "BCS heuristic rating",
    "bcs_price_pct_nominal": "Цена BCS, % от номинала",
    "price_pct_nominal": "Цена MOEX, % от номинала",
    "moex_price": "Цена MOEX",
    "price_change_pct": "Изм. MOEX за день, %",
    "currentValueRub": "Текущая стоимость, RUB",
    "balanceValueRub": "Стоимость входа, RUB",
    "portfolio_weight_pct": "Вес в портфеле, %",
    "unrealizedPL": "Нереализованный P/L, RUB",
    "unrealizedPercentPL": "Нереализованный P/L, %",
    "ytm_pct": "Доходность, %",
    "duration_days": "Дюрация, дней",
    "offer_kind": "Тип оферты",
    "OFFERDATE": "Дата оферты",
    "days_to_offer": "Дней до оферты",
    "yield_gap_bps": "Gap к fair, б.п.",
    "valuation_signal": "Fair-сигнал",
    "UNDERPRICING_SOURCE": "Источник недооценки",
    "dcf_gap_pct": "DCF gap, п.п.",
    "dcf_signal": "DCF-сигнал",
    "next_payment_date": "Ближ. выплата",
    "next_payment_type": "Тип выплаты",
    "next_payment_total": "Ближ. выплата, сумма",
}

DEFAULT_DISPLAY_COLUMNS = [
    "SECID",
    "POSITION_NAME",
    "instrumentType",
    "portfolio_bucket",
    "SECTOR_NAME",
    "rating",
    "quantity",
    "purchase_date",
    "purchase_qty_pdf",
    "reconciliation_status",
    "portfolio_weight_pct",
    "currentValueRub",
    "unrealizedPL",
    "ytm_pct",
    "duration_days",
    "OFFERDATE",
    "days_to_offer",
    "yield_gap_bps",
    "valuation_signal",
    "next_payment_date",
    "next_payment_total",
    "dcf_gap_pct",
    "dcf_signal",
]

SECTOR_KEYWORDS = {
    "финанс": "Финансы",
    "нефти и газа": "Нефть и газ",
    "нефти&газа": "Нефть и газ",
    "нефт": "Нефть и газ",
    "газа": "Нефть и газ",
    "металлов и добычи": "Металлы и добыча",
    "добычи": "Металлы и добыча",
    "металл": "Металлы и добыча",
    "транспорта": "Транспорт",
    "транспорт": "Транспорт",
    "электроэнерг": "Электроэнергетика",
    "телеком": "Телекомы",
    "химии и нефтехимии": "Химия и нефтехимия",
    "химии": "Химия и нефтехимия",
    "потребитель": "Потребительский сектор",
    "строительства": "Строительство",
    "машиностро": "Машиностроение",
    "it": "IT",
    "информацион": "IT",
}

RATING_TO_SCORE = {name: len(RATING_SCALE) - idx for idx, name in enumerate(RATING_SCALE)}
INVESTMENT_GRADE = set(RATING_SCALE[:10])
COMPLEX_BOND_FLAGS = ["has_offer", "has_call_option", "has_put_option", "is_amortizing", "is_floating_coupon", "is_index_linked"]
TAXABLE_PAYMENT_EVENT_TYPES = {"Купон", "Дивиденд (реестр)"}
PRINCIPAL_PAYMENT_EVENT_TYPES = {"Погашение", "Амортизация"}
AGENT_EXPORT_DESCRIPTIONS = {
    "summary": "Агрегированные метрики портфеля на момент выгрузки.",
    "positions": "Полный снимок текущих позиций портфеля с обогащением из BCS, MOEX и Smart-Lab.",
    "payments": "Будущие выплаты по позициям: купоны, амортизация, погашение, дивиденды.",
    "cash": "Денежные остатки, сгруппированные по валюте.",
    "asset_mix": "Разбивка стоимости портфеля по классам активов.",
    "diagnostics": "Диагностические метрики концентрации, качества и сложности облигационной части.",
    "dcf_meta": "Служебные параметры последнего расчета DCF, если он был запущен.",
    "dictionary": "Словарь секций и ключевых полей, чтобы CSV был самодостаточным для внешнего анализа.",
}

AGENT_EXPORT_FIELD_DESCRIPTIONS = {
    "record_type": "Тип записи внутри объединенного CSV.",
    "section": "Секция выгрузки: summary, positions, payments, cash, asset_mix, diagnostics, dcf_meta, dictionary.",
    "account_ref": "Номер счета BCS, к которому относится snapshot.",
    "generated_at_utc": "UTC-время формирования CSV.",
    "SECID": "Тикер/код бумаги.",
    "POSITION_NAME": "Название позиции; для недооцененных бумаг может включать тег источника сигнала.",
    "instrumentType": "Тип инструмента: BONDS, STOCK и т.д.",
    "portfolio_bucket": "Портфельная корзина: для облигаций категория Smart-Lab, для акций сектор.",
    "SMARTLAB_SECTION": "Категория облигации по Smart-Lab.",
    "SECTOR_NAME": "Сектор акции.",
    "SECTOR_SOURCE": "Источник секторной классификации акции.",
    "rating": "Нормализованный рейтинг облигации.",
    "RATING_SOURCE": "Источник рейтинга облигации.",
    "ISSUE_RATING": "Рейтинг выпуска после применения выбранного режима источника.",
    "ISSUE_RATING_SOURCE": "Источник, из которого взят рейтинг выпуска.",
    "ISSUER_RATING": "Рейтинг эмитента или его BCS credit-risk proxy, если он доступен.",
    "ISSUER_RATING_SOURCE": "Источник рейтинга эмитента.",
    "RATING_SELECTION_MODE": "Текущий режим выбора рейтинга: Auto, Smart-Lab, BCS или MOEX.",
    "ARCHIVE_STATUS": "Статус бумаги в локальном instrument registry: active, redeemed, delisted, archived или unknown.",
    "ARCHIVE_STATUS_SOURCE": "Источник, на основании которого определен registry status.",
    "ARCHIVE_STATUS_NOTE": "Пояснение, почему бумаге присвоен текущий registry status.",
    "quantity": "Количество бумаг в позиции.",
    "purchase_date": "Дата покупки позиции, восстановленная из импортированного BCS PDF.",
    "purchase_date_source": "Источник даты покупки позиции.",
    "purchase_qty_pdf": "Количество бумаги по последнему импортированному BCS PDF.",
    "reconciliation_status": "Статус сверки live-позиции BCS с импортированным PDF.",
    "reconciliation_note": "Комментарий к результату сверки live-позиции с PDF.",
    "UNIFIED_NAME": "Единое название бумаги после нормализации по источникам.",
    "UNIFIED_NAME_SOURCE": "Источник, из которого взято единое название бумаги.",
    "UNIFIED_ISIN": "Единый ISIN бумаги после нормализации по источникам.",
    "UNIFIED_ISIN_SOURCE": "Источник, из которого взят ISIN.",
    "UNIFIED_ISSUER": "Единый эмитент бумаги после нормализации по источникам.",
    "UNIFIED_ISSUER_SOURCE": "Источник, из которого взят эмитент.",
    "UNIFIED_SECTOR": "Единый сектор/категория бумаги после нормализации по источникам.",
    "UNIFIED_SECTOR_SOURCE": "Источник, из которого взят сектор/категория.",
    "UNIFIED_PROFILE_SOURCES": "Список источников, участвовавших в сборке unified profile.",
    "BCS_RATING": "Технический BCS heuristic rating, если он доступен.",
    "currentValueRub": "Текущая стоимость позиции в RUB по данным BCS.",
    "balanceValueRub": "Стоимость входа/балансовая стоимость позиции в RUB.",
    "portfolio_weight_pct": "Вес позиции в общем портфеле, %. ",
    "unrealizedPL": "Нереализованный финансовый результат в RUB.",
    "unrealizedPercentPL": "Нереализованный финансовый результат в процентах.",
    "currency": "Валюта инструмента или денежного остатка.",
    "ytm_pct": "Текущая доходность облигации к расчетной дате MOEX, % годовых.",
    "duration_days": "Дюрация/срок до расчетной даты в днях.",
    "offer_kind": "Тип оферты/опциона, если его удалось определить по данным MOEX.",
    "OFFERDATE": "Ближайшая дата оферты/опциона/выкупа по данным MOEX ISS.",
    "days_to_offer": "Количество дней до ближайшей даты оферты/опциона/выкупа; для прошлых дат может быть пустым.",
    "yield_gap_bps": "Отклонение доходности от fair yield, б.п.",
    "valuation_signal": "Сигнал peer-mispricing модели.",
    "UNDERPRICING_SOURCE": "Источник сигнала недооценки: mispricing, DCF или оба.",
    "dcf_gap_pct": "Отклонение рыночной цены от DCF fair value, п.п.",
    "dcf_signal": "Сигнал DCF модели.",
    "next_payment_date": "Дата ближайшей выплаты по позиции.",
    "next_payment_type": "Тип ближайшей выплаты.",
    "next_payment_total": "Сумма ближайшей выплаты с валютой.",
    "event_date": "Дата будущей выплаты.",
    "event_type": "Тип выплаты: coupon, amortization, redemption, dividend и т.д.",
    "per_unit_cashflow": "Выплата на одну бумагу.",
    "total_cashflow": "Общая выплата по позиции в валюте бумаги.",
    "cashflow_rub": "Оценка выплаты в RUB, если валюта RUB.",
    "source": "Источник данных по выплате.",
    "metric": "Название агрегированной метрики в summary.",
    "value": "Значение метрики.",
    "unit": "Единица измерения метрики.",
    "Актив": "Класс актива в asset_mix.",
    "Стоимость, RUB": "Стоимость в RUB.",
    "Вес, %": "Вес в процентах.",
    "Метрика": "Название диагностической метрики.",
    "Значение": "Значение диагностической метрики.",
    "Комментарий": "Краткое пояснение к диагностической метрике.",
    "field_name": "Имя поля в объединенном CSV.",
    "description": "Описание поля или секции.",
}

PORTFOLIO_RATING_SOURCE_MODE_OPTIONS = [RATING_SOURCE_MODE_SMARTLAB, RATING_SOURCE_MODE_MOEX]
PORTFOLIO_DEFAULT_RATING_SOURCE_MODE = RATING_SOURCE_MODE_MOEX
@st.cache_data(ttl=60)
def load_bcs_portfolio_snapshot(profile_id: str) -> pd.DataFrame:
    profile = load_bcs_credential_profile(profile_id=profile_id)
    if profile is None:
        raise BcsApiError("BCS token не найден для выбранного профиля.")

    client = BcsTradeApiClient.from_profile(profile)
    snapshot = client.fetch_portfolio_snapshot()
    if snapshot.empty:
        return snapshot

    data = snapshot.copy()
    data["credential_profile_id"] = profile.profile_id
    data["credential_profile_name"] = profile.name
    data["credential_source"] = profile.source
    return data


@st.cache_data(ttl=86400)
def load_bcs_stock_metadata(profile_id: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    profile = load_bcs_credential_profile(profile_id=profile_id)
    if profile is None:
        raise BcsApiError("BCS token не найден для выбранного профиля.")

    client = BcsTradeApiClient.from_profile(profile)
    return client.fetch_stock_metadata_by_tickers(list(tickers))


@st.cache_data(ttl=86400)
def load_bcs_instrument_metadata(profile_id: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    profile = load_bcs_credential_profile(profile_id=profile_id)
    if profile is None:
        raise BcsApiError("BCS token не найден для выбранного профиля.")

    client = BcsTradeApiClient.from_profile(profile)
    return client.fetch_instrument_metadata_by_tickers(list(tickers))


@st.cache_data(ttl=3600)
def load_moex_cci_ratings(identifiers: tuple[str, ...]) -> pd.DataFrame:
    return fetch_public_credit_ratings(list(identifiers))


@st.cache_data(ttl=86400)
def load_moex_security_archive_info(identifier: str) -> dict[str, Any]:
    return fetch_security_archive_info(identifier)


@st.cache_data(ttl=86400)
def load_moex_security_reference(identifier: str) -> dict[str, Any]:
    return fetch_security_reference(identifier)


@st.cache_data(ttl=86400)
def load_moex_security_price_history(secid: str, market: str, date_from: str, date_to: str) -> pd.DataFrame:
    return fetch_security_price_history(secid, market=market, date_from=date_from, date_to=date_to)


@st.cache_data(ttl=600)
def load_bonds_snapshot() -> pd.DataFrame:
    return fetch_bonds_snapshot()


@st.cache_data(ttl=600)
def load_shares_snapshot() -> pd.DataFrame:
    return fetch_shares_snapshot()


@st.cache_data(ttl=600)
def load_zcyc_snapshot() -> pd.DataFrame:
    return fetch_zcyc_snapshot()


@st.cache_data(ttl=86400)
def load_bondization(secid: str) -> dict[str, pd.DataFrame]:
    return fetch_bondization(secid)


@st.cache_data(ttl=86400)
def load_security_dividends(secid: str) -> pd.DataFrame:
    return fetch_security_dividends(secid)


@st.cache_data(ttl=86400)
def load_security_indices(secid: str) -> pd.DataFrame:
    return fetch_security_indices(secid)


@st.cache_data(ttl=86400)
def load_smartlab_bond_details(secid: str) -> dict[str, Any]:
    return fetch_smartlab_bond_details(secid)


@st.cache_data(ttl=30)
def load_codex_cli_status_cached() -> dict[str, Any]:
    status = get_codex_cli_status()
    return {
        "available": status.available,
        "authenticated": status.authenticated,
        "binary_path": status.binary_path,
        "version": status.version,
        "auth_mode": status.auth_mode,
        "status_text": status.status_text,
    }


@st.cache_data(ttl=60)
def load_imported_bcs_reports_cached() -> dict[str, pd.DataFrame]:
    bundle = load_imported_bcs_reports()
    return {
        "metadata": bundle.metadata.copy(),
        "account_summary": bundle.account_summary.copy(),
        "open_positions": bundle.open_positions.copy(),
        "closed_positions": bundle.closed_positions.copy(),
        "warnings": bundle.warnings.copy(),
        "logs": bundle.logs.copy(),
    }


@st.cache_data(ttl=600)
def load_analyzed_bond_universe() -> pd.DataFrame:
    raw_data = load_bonds_snapshot()
    smartlab_raw, _ = load_smartlab_ratings_cache()
    smartlab_df = _prepare_smartlab_cache(smartlab_raw)

    ratings_df: pd.DataFrame | None = None
    ratings_extra_df: pd.DataFrame | None = None
    if not smartlab_df.empty:
        ratings_df = smartlab_df[["SECID", "RATING", "RATING_SOURCE"]].copy()
        ratings_extra_df = smartlab_df[
            ["SECID", "RATING_SOURCE", "SMARTLAB_SECTION", "SMARTLAB_URL", "SMARTLAB_FETCHED_AT_UTC"]
        ].copy()

    data = enrich_bonds_dataframe(raw_data, ratings_df=ratings_df)
    if ratings_extra_df is not None and not ratings_extra_df.empty:
        data = data.merge(ratings_extra_df, on="SECID", how="left")
    return _add_signal_annotation_columns(data)


@st.cache_data(ttl=600)
def load_prepared_share_universe() -> pd.DataFrame:
    return _prepare_share_universe(load_shares_snapshot())


def main() -> None:
    st.set_page_config(page_title="BCS Workspace", page_icon=":briefcase:", layout="wide")
    title_slot = st.empty()
    title_slot.title("BCS Workspace")
    _show_bcs_flash_message()

    action_col1, action_col2, action_col3 = st.columns([1, 1, 4])
    if action_col1.button("Обновить данные", key="bcs_refresh_workspace"):
        load_bcs_portfolio_snapshot.clear()
        load_bcs_stock_metadata.clear()
        load_bcs_instrument_metadata.clear()
        load_moex_cci_ratings.clear()
        load_moex_security_archive_info.clear()
        load_moex_security_reference.clear()
        load_moex_security_price_history.clear()
        load_bonds_snapshot.clear()
        load_shares_snapshot.clear()
        load_analyzed_bond_universe.clear()
        load_prepared_share_universe.clear()
        load_bondization.clear()
        load_security_dividends.clear()
        load_smartlab_bond_details.clear()
        st.rerun()
    if action_col2.button("Добавить API ключ", key="bcs_open_add_profile"):
        st.session_state["bcs_show_add_profile_dialog"] = True
    action_col3.caption(
        "Ключи хранятся в системном keyring. Агрегация строится по всем выбранным API-ключам и счетам внутри них."
    )

    imported_reports = load_imported_bcs_reports_cached()

    if st.session_state.get("bcs_show_add_profile_dialog") and BCS_DIALOG_API is not None:
        _render_add_bcs_profile_dialog()
    if st.session_state.get("bcs_show_add_profile_dialog") and BCS_DIALOG_API is None:
        st.divider()
        _render_add_bcs_profile_form()

    profiles = list_bcs_credentials()
    if not profiles:
        st.warning("Подключения BCS еще не добавлены.")
        if not keyring_available():
            st.info(
                "Системный keyring backend не обнаружен. Для Linux обычно нужен SecretService "
                "(gnome-keyring/libsecret), для macOS Keychain, для Windows Credential Manager."
            )
        elif BCS_DIALOG_API is None:
            st.info("Текущая версия Streamlit не поддерживает модальные окна, поэтому форма добавления показана inline.")
        pdf_tab, = st.tabs(["Отчёты PDF"])
        with pdf_tab:
            _render_pdf_reports_tab(imported_reports)
        return

    profiles_by_id = {profile.profile_id: profile for profile in profiles}
    default_profile_ids = _default_selected_profile_ids(profiles)
    selected_profile_ids = st.multiselect(
        "Подключения BCS",
        options=[profile.profile_id for profile in profiles],
        default=default_profile_ids,
        format_func=lambda profile_id: _format_profile_option(profile_id, profiles_by_id),
        key="bcs_selected_profile_ids",
        help="По умолчанию анализируются все сохраненные подключения, чтобы показывать общий срез по всем счетам.",
    )
    if not selected_profile_ids:
        st.warning("Выберите хотя бы одно подключение BCS.")
        return

    with st.spinner("Загрузка портфелей BCS по выбранным подключениям..."):
        snapshot_result = load_workspace_snapshots(
            WorkspaceSnapshotRequest(profile_ids=selected_profile_ids),
            snapshot_loader=load_bcs_portfolio_snapshot,
        )

    for message in snapshot_result.snapshot_errors:
        st.warning(message)

    if snapshot_result.portfolio_raw.empty:
        st.info("BCS API не вернул позиции или деньги по выбранным подключениям.")
        return

    account_options = snapshot_result.account_options
    selected_accounts: list[str] = []
    if account_options:
        selected_accounts = st.multiselect(
            "Счета BCS внутри выбранных подключений",
            options=account_options,
            default=account_options,
            key="bcs_selected_accounts",
            help="Общий режим по всем счетам включен по умолчанию; при необходимости можно сузить анализ до конкретных счетов.",
        )
        if not selected_accounts:
            st.warning("Выберите хотя бы один счет BCS.")
            return
    else:
        st.info("BCS API не вернул номера счетов для текущего snapshot. Используется общий режим без фильтра по account.")

    horizon_days = st.slider(
        "Горизонт списка выплат и экспорта, дней",
        min_value=30,
        max_value=1095,
        value=365,
        step=30,
        key="bcs_horizon_days",
    )
    normalized_rating_source_mode = _coerce_portfolio_rating_source_mode(st.session_state.get("bcs_rating_source_mode"))
    if st.session_state.get("bcs_rating_source_mode") != normalized_rating_source_mode:
        st.session_state["bcs_rating_source_mode"] = normalized_rating_source_mode

    rating_source_mode = st.selectbox(
        "Источник рейтинга для текущих позиций",
        options=PORTFOLIO_RATING_SOURCE_MODE_OPTIONS,
        index=PORTFOLIO_RATING_SOURCE_MODE_OPTIONS.index(normalized_rating_source_mode),
        format_func=lambda mode: RATING_SOURCE_MODE_LABELS.get(mode, mode),
        key="bcs_rating_source_mode",
        help="Для отображения доступны только Smart-Lab и MOEX. Карточка выбранной бумаги отдельно показывает MOEX-рейтинг, если он доступен.",
    )

    try:
        with st.spinner("Подготовка агрегированного портфеля и рыночных данных..."):
            workspace_session = build_workspace_session(
                WorkspaceSessionRequest(
                    snapshot_result=snapshot_result,
                    selected_accounts=selected_accounts,
                    profiles_by_id=profiles_by_id,
                    imported_reports=imported_reports,
                    rating_source_mode=rating_source_mode,
                    horizon_days=horizon_days,
                ),
                workspace_builder_deps=_workspace_build_deps(),
                workspace_state_builder=build_portfolio_page_state,
                moex_cci_loader=load_moex_cci_ratings,
                moex_cci_prepare=prepare_moex_cci_ratings,
                make_bondization_fetcher=_make_preloaded_bondization_fetcher,
                upcoming_payments_builder=lambda state, bondization_fetcher, horizon_days: _build_upcoming_payments(
                    bond_portfolio=state.bond_portfolio,
                    stock_portfolio=state.stock_portfolio,
                    bondization_fetcher=bondization_fetcher,
                    dividends_fetcher=load_security_dividends,
                    horizon_days=horizon_days,
                ),
                payment_summary_builder=_next_payment_by_security,
                payment_summary_applier=lambda state, payment_summary: apply_payment_summary_to_state(
                    state,
                    payment_summary,
                    bond_instrument_mask=bond_instrument_mask,
                    stock_instrument_mask=stock_instrument_mask,
                ),
            )
    except (IssApiError, BcsApiError) as err:
        st.error(str(err))
        return

    state = workspace_session.state

    if state.positions.empty and state.cash.empty:
        st.info("В выбранных счетах нет позиций и денежных остатков.")
        return

    title_slot.title(build_workspace_title(state))
    _render_bond_preload_notice(state)
    _render_pdf_reconciliation_notice(state)
    _render_rating_source_notice(state)
    _render_instrument_registry_notice(state)

    bondization_fetcher = workspace_session.bondization_fetcher
    upcoming_payments = workspace_session.upcoming_payments

    dcf_signature, dcf_results, dcf_meta = _restore_saved_dcf_results(state)
    if not dcf_results.empty:
        _apply_dcf_results_to_state(state, dcf_results)

    accounts_tab, overview_tab, performance_tab, taxes_tab, analytics_tab, portfolio_tab, pdf_tab, tools_tab = st.tabs(
        ["Счета", "Обзор", "Доходность", "Налоги", "Аналитика", "Портфель", "Отчёты PDF", "Инструменты"]
    )

    with accounts_tab:
        _render_accounts_tab(
            profiles=profiles,
            profiles_by_id=profiles_by_id,
            selected_profile_ids=selected_profile_ids,
            loaded_profile_ids=snapshot_result.loaded_profile_ids,
            state=state,
            snapshot_errors=snapshot_result.snapshot_errors,
        )

    with overview_tab:
        _render_overview_tab(state)

    with performance_tab:
        _render_performance_tab(state=state, imported_reports=imported_reports)

    with taxes_tab:
        _render_taxes_tab(
            state=state,
            imported_reports=imported_reports,
            bondization_fetcher=bondization_fetcher,
            dividends_fetcher=load_security_dividends,
        )

    with analytics_tab:
        dcf_results, dcf_meta = _render_analytics_tab(
            state=state,
            dcf_signature=dcf_signature,
            existing_dcf_results=dcf_results,
            existing_dcf_meta=dcf_meta,
        )

    with portfolio_tab:
        _render_portfolio_tab(
            state=state,
            upcoming_payments=upcoming_payments,
            dcf_meta=dcf_meta,
        )

    with pdf_tab:
        render_pdf_reports_tab(
            imported_reports,
            load_imported_reports_cached=load_imported_bcs_reports_cached,
            import_report=import_bcs_report,
            pdftotext_available_fn=pdftotext_available,
            format_number=_fmt_num,
            format_percent=_fmt_percent,
            format_days=_fmt_days,
        )

    with tools_tab:
        _render_tools_tab(
            state=state,
            upcoming_payments=upcoming_payments,
            dcf_meta=dcf_meta,
        )


def _show_bcs_flash_message() -> None:
    flash = str(st.session_state.pop("bcs_flash_message", "") or "").strip()
    if flash:
        st.success(flash)


def _coerce_portfolio_rating_source_mode(value: Any) -> str:
    normalized = str(value or "").strip().upper()
    if normalized in PORTFOLIO_RATING_SOURCE_MODE_OPTIONS:
        return normalized
    return PORTFOLIO_DEFAULT_RATING_SOURCE_MODE


def _default_selected_profile_ids(profiles: list[BcsCredentialProfile]) -> list[str]:
    if not profiles:
        return []
    return [profile.profile_id for profile in profiles]


def _format_profile_option(profile_id: str, profiles_by_id: dict[str, BcsCredentialProfile]) -> str:
    profile = profiles_by_id.get(profile_id)
    if profile is None:
        return str(profile_id)
    source_tag = "ENV" if profile.source == "env" else "keyring"
    default_tag = " default" if profile.is_default else ""
    return f"{profile.name} [{source_tag}{default_tag}]"


def _workspace_build_deps() -> WorkspaceBuildDeps:
    return WorkspaceBuildDeps(
        prepare_portfolio_positions=prepare_portfolio_positions,
        bond_instrument_mask=bond_instrument_mask,
        stock_instrument_mask=stock_instrument_mask,
        load_analyzed_bond_universe=load_analyzed_bond_universe,
        load_prepared_share_universe=load_prepared_share_universe,
        load_bcs_instrument_metadata_for_profiles=lambda profile_ids, tickers: load_bcs_instrument_metadata_for_profiles(
            profile_ids,
            tickers,
            load_bcs_instrument_metadata,
        ),
        attach_universe_to_positions=attach_universe_to_positions,
        attach_bcs_instrument_metadata=attach_bcs_instrument_metadata,
        preload_bond_portfolio_data=_preload_bond_portfolio_data,
        enrich_stock_portfolio=lambda df: enrich_stock_portfolio(
            df,
            first_not_null=_first_not_null,
            indices_loader=load_security_indices,
            sector_inferer=_infer_sector_from_indices,
        ),
        prepare_other_portfolio=lambda df: prepare_other_portfolio(
            df,
            currency_label=_currency_label,
            position_name_resolver=position_name_from_row,
        ),
        finalize_portfolio=lambda df, total_portfolio_value: finalize_portfolio(
            df,
            total_portfolio_value,
            currency_label=_currency_label,
            smartlab_section_label=_smartlab_section_label,
            bond_mask=bond_instrument_mask,
            position_name_resolver=position_name_from_row,
        ),
        reconcile_live_portfolio_with_imported_reports=reconcile_live_portfolio_with_imported_reports,
        attach_moex_cci_ratings=attach_moex_cci_ratings,
        build_rating_selection_warnings=lambda portfolio, rating_source_mode: build_rating_selection_warnings(
            portfolio,
            rating_source_mode,
            bond_mask=bond_instrument_mask,
        ),
        collect_registry_identifiers=collect_registry_identifiers,
        load_moex_archive_lookup=lambda identifiers: load_moex_archive_lookup(
            identifiers,
            archive_loader=load_moex_security_archive_info,
        ),
        build_cash_summary=lambda cash: build_cash_summary(cash, currency_label=_currency_label),
    )


def _render_bond_preload_notice(state: PortfolioPageState) -> None:
    if state.bond_preload_status.empty:
        return

    status = state.bond_preload_status.copy()
    total = len(status)
    bondization_ok = int(status["bondization_status"].astype(str).eq("loaded").sum()) if "bondization_status" in status.columns else 0
    smartlab_loaded = int(status["smartlab_detail_status"].astype(str).eq("loaded").sum()) if "smartlab_detail_status" in status.columns else 0
    warnings_count = len(state.bond_preload_warnings)
    st.caption(
        f"Bond preload: {total} бумаг, график MOEX {bondization_ok}/{total}, "
        f"Smart-Lab detail fallback {smartlab_loaded}, предупреждений {warnings_count}."
    )

    if state.bond_preload_warnings.empty:
        return

    st.warning(
        "Не по всем облигациям удалось собрать полный набор данных до построения аналитики. "
        "Проблемные бумаги перечислены ниже."
    )
    with st.expander("Проблемы preload по облигациям", expanded=False):
        st.dataframe(state.bond_preload_warnings, use_container_width=True, hide_index=True)


def _render_pdf_reconciliation_notice(state: PortfolioPageState) -> None:
    if state.portfolio.empty:
        return

    status = state.portfolio.get("reconciliation_status", pd.Series(index=state.portfolio.index, dtype="object")).fillna("").astype(str)
    resolved_mask = status.isin({"resolved", "resolved_name_match"})
    resolved_count = int(resolved_mask.sum())
    warning_count = len(state.reconciliation_warnings)
    total_positions = len(state.portfolio)
    matched_dates = int(state.portfolio.get("purchase_date", pd.Series(index=state.portfolio.index, dtype="object")).notna().sum())

    st.caption(
        f"PDF reconciliation: дата покупки подтверждена для {matched_dates}/{total_positions} позиций, "
        f"полностью сверено {resolved_count}/{total_positions}, предупреждений {warning_count}."
    )

    if not state.reconciliation_warnings.empty:
        st.warning(
            "Не по всем текущим позициям удалось подтвердить дату покупки и количество по последнему импортированному PDF."
        )
        with st.expander("Проблемы сверки live BCS с PDF", expanded=False):
            st.dataframe(
                state.reconciliation_warnings.rename(
                    columns={
                        "account_id": "Счет",
                        "SECID": "Тикер",
                        "POSITION_NAME": "Название",
                        "quantity_live": "Количество live",
                        "quantity_pdf": "Количество PDF",
                        "reconciliation_status": "Статус",
                        "message": "Проблема",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


def _render_rating_source_notice(state: PortfolioPageState) -> None:
    if state.portfolio.empty:
        return

    bond_portfolio = state.portfolio[bond_instrument_mask(state.portfolio)].copy()
    total_bonds = len(bond_portfolio)
    if total_bonds <= 0:
        return

    issue_count = int(bond_portfolio.get("ISSUE_RATING", pd.Series(index=bond_portfolio.index, dtype="object")).notna().sum())
    issuer_count = int(bond_portfolio.get("ISSUER_RATING", pd.Series(index=bond_portfolio.index, dtype="object")).notna().sum())
    st.caption(
        f"Рейтинги: режим {RATING_SOURCE_MODE_LABELS.get(state.rating_source_mode, state.rating_source_mode)}, "
        f"рейтинг выпуска найден для {issue_count}/{total_bonds}, рейтинг эмитента для {issuer_count}/{total_bonds}."
    )
    if state.rating_status_message:
        st.warning(state.rating_status_message)
    if not state.rating_warnings.empty:
        st.warning("Не для всех облигаций удалось подтвердить рейтинг по выбранному режиму.")
        with st.expander("Проблемы слоя рейтингов", expanded=False):
            st.dataframe(state.rating_warnings, use_container_width=True, hide_index=True)

    if not state.reconciliation_logs.empty:
        with st.expander("Лог сверки live BCS с PDF", expanded=False):
            st.dataframe(
                state.reconciliation_logs.rename(
                    columns={
                        "created_at_utc": "UTC",
                        "account_id": "Счет",
                        "SECID": "Тикер",
                        "POSITION_NAME": "Название",
                        "quantity_live": "Количество live",
                        "quantity_pdf": "Количество PDF",
                        "reconciliation_status": "Статус",
                        "level": "Уровень",
                        "message": "Сообщение",
                        "details": "Подробности",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


def _render_instrument_registry_notice(state: PortfolioPageState) -> None:
    registry = state.instrument_registry.copy()
    if registry.empty:
        return

    status_series = registry.get("ARCHIVE_STATUS", pd.Series(index=registry.index, dtype="object")).fillna("unknown").astype(str)
    active_count = int(status_series.eq("active").sum())
    non_active_count = int(status_series.ne("active").sum())
    updated_at = state.instrument_registry_meta.get("updated_at_utc", "n/a")
    st.caption(
        f"Instrument registry: {len(registry)} бумаг, active {active_count}, неактивных/исторических {non_active_count}, обновлен {updated_at}."
    )
    if not state.instrument_registry_warnings.empty:
        st.warning("В instrument registry есть бумаги со статусами `redeemed`, `delisted` или `unknown`.")
        with st.expander("Проблемы instrument registry", expanded=False):
            st.dataframe(state.instrument_registry_warnings, use_container_width=True, hide_index=True)


def _restore_saved_dcf_results(state: PortfolioPageState) -> tuple[tuple[str, ...], pd.DataFrame, dict[str, Any]]:
    signature = tuple(sorted(state.bond_portfolio["SECID"].dropna().astype(str).unique().tolist()))
    stored_signature = st.session_state.get("portfolio_dcf_signature")
    stored_results = st.session_state.get("portfolio_dcf_results")
    if stored_signature == signature and isinstance(stored_results, pd.DataFrame):
        return signature, stored_results.copy(), dict(st.session_state.get("portfolio_dcf_meta", {}))
    return signature, pd.DataFrame(), {}


def _apply_dcf_results_to_state(state: PortfolioPageState, dcf_results: pd.DataFrame) -> None:
    if dcf_results.empty:
        return

    merge_columns = [column for column in dcf_results.columns if column not in {"SECID", "BOARDID"}]
    portfolio = state.portfolio.drop(columns=[column for column in merge_columns if column in state.portfolio.columns], errors="ignore")
    portfolio = portfolio.merge(dcf_results, on=["SECID", "BOARDID"], how="left")
    portfolio = _add_signal_annotation_columns(portfolio)
    portfolio["POSITION_NAME"] = portfolio.apply(position_name_from_row, axis=1)
    state.portfolio = portfolio
    state.bond_portfolio = portfolio[bond_instrument_mask(portfolio)].copy()
    state.stock_portfolio = portfolio[stock_instrument_mask(portfolio)].copy()


def _render_accounts_tab(
    *,
    profiles: list[BcsCredentialProfile],
    profiles_by_id: dict[str, BcsCredentialProfile],
    selected_profile_ids: list[str],
    loaded_profile_ids: list[str],
    state: PortfolioPageState,
    snapshot_errors: list[str],
) -> None:
    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
    summary_col1.metric("Подключений всего", f"{len(profiles):,}")
    summary_col2.metric("Подключений в анализе", f"{len(selected_profile_ids):,}")
    summary_col3.metric("Счетов БКС", f"{len(state.accounts):,}")
    summary_col4.metric("Рабочих загрузок", f"{len(loaded_profile_ids):,}")

    profiles_tab, accounts_tab = st.tabs(["Подключения", "Счета БКС"])

    with profiles_tab:
        st.caption("Список API-ключей, доступных для общего анализа портфеля.")
        st.dataframe(
            _build_profiles_table(profiles, selected_profile_ids),
            use_container_width=True,
            hide_index=True,
        )

        manageable_profiles = [profile for profile in profiles if profile.source == "keyring"]
        if manageable_profiles:
            manage_profile_id = st.selectbox(
                "Профиль для действий",
                options=[profile.profile_id for profile in manageable_profiles],
                format_func=lambda profile_id: _format_profile_option(profile_id, profiles_by_id),
                key="bcs_manage_profile_id",
            )
            manage_col1, manage_col2 = st.columns([1, 1])
            if manage_col1.button("Сделать default", key="bcs_set_default_profile"):
                try:
                    set_default_bcs_credentials(manage_profile_id)
                except CredentialStoreError as err:
                    st.error(str(err))
                else:
                    st.session_state["bcs_flash_message"] = f"Профиль `{manage_profile_id}` назначен основным."
                    st.rerun()
            if manage_col2.button("Удалить профиль", key="bcs_delete_profile"):
                clear_bcs_credentials(profile_id=manage_profile_id)
                load_bcs_portfolio_snapshot.clear()
                load_bcs_stock_metadata.clear()
                st.session_state["bcs_flash_message"] = f"Профиль `{manage_profile_id}` удален."
                st.rerun()

        if snapshot_errors:
            st.caption("Ошибки загрузки по отдельным ключам не мешают анализировать те подключения, которые успешно ответили.")

    with accounts_tab:
        st.caption("Ниже реальные номера счетов, которые вернулись из BCS API по выбранным подключениям.")
        st.dataframe(
            _build_accounts_table(state),
            use_container_width=True,
            hide_index=True,
        )


def _build_profiles_table(profiles: list[BcsCredentialProfile], selected_profile_ids: list[str]) -> pd.DataFrame:
    rows = []
    selected_ids = set(selected_profile_ids)
    for profile in profiles:
        rows.append(
            {
                "Профиль": profile.name,
                "ID": profile.profile_id,
                "Источник": profile.source,
                "Выбран": "Да" if profile.profile_id in selected_ids else "",
                "Default": "Да" if profile.is_default else "",
                "Тип токена": profile.credentials.kind,
                "client_id": profile.credentials.client_id,
                "Токен": profile.masked_token,
            }
        )
    return pd.DataFrame(rows)


def _build_accounts_table(state: PortfolioPageState) -> pd.DataFrame:
    positions = state.positions.copy()
    cash = state.cash.copy()

    if positions.empty and cash.empty:
        return pd.DataFrame(columns=["Счет", "Подключение", "Позиций", "Стоимость бумаг, RUB", "Деньги, RUB", "Итого, RUB", "P/L, RUB"])

    pos_group = pd.DataFrame(columns=["account", "credential_profile_name", "positions_count", "securities_value_rub", "unrealized_pl_rub"])
    if not positions.empty:
        pos_group = (
            positions.groupby(["account", "credential_profile_name"], as_index=False)
            .agg(
                positions_count=("SECID", "size"),
                securities_value_rub=("currentValueRub", "sum"),
                unrealized_pl_rub=("unrealizedPL", "sum"),
            )
        )

    cash_group = pd.DataFrame(columns=["account", "credential_profile_name", "cash_value_rub"])
    if not cash.empty:
        cash_group = cash.groupby(["account", "credential_profile_name"], as_index=False).agg(cash_value_rub=("currentValueRub", "sum"))

    summary = pd.merge(pos_group, cash_group, on=["account", "credential_profile_name"], how="outer")
    for column in ["positions_count", "securities_value_rub", "unrealized_pl_rub", "cash_value_rub"]:
        if column not in summary.columns:
            summary[column] = 0.0
        summary[column] = pd.to_numeric(summary[column], errors="coerce").fillna(0.0)

    summary["total_value_rub"] = summary["securities_value_rub"] + summary["cash_value_rub"]
    summary = summary.rename(
        columns={
            "account": "Счет",
            "credential_profile_name": "Подключение",
            "positions_count": "Позиций",
            "securities_value_rub": "Стоимость бумаг, RUB",
            "cash_value_rub": "Деньги, RUB",
            "total_value_rub": "Итого, RUB",
            "unrealized_pl_rub": "P/L, RUB",
        }
    )
    return summary.sort_values(["Итого, RUB", "Счет"], ascending=[False, True]).reset_index(drop=True)


def _render_overview_tab(state: PortfolioPageState) -> None:
    metrics_tab, structure_tab, cash_tab = st.tabs(["Итоги", "Структура", "Денежные остатки"])

    with metrics_tab:
        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Всего позиций", f"{len(state.positions):,}")
        metric2.metric("Стоимость портфеля, RUB", _fmt_num(state.total_portfolio_value))
        metric3.metric("Денежные остатки, RUB", _fmt_num(state.total_cash_value))
        metric4.metric("Нереализованный P/L, RUB", _fmt_num(state.total_pl))

        metric5, metric6, metric7, metric8 = st.columns(4)
        metric5.metric("Облигации, RUB", _fmt_num(state.total_bond_value))
        metric6.metric("Акции, RUB", _fmt_num(state.total_stock_value))
        metric7.metric("Прочие бумаги, RUB", _fmt_num(state.total_other_value))
        metric8.metric("Средневзвешенная YTM", _fmt_percent(_weighted_average(state.bond_portfolio, "ytm_pct", "currentValueRub")))

        metric9, metric10, metric11, metric12 = st.columns(4)
        metric9.metric("Средневзвешенная дюрация", _fmt_days(_weighted_average(state.bond_portfolio, "duration_days", "currentValueRub")))
        metric10.metric("Bond gap, б.п.", _fmt_num(_weighted_average(state.bond_portfolio, "yield_gap_bps", "currentValueRub")))
        metric11.metric("Недооценены по fair", f"{state.bond_portfolio.get('valuation_signal', pd.Series(dtype='object')).astype(str).eq('Недооценена').sum():,}")
        metric12.metric("Средний рейтинг облигаций", _weighted_rating_label(state.bond_portfolio))

        top_positions = (
            state.portfolio[["POSITION_NAME", "instrumentType", "currentValueRub", "portfolio_weight_pct", "unrealizedPL"]]
            .sort_values("currentValueRub", ascending=False)
            .head(10)
            .rename(
                columns={
                    "POSITION_NAME": "Позиция",
                    "instrumentType": "Тип",
                    "currentValueRub": "Стоимость, RUB",
                    "portfolio_weight_pct": "Вес, %",
                    "unrealizedPL": "P/L, RUB",
                }
            )
        )
        st.dataframe(top_positions, use_container_width=True, hide_index=True)

    with structure_tab:
        asset_mix = _build_asset_mix(
            state.total_bond_value,
            state.total_stock_value,
            state.total_other_value,
            state.total_cash_value,
            state.total_portfolio_value,
        )
        portfolio_diagnostics = _build_portfolio_diagnostics(
            portfolio=state.portfolio,
            bond_portfolio=state.bond_portfolio,
            total_portfolio_value=state.total_portfolio_value,
            total_cash_value=state.total_cash_value,
        )
        bucket_alloc = _group_weights(state.portfolio, "portfolio_bucket").rename(
            columns={"portfolio_bucket": "Корзина", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
        )
        rating_alloc = _group_weights(state.bond_portfolio, "rating").rename(
            columns={"rating": "Рейтинг", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
        )
        sector_alloc = _group_weights(state.stock_portfolio, "SECTOR_NAME").rename(
            columns={"SECTOR_NAME": "Сектор", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
        )

        eval_col1, eval_col2 = st.columns([1, 1.2])
        eval_col1.dataframe(asset_mix, use_container_width=True, hide_index=True)
        eval_col2.dataframe(portfolio_diagnostics, use_container_width=True, hide_index=True)

        alloc_col1, alloc_col2, alloc_col3 = st.columns(3)
        alloc_col1.dataframe(bucket_alloc, use_container_width=True, hide_index=True)
        alloc_col2.dataframe(rating_alloc, use_container_width=True, hide_index=True)
        alloc_col3.dataframe(sector_alloc, use_container_width=True, hide_index=True)

    with cash_tab:
        if state.cash_summary.empty:
            st.info("Денежных остатков в выбранных счетах нет.")
        else:
            st.dataframe(
                state.cash_summary.rename(columns={"currency": "Валюта", "currentValueRub": "Стоимость, RUB", "quantity": "Количество"}),
                use_container_width=True,
                hide_index=True,
            )


def _build_performance_chart_frame(series: pd.DataFrame, metrics: dict[str, str]) -> pd.DataFrame:
    if series.empty:
        return pd.DataFrame(columns=["date", "series", "value"])
    available_metrics = [column for column in metrics if column in series.columns]
    if not available_metrics:
        return pd.DataFrame(columns=["date", "series", "value"])
    frame = series[["date", *available_metrics]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame = frame.melt(id_vars="date", var_name="metric", value_name="value")
    frame["series"] = frame["metric"].map(metrics)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["series", "value"]).sort_values(["series", "date"]).reset_index(drop=True)
    return frame[["date", "series", "value"]]


def _render_interactive_performance_chart(
    chart_frame: pd.DataFrame,
    *,
    title: str,
    y_title: str,
    value_format: str,
) -> None:
    if chart_frame.empty:
        st.info(f"{title}: нет данных для построения графика.")
        return

    selection = alt.selection_point(fields=["series"], bind="legend")
    chart = (
        alt.Chart(chart_frame, title=title)
        .mark_line()
        .encode(
            x=alt.X("date:T", title="Дата"),
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color("series:N", title="Линия"),
            opacity=alt.condition(selection, alt.value(1.0), alt.value(0.14)),
            tooltip=[
                alt.Tooltip("date:T", title="Дата"),
                alt.Tooltip("series:N", title="Линия"),
                alt.Tooltip("value:Q", title=y_title, format=value_format),
            ],
        )
        .add_params(selection)
        .interactive()
        .properties(height=360)
    )
    st.altair_chart(chart, use_container_width=True)


def _normalize_date_range_value(value: Any, default_start: date, default_end: date) -> tuple[date, date]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        start_value, end_value = value
    else:
        start_value, end_value = value, default_end
    start_date = pd.Timestamp(start_value).date() if start_value else default_start
    end_date = pd.Timestamp(end_value).date() if end_value else default_end
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    return start_date, end_date


def _render_performance_tab(*, state: PortfolioPageState, imported_reports: dict[str, pd.DataFrame]) -> None:
    st.subheader("Доходность счета")
    st.caption(
        "Вкладка считает доходность самостоятельно: PDF используется только для открытий и закрытий позиций, "
        "а цены, купоны и дивиденды берутся из MOEX ISS."
    )
    st.caption("Легенду графиков можно нажимать, чтобы временно скрывать отдельные линии.")

    live_summary = build_live_account_value_summary(state.portfolio_raw)
    open_positions = imported_reports.get("open_positions", pd.DataFrame()).copy()
    closed_positions = imported_reports.get("closed_positions", pd.DataFrame()).copy()
    imported_accounts = (
        set(open_positions.get("account_id", pd.Series(dtype="object")).dropna().astype(str).tolist())
        | set(closed_positions.get("account_id", pd.Series(dtype="object")).dropna().astype(str).tolist())
    )
    account_options = [str(account) for account in state.accounts if str(account).strip()]
    if not account_options:
        st.info("В выбранном workspace нет счетов для расчета доходности.")
        return

    selected_account = st.selectbox(
        "Счёт для анализа доходности",
        options=account_options,
        key="bcs_performance_selected_account",
    )

    if selected_account not in imported_accounts:
        st.info(
            "По выбранному счету еще нет импортированных PDF-отчетов с открытыми/закрытыми позициями. "
            "Сначала загрузи PDF BCS для этого счета."
        )
        if not live_summary.empty:
            st.dataframe(
                live_summary.rename(
                    columns={
                        "account_id": "Счет",
                        "current_live_value_rub": "Текущий live value, RUB",
                        "live_positions_count": "Live позиций",
                        "live_cash_rows": "Строк cash",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        return

    result = build_account_performance_result(
        imported_reports,
        account_id=selected_account,
        end_date=date.today(),
        reference_loader=load_moex_security_reference,
        price_history_loader=load_moex_security_price_history,
        bondization_loader=load_bondization,
        dividends_loader=load_security_dividends,
        live_portfolio_raw=state.portfolio_raw,
    )

    if result.series.empty:
        st.warning(
            "Модель не смогла построить историческую кривую по выбранному счету. "
            "Проверь unresolved-инструменты и наличие истории MOEX."
        )
        if not result.unresolved_positions.empty:
            st.dataframe(
                result.unresolved_positions.rename(
                    columns={
                        "identifier": "Идентификатор",
                        "instrument_name": "Инструмент",
                        "reason": "Причина",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        return

    full_series = result.series.copy()
    full_series["date"] = pd.to_datetime(full_series["date"], errors="coerce")
    full_series = full_series.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    series_start = full_series["date"].iloc[0].date()
    series_end = full_series["date"].iloc[-1].date()

    selected_range = st.date_input(
        "Период графика",
        value=(series_start, series_end),
        min_value=series_start,
        max_value=series_end,
        key=f"bcs_performance_date_range_{selected_account}",
    )
    range_start, range_end = _normalize_date_range_value(selected_range, series_start, series_end)
    filtered_series = full_series[
        full_series["date"].dt.date.between(range_start, range_end)
    ].copy()
    if filtered_series.empty:
        st.info("В выбранном диапазоне нет данных.")
        return

    latest_row = full_series.iloc[-1]
    diagnostics = result.diagnostics
    payouts_total = (
        float(pd.to_numeric(result.payout_events.get("cashflow_rub"), errors="coerce").fillna(0.0).sum())
        if not result.payout_events.empty
        else 0.0
    )

    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("Модельная стоимость счета, RUB", _fmt_num(pd.to_numeric(latest_row.get("equity_rub"), errors="coerce")))
    metric_col2.metric("Доходность модели, %", _fmt_percent(pd.to_numeric(latest_row.get("return_pct"), errors="coerce")))
    metric_col3.metric("Вложенные средства, RUB", _fmt_num(pd.to_numeric(latest_row.get("cumulative_funding_rub"), errors="coerce")))
    metric_col4.metric("Рыночная стоимость бумаг, RUB", _fmt_num(pd.to_numeric(latest_row.get("market_value_rub"), errors="coerce")))
    metric_col5.metric("Кэш модели, RUB", _fmt_num(pd.to_numeric(latest_row.get("cash_rub"), errors="coerce")))

    metric_col6, metric_col7, metric_col8, metric_col9, metric_col10 = st.columns(5)
    metric_col6.metric("P/L модели, RUB", _fmt_num(pd.to_numeric(latest_row.get("pnl_rub"), errors="coerce")))
    metric_col7.metric("Купоны и дивиденды, RUB", _fmt_num(payouts_total))
    metric_col8.metric("Live value BCS, RUB", _fmt_num(pd.to_numeric(diagnostics.get("live_total_value_rub"), errors="coerce")))
    metric_col9.metric("Gap live vs модель, RUB", _fmt_num(pd.to_numeric(diagnostics.get("live_vs_modeled_gap_rub"), errors="coerce")))
    metric_col10.metric("Проблемных инструментов", f"{int(diagnostics.get('unresolved_positions', 0)):,}")

    st.caption(
        f"Модельный горизонт: {series_start.isoformat()} -> {series_end.isoformat()}. "
        f"На графиках сейчас показан диапазон {range_start.isoformat()} -> {range_end.isoformat()}."
    )

    rub_chart_frame = _build_performance_chart_frame(
        filtered_series,
        {
            "equity_rub": "Стоимость счета",
            "market_value_rub": "Рыночная стоимость бумаг",
            "cash_rub": "Кэш",
            "cumulative_funding_rub": "Вложенные средства",
            "pnl_rub": "P/L",
        },
    )
    pct_chart_frame = _build_performance_chart_frame(
        filtered_series,
        {
            "return_pct": "Доходность, %",
        },
    )

    _render_interactive_performance_chart(
        rub_chart_frame,
        title="Доходность счета в RUB",
        y_title="RUB",
        value_format=",.2f",
    )
    _render_interactive_performance_chart(
        pct_chart_frame,
        title="Доходность счета в процентах",
        y_title="%",
        value_format=".2f",
    )

    if not result.unresolved_positions.empty:
        st.warning("Часть бумаг не попала в модель полностью. Причины показаны ниже.")
        st.dataframe(
            result.unresolved_positions.rename(
                columns={
                    "identifier": "Идентификатор",
                    "instrument_name": "Инструмент",
                    "reason": "Причина",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    diagnostics_view = pd.DataFrame(
        [
            {"Параметр": "Live total value, RUB", "Значение": diagnostics.get("live_total_value_rub")},
            {"Параметр": "Live cash, RUB", "Значение": diagnostics.get("live_cash_rub")},
            {"Параметр": "Model equity, RUB", "Значение": diagnostics.get("modeled_equity_rub")},
            {"Параметр": "Model cash, RUB", "Значение": diagnostics.get("modeled_cash_rub")},
            {"Параметр": "Model market value, RUB", "Значение": diagnostics.get("modeled_market_value_rub")},
            {"Параметр": "Gap live vs model, RUB", "Значение": diagnostics.get("live_vs_modeled_gap_rub")},
            {"Параметр": "Resolved positions", "Значение": diagnostics.get("resolved_positions")},
            {"Параметр": "Unresolved positions", "Значение": diagnostics.get("unresolved_positions")},
        ]
    )
    st.dataframe(diagnostics_view, use_container_width=True, hide_index=True)

    with st.expander("События модели"):
        if result.trade_events.empty and result.payout_events.empty:
            st.info("В модели нет trade/payout событий.")
        else:
            trade_col, payout_col = st.columns(2)
            with trade_col:
                st.caption("Сделки из PDF")
                st.dataframe(
                    result.trade_events.rename(
                        columns={
                            "date": "Дата",
                            "identifier": "Идентификатор",
                            "secid": "SECID",
                            "instrument_name": "Инструмент",
                            "event_type": "Событие",
                            "cashflow_rub": "Денежный поток, RUB",
                            "quantity": "Количество",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            with payout_col:
                st.caption("Купоны и дивиденды из MOEX")
                st.dataframe(
                    result.payout_events.rename(
                        columns={
                            "date": "Дата",
                            "identifier": "Идентификатор",
                            "secid": "SECID",
                            "instrument_name": "Инструмент",
                            "event_type": "Событие",
                            "cashflow_rub": "Денежный поток, RUB",
                            "quantity": "Количество",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_taxes_tab(
    *,
    state: PortfolioPageState,
    imported_reports: dict[str, pd.DataFrame],
    bondization_fetcher: Any,
    dividends_fetcher: Any,
) -> None:
    st.subheader("Налоги")
    st.caption(
        "Вкладка показывает оценку по текущему налоговому контуру в RUB для резидента РФ. "
        "Это рабочий налоговый cockpit, а не финальное юридическое заключение."
    )

    account_options = [account for account in state.accounts if str(account).strip()]
    if not account_options:
        st.info("В выбранном workspace нет счетов для налоговой оценки.")
        return

    selected_account = st.selectbox(
        "Счёт для налоговой оценки",
        options=account_options,
        key="bcs_tax_selected_account",
    )

    inferred_regime, inference_note = infer_tax_regime_for_account(selected_account)
    selected_regime = st.selectbox(
        "Налоговый режим",
        options=TAX_REGIME_OPTIONS,
        index=TAX_REGIME_OPTIONS.index(inferred_regime),
        format_func=lambda value: TAX_REGIME_LABELS.get(value, str(value)),
        key="bcs_tax_regime",
    )
    if inference_note:
        st.info(inference_note)

    horizon_years = st.selectbox(
        "Горизонт налогового календаря текущих позиций",
        options=[1, 3, 5],
        index=1,
        format_func=lambda value: f"{value} год" if int(value) == 1 else f"{value} года" if int(value) < 5 else f"{value} лет",
        key="bcs_tax_horizon_years",
    )

    today_ts = pd.Timestamp(date.today())
    future_period_end = pd.Timestamp(date(date.today().year + int(horizon_years) - 1, 12, 31))
    account_bond_portfolio = _filter_account_portfolio(state.bond_portfolio, selected_account)
    account_stock_portfolio = _filter_account_portfolio(state.stock_portfolio, selected_account)
    future_payments = _build_tax_period_payments(
        bond_portfolio=account_bond_portfolio,
        stock_portfolio=account_stock_portfolio,
        bondization_fetcher=bondization_fetcher,
        dividends_fetcher=dividends_fetcher,
        period_start=today_ts,
        period_end=future_period_end,
    )
    closed_summary = build_closed_positions_tax_summary(imported_reports.get("closed_positions", pd.DataFrame()), account_id=selected_account)
    payment_years = extract_available_tax_years(future_payments, date.today())
    available_years = sorted({int(year) for year in payment_years if pd.notna(year)} | set(closed_summary.get("year", pd.Series(dtype="int64")).tolist()), reverse=True)
    if not available_years:
        available_years = [date.today().year]

    calendar_tab, annual_tab, legal_tab = st.tabs(["Календарь текущих позиций", "РФ год к году", "Правила"])

    with calendar_tab:
        rate_default = 13.0
        deduction_cap = 400_000.0 if selected_regime in {TAX_REGIME_IIS_OLD, TAX_REGIME_IIS_NEW} else 0.0
        calendar_col1, calendar_col2, calendar_col3, calendar_col4 = st.columns(4)
        tax_rate_pct = calendar_col1.number_input("Ставка для оценки, %", min_value=0.0, max_value=22.0, value=rate_default, step=1.0, key="bcs_tax_calendar_rate")
        withheld_tax_rub = calendar_col2.number_input("Уже удержано, RUB", min_value=0.0, value=0.0, step=1000.0, key="bcs_tax_calendar_withheld")
        manual_adjustment_rub = calendar_col3.number_input("Ручная корректировка базы, RUB", value=0.0, step=1000.0, key="bcs_tax_calendar_adjustment")
        manual_expenses_rub = calendar_col4.number_input("Ручные уменьшения базы, RUB", value=0.0, step=1000.0, key="bcs_tax_calendar_expenses")

        deduction_base_rub = 0.0
        deduction_rate_pct = 0.0
        if deduction_cap > 0:
            ded_col1, ded_col2 = st.columns(2)
            deduction_base_rub = ded_col1.number_input(
                "База вычета по взносам, RUB",
                min_value=0.0,
                max_value=deduction_cap,
                value=0.0,
                step=10_000.0,
                key="bcs_tax_calendar_deduction_base",
            )
            deduction_rate_pct = ded_col2.number_input(
                "Ставка возврата по вычету, %",
                min_value=0.0,
                max_value=22.0,
                value=13.0,
                step=1.0,
                key="bcs_tax_calendar_deduction_rate",
            )
        else:
            st.caption("Для обычного брокерского счета вычет по взносам не применяется.")

        metrics = _build_tax_metrics(
            payments=future_payments,
            manual_taxable_adjustment=manual_adjustment_rub,
            manual_deductible_expenses=manual_expenses_rub,
            withheld_tax_rub=withheld_tax_rub,
            tax_rate_pct=tax_rate_pct,
            deduction_base_rub=deduction_base_rub,
            deduction_base_cap_rub=deduction_cap,
            deduction_rate_pct=deduction_rate_pct,
        )

        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Налог до удержаний, RUB", _fmt_num(metrics["gross_tax_rub"]))
        metric_col2.metric("К доплате после удержаний, RUB", _fmt_num(metrics["tax_after_withholding_rub"]))
        metric_col3.metric("Потенциальный вычет, RUB", _fmt_num(metrics["expected_deduction_rub"]))
        metric_col4.metric("Резерв после вычета, RUB", _fmt_num(metrics["reserve_after_deduction_rub"]))

        if int(metrics["excluded_non_rub_taxable_events"]) > 0:
            st.warning(
                f"Из оценки исключено {int(metrics['excluded_non_rub_taxable_events'])} taxable event(s) не в RUB."
            )

        if future_payments.empty:
            st.info("По текущим позициям выбранного счета в заданном горизонте не найдено будущих купонов, дивидендов или погашений.")
        else:
            st.dataframe(_build_tax_summary_frame(metrics), use_container_width=True, hide_index=True)
            calendar_col1, calendar_col2 = st.columns(2)
            calendar_col1.dataframe(_build_tax_event_mix(future_payments), use_container_width=True, hide_index=True)
            calendar_col2.dataframe(_build_payment_calendar(future_payments), use_container_width=True, hide_index=True)
            st.dataframe(
                future_payments.rename(
                    columns={
                        "event_date": "Дата",
                        "SECID": "Тикер",
                        "POSITION_NAME": "Бумага",
                        "instrumentType": "Тип",
                        "event_type": "Событие",
                        "tax_category": "Категория",
                        "quantity": "Количество",
                        "per_unit_cashflow": "На 1 шт.",
                        "total_cashflow": "Сумма",
                        "cashflow_rub": "Сумма, RUB",
                        "currency": "Валюта",
                        "source": "Источник",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    with annual_tab:
        default_input_frame = build_tax_law_input_frame(
            future_payments,
            available_years,
            closed_positions=imported_reports.get("closed_positions", pd.DataFrame()),
            account_id=selected_account,
        )
        default_input_frame = apply_tax_regime_defaults(default_input_frame, selected_regime)
        state_key = f"bcs_tax_law_input_state::{selected_account}::{selected_regime}"
        merged_input_frame = merge_tax_law_input_frames(st.session_state.get(state_key, pd.DataFrame()), default_input_frame)
        merged_input_frame = apply_tax_regime_defaults(merged_input_frame, selected_regime)

        if closed_summary.empty:
            st.warning(
                "По выбранному счету не найдено закрытых сделок в импортированных BCS PDF. "
                "Поле `Финрезультат ОРЦБ, RUB` остается полностью ручным."
            )
        else:
            st.caption("Автоподстановка по закрытым сделкам из BCS PDF history:")
            st.dataframe(
                closed_summary.rename(
                    columns={
                        "year": "Год",
                        "closed_positions_count": "Закрытых сделок",
                        "securities_fin_result_rub": "Финрезультат ОРЦБ, RUB",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        if future_payments.empty:
            st.caption(
                "Автоматические купоны/дивиденды по годам сейчас пустые, потому что по текущим позициям не найден будущий налоговый календарь в выбранном горизонте."
            )

        editor = st.data_editor(
            merged_input_frame,
            key=f"bcs_tax_law_editor::{selected_account}::{selected_regime}",
            use_container_width=True,
            hide_index=True,
            disabled=["year", "auto_dividends_rub", "auto_bond_coupons_rub", "auto_bond_principal_rub"],
            column_config={
                "year": "Год",
                "auto_dividends_rub": st.column_config.NumberColumn("Авто дивиденды, RUB", format="%.2f"),
                "auto_bond_coupons_rub": st.column_config.NumberColumn("Авто купоны, RUB", format="%.2f"),
                "auto_bond_principal_rub": st.column_config.NumberColumn("Авто погашения/аморт., RUB", format="%.2f"),
                "dividend_adjustment_rub": st.column_config.NumberColumn("Коррект. дивиденды, RUB", format="%.2f"),
                "coupon_adjustment_rub": st.column_config.NumberColumn("Коррект. купоны, RUB", format="%.2f"),
                "securities_fin_result_rub": st.column_config.NumberColumn("Финрезультат ОРЦБ, RUB", format="%.2f"),
                "securities_base_reductions_rub": st.column_config.NumberColumn("Уменьшения базы ОРЦБ, RUB", format="%.2f"),
                "loss_carryforward_used_rub": st.column_config.NumberColumn("Использован перенос убытка, RUB", format="%.2f"),
                "withheld_dividend_tax_rub": st.column_config.NumberColumn("Удержано с дивидендов, RUB", format="%.2f"),
                "withheld_coupon_tax_rub": st.column_config.NumberColumn("Удержано с купонов, RUB", format="%.2f"),
                "withheld_securities_tax_rub": st.column_config.NumberColumn("Удержано с ОРЦБ, RUB", format="%.2f"),
                "contribution_deduction_base_rub": st.column_config.NumberColumn("База вычета по взносам, RUB", format="%.2f"),
            },
        )
        editor = apply_tax_regime_defaults(pd.DataFrame(editor), selected_regime)
        st.session_state[state_key] = editor.copy()

        deduction_refund_rate_pct = st.number_input(
            "Ставка возврата по вычету для годовой оценки, %",
            min_value=0.0,
            max_value=22.0,
            value=13.0,
            step=1.0,
            key=f"bcs_tax_deduction_rate::{selected_account}::{selected_regime}",
        )
        st.caption(
            "Ставка возврата по вычету зависит от фактически уплаченного НДФЛ по доходам пользователя. "
            "По умолчанию используется 13%."
        )

        annual_summary = build_russian_tax_year_summary(editor, deduction_refund_rate_pct=deduction_refund_rate_pct)
        if annual_summary.empty:
            st.info("Годовая налоговая сводка пока пуста.")
        else:
            total_row = annual_summary[annual_summary["Год"].astype(str).eq("Итого")]
            if total_row.empty:
                headline = annual_summary.iloc[0]
            else:
                headline = total_row.iloc[0]
            annual_metric_col1, annual_metric_col2, annual_metric_col3, annual_metric_col4 = st.columns(4)
            annual_metric_col1.metric("Налог всего, RUB", _fmt_num(pd.to_numeric(headline.get("Налог дивиденды, RUB"), errors="coerce") + pd.to_numeric(headline.get("Налог купоны, RUB"), errors="coerce") + pd.to_numeric(headline.get("Налог ОРЦБ, RUB"), errors="coerce")))
            annual_metric_col2.metric("Удержано всего, RUB", _fmt_num(pd.to_numeric(headline.get("Удержано всего, RUB"), errors="coerce")))
            annual_metric_col3.metric("К доплате после удержаний, RUB", _fmt_num(pd.to_numeric(headline.get("К доплате после удержаний, RUB"), errors="coerce")))
            annual_metric_col4.metric("Потенц. вычет по взносам, RUB", _fmt_num(pd.to_numeric(headline.get("Потенц. вычет по взносам, RUB"), errors="coerce")))
            st.dataframe(annual_summary, use_container_width=True, hide_index=True)

    with legal_tab:
        st.warning(
            "Этот контур не заменяет 3-НДФЛ, годовой отчет брокера и юридическую консультацию. "
            "Особенно осторожно трактуйте ИИС-2024+ и случаи с не-RUB доходами."
        )
        for note in TAX_LEGAL_NOTES:
            st.markdown(
                f"- **{note['topic']}**. Действует: `{note['effective_from']}`. {note['summary']} "
                f"[Источник ФНС]({note['source_url']})"
            )


def _render_analytics_tab(
    *,
    state: PortfolioPageState,
    dcf_signature: tuple[str, ...],
    existing_dcf_results: pd.DataFrame,
    existing_dcf_meta: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dcf_results = existing_dcf_results.copy()
    dcf_meta = dict(existing_dcf_meta)

    map_tab, offer_decision_tab, dcf_tab = st.tabs(["Карта рынка", "Держать / продавать", "DCF"])

    with map_tab:
        map_mode = st.radio(
            "Режим карты",
            options=["Портфель", "Облигации MOEX", "Акции MOEX"],
            horizontal=True,
            key="bcs_market_map_mode",
        )
        if map_mode == "Портфель":
            st.caption(
                "Размер плитки = стоимость позиции в портфеле. Сначала карта делится на Облигации / Акции / Прочее, внутри них позиции объединяются по категориям. "
                "Цвет = текущий P/L позиции."
            )
            _render_market_map_tiles(_build_portfolio_market_map(state.portfolio))
        elif map_mode == "Облигации MOEX":
            st.caption("Размер плитки = оборот MOEX. Группы = категории облигаций. Цвет = fair-сигнал по mispricing.")
            _render_market_map_tiles(_build_bond_market_map(state.bond_universe))
        else:
            st.caption("Размер плитки = оборот MOEX. Группы = секторы акций. Цвет = изменение цены за день.")
            _render_market_map_tiles(_build_share_market_map(state.share_universe))

    with offer_decision_tab:
        st.caption(
            "MOEX часто показывает доходность к ближайшей put-оферте. Здесь добавлен практический сценарий для БКС: "
            "оферта считается с фиксированной комиссией, а рядом показывается clean-цена продажи за день до оферты, "
            "при которой продажа не хуже оферты после комиссии."
        )
        offer_fee_rub = st.number_input(
            "Комиссия БКС за вызов оферты, RUB",
            min_value=0.0,
            value=1000.0,
            step=100.0,
            key="bcs_offer_fee_rub",
        )
        offer_decisions = _build_offer_decision_view(
            state.bond_portfolio,
            offer_fee_rub=float(offer_fee_rub),
            bondization_fetcher=_make_preloaded_bondization_fetcher(state.bondization_payloads),
        )
        if offer_decisions.empty:
            st.info("В текущем портфеле нет облигаций с будущей put-офертой, для которых удалось собрать decision-метрики.")
        else:
            sell_mask = offer_decisions["Решение"].eq("Продавать до оферты")
            hold_mask = offer_decisions["Решение"].eq("Держать до оферты")
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Позиций с put-офертой", f"{len(offer_decisions):,}")
            metric_col2.metric("Скорее продавать", f"{int(sell_mask.sum()):,}")
            metric_col3.metric("Можно держать", f"{int(hold_mask.sum()):,}")
            st.dataframe(_prepare_display_frame(offer_decisions), use_container_width=True, hide_index=True)

    with dcf_tab:
        dcf_target = state.bond_portfolio.dropna(subset=["BOARDID"]).drop_duplicates(subset=["SECID", "BOARDID"]).copy()
        run_dcf_clicked = st.button("Запустить DCF по портфелю", disabled=dcf_target.empty, key="bcs_run_dcf")

        if run_dcf_clicked and not dcf_target.empty:
            progress_text = st.empty()
            progress_bar = st.progress(0)

            def _update_dcf_progress(current: int, total: int, secid: str) -> None:
                ratio = 0.0 if total <= 0 else float(current / total)
                progress_bar.progress(ratio)
                progress_text.caption(f"DCF портфеля: обработано {current:,} из {total:,} бумаг ({secid})")

            try:
                zcyc = load_zcyc_snapshot()
                dcf_results, dcf_meta = run_dcf_valuation(
                    universe_df=state.bond_universe,
                    target_df=dcf_target,
                    zcyc_df=zcyc,
                    bondization_fetcher=_make_preloaded_bondization_fetcher(state.bondization_payloads),
                    use_detailed_cashflows=True,
                    recovery_rate=0.4,
                    gap_threshold_pct=float(DCF_DEFAULT_GAP_THRESHOLD_PCT),
                    progress_callback=_update_dcf_progress,
                )
                st.session_state["portfolio_dcf_signature"] = dcf_signature
                st.session_state["portfolio_dcf_results"] = dcf_results.copy()
                st.session_state["portfolio_dcf_meta"] = dict(dcf_meta)
                _apply_dcf_results_to_state(state, dcf_results)
            except IssApiError as err:
                st.warning(f"Не удалось получить данные для DCF: {err}")
            except Exception as err:  # noqa: BLE001
                st.warning(f"Ошибка расчета DCF по портфелю: {err}")
            finally:
                progress_bar.empty()
                progress_text.empty()

        if dcf_results.empty:
            st.info("DCF еще не запускался для текущего набора облигаций.")
            return dcf_results, dcf_meta

        dcf_metric_col1, dcf_metric_col2, dcf_metric_col3 = st.columns(3)
        dcf_metric_col1.metric("DCF рассчитан", f"{int(dcf_meta.get('processed_count', len(dcf_results))):,}")
        dcf_metric_col2.metric("Недооценены по DCF", f"{state.bond_portfolio.get('dcf_signal', pd.Series(dtype='object')).astype(str).eq('Недооценена (DCF)').sum():,}")
        dcf_metric_col3.metric("Средневзвешенный DCF gap", _fmt_num(_weighted_average(state.bond_portfolio, "dcf_gap_pct", "currentValueRub")))
        st.caption(
            f"DCF портфеля: кривая {dcf_meta.get('curve_source', 'n/a')}, "
            f"дата {dcf_meta.get('curve_trade_date', 'n/a')}, "
            f"потоков {dcf_meta.get('parallel_workers', 1)}."
        )

    return dcf_results, dcf_meta


def _render_portfolio_tab(
    *,
    state: PortfolioPageState,
    upcoming_payments: pd.DataFrame,
    dcf_meta: dict[str, Any],
) -> None:
    positions_tab, payments_tab, offers_tab, export_tab = st.tabs(["Позиции", "Выплаты", "Оферты", "Экспорт"])

    with positions_tab:
        available_columns = [key for key in DISPLAY_COLUMNS if key in state.portfolio.columns]
        default_columns = [col for col in DEFAULT_DISPLAY_COLUMNS if col in state.portfolio.columns]
        selected_columns = st.multiselect(
            "Столбцы",
            options=available_columns,
            default=default_columns,
            format_func=lambda key: DISPLAY_COLUMNS.get(key, key),
            key="bcs_position_columns",
        )
        if not selected_columns:
            st.warning("Выберите хотя бы один столбец.")
        else:
            view = _prepare_display_frame(state.portfolio[selected_columns].copy()).rename(columns=DISPLAY_COLUMNS)
            st.dataframe(view, use_container_width=True, hide_index=True)
        _render_unified_profile_viewer(state.portfolio)

    with payments_tab:
        st.caption(
            "Для облигаций показываются купоны, амортизация и погашение. Для акций MOEX в публичном ISS дает дату закрытия реестра, если дивиденд уже объявлен."
        )
        if upcoming_payments.empty:
            st.info("На выбранном горизонте MOEX не вернул будущих выплат по текущим позициям.")
        else:
            pay_col1, pay_col2 = st.columns([2, 1])
            pay_col1.dataframe(
                upcoming_payments.rename(
                    columns={
                        "event_date": "Дата",
                        "SECID": "Тикер",
                        "POSITION_NAME": "Название",
                        "instrumentType": "Тип",
                        "event_type": "Событие",
                        "quantity": "Количество",
                        "per_unit_cashflow": "На 1 бумагу",
                        "total_cashflow": "Сумма",
                        "currency": "Валюта",
                        "source": "Источник",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            pay_col2.dataframe(_build_payment_calendar(upcoming_payments), use_container_width=True, hide_index=True)

    with offers_tab:
        st.caption(
            "Список строится по ближайшей из дат `OFFERDATE`, `PUTOPTIONDATE`, `CALLOPTIONDATE`, `BUYBACKDATE` из MOEX ISS. "
            "По умолчанию показываются только будущие оферты/опционы по текущим позициям."
        )
        only_future_offers = st.checkbox("Показывать только будущие оферты", value=True, key="bcs_only_future_offers")
        offer_bonds = _build_offer_bonds_view(state.bond_portfolio, only_future=only_future_offers)
        if offer_bonds.empty:
            if only_future_offers:
                st.info("В текущем портфеле нет облигаций с будущей офертой по данным MOEX.")
            else:
                st.info("В текущем портфеле нет облигаций с офертой по данным MOEX.")
        else:
            nearest_offer = pd.to_datetime(offer_bonds["OFFERDATE"], errors="coerce").min()
            offer_col1, offer_col2, offer_col3 = st.columns(3)
            offer_col1.metric("Бумаг с офертой", f"{len(offer_bonds):,}")
            offer_col2.metric("Стоимость, RUB", _fmt_num(_numeric_sum(offer_bonds.get("currentValueRub"))))
            offer_col3.metric("Ближайшая оферта", nearest_offer.strftime("%Y-%m-%d") if pd.notna(nearest_offer) else "n/a")
            st.dataframe(_prepare_display_frame(offer_bonds).rename(columns=DISPLAY_COLUMNS), use_container_width=True, hide_index=True)

    with export_tab:
        asset_mix = _build_asset_mix(
            state.total_bond_value,
            state.total_stock_value,
            state.total_other_value,
            state.total_cash_value,
            state.total_portfolio_value,
        )
        diagnostics = _build_portfolio_diagnostics(
            portfolio=state.portfolio,
            bond_portfolio=state.bond_portfolio,
            total_portfolio_value=state.total_portfolio_value,
            total_cash_value=state.total_cash_value,
        )
        selected_columns = st.session_state.get("bcs_position_columns", [col for col in DEFAULT_DISPLAY_COLUMNS if col in state.portfolio.columns])
        selected_columns = [column for column in selected_columns if column in state.portfolio.columns]
        if not selected_columns:
            selected_columns = [column for column in DEFAULT_DISPLAY_COLUMNS if column in state.portfolio.columns]

        view = _prepare_display_frame(state.portfolio[selected_columns].copy()).rename(columns=DISPLAY_COLUMNS)
        agent_export = _build_agent_export(
            portfolio=state.portfolio,
            upcoming_payments=upcoming_payments,
            cash_summary=state.cash_summary,
            asset_mix=asset_mix,
            diagnostics=diagnostics,
            accounts=state.accounts,
            dcf_meta=dcf_meta,
        )
        csv_text = view.to_csv(index=False)
        agent_csv_text = agent_export.to_csv(index=False)
        export_col1, export_col2 = st.columns(2)
        export_col1.download_button(
            label="Скачать позиции CSV",
            data=csv_text.encode("utf-8-sig"),
            file_name=f"bcs_portfolio_{date.today().isoformat()}.csv",
            mime="text/csv",
        )
        export_col2.download_button(
            label="Скачать CSV для ИИ",
            data=agent_csv_text.encode("utf-8-sig"),
            file_name=f"bcs_portfolio_agent_{date.today().isoformat()}.csv",
            mime="text/csv",
            help="Единый CSV с секциями summary, positions, payments, cash, asset_mix, diagnostics и dcf_meta.",
        )


def _render_tools_tab(
    *,
    state: PortfolioPageState,
    upcoming_payments: pd.DataFrame,
    dcf_meta: dict[str, Any],
) -> None:
    _render_instrument_registry_tools(state)
    st.divider()
    st.subheader("Codex CLI")
    auth_required = bool(st.session_state.get("portfolio_codex_auth_required", False))
    codex_status = load_codex_cli_status_cached()
    if not codex_status.get("available"):
        st.warning(codex_status.get("status_text", "Codex CLI не найден."))
        return

    auth_text = codex_status.get("auth_mode") or ("не авторизован" if not codex_status.get("authenticated") else "ok")
    status_col1, status_col2 = st.columns([4, 1])
    status_col1.caption(
        f"Codex CLI: {codex_status.get('version') or 'n/a'} | "
        f"авторизация: {auth_text} | "
        f"binary: {codex_status.get('binary_path') or 'n/a'}"
    )
    if status_col2.button("Обновить статус", key="refresh_codex_cli_status"):
        load_codex_cli_status_cached.clear()
        st.rerun()

    if not codex_status.get("authenticated") or auth_required:
        with st.expander("Авторизация Codex CLI", expanded=True):
            st.caption("Официальный сценарий: `codex login --device-auth` в терминале.")
            if auth_required:
                st.warning("Перед отправкой CSV нужна авторизация Codex CLI.")
            st.code("codex login --device-auth", language="bash")
            st.caption("Для non-interactive `codex exec` можно передать `CODEX_API_KEY` только на текущий запуск.")

    run_api_key = st.text_input(
        "CODEX_API_KEY (опционально, только для текущего анализа)",
        type="password",
        key="portfolio_codex_run_api_key",
    )
    extra_prompt = st.text_area(
        "Дополнительные инструкции для Codex CLI",
        value="Сфокусируйся на рисках, концентрации, облигационной части, DCF/mispricing и ближайших выплатах.",
        height=110,
        key="portfolio_codex_extra_prompt",
    )
    model_name = st.text_input(
        "Модель Codex CLI (опционально)",
        value="",
        placeholder="Например: gpt-5.4",
        key="portfolio_codex_model",
    )

    asset_mix = _build_asset_mix(
        state.total_bond_value,
        state.total_stock_value,
        state.total_other_value,
        state.total_cash_value,
        state.total_portfolio_value,
    )
    diagnostics = _build_portfolio_diagnostics(
        portfolio=state.portfolio,
        bond_portfolio=state.bond_portfolio,
        total_portfolio_value=state.total_portfolio_value,
        total_cash_value=state.total_cash_value,
    )
    agent_export = _build_agent_export(
        portfolio=state.portfolio,
        upcoming_payments=upcoming_payments,
        cash_summary=state.cash_summary,
        asset_mix=asset_mix,
        diagnostics=diagnostics,
        accounts=state.accounts,
        dcf_meta=dcf_meta,
    )
    agent_csv_text = agent_export.to_csv(index=False)

    if st.button("Проанализировать CSV через Codex CLI", disabled=not codex_status.get("available"), key="bcs_run_codex"):
        try:
            live_status = get_codex_cli_status()
            load_codex_cli_status_cached.clear()
            has_run_api_key = bool(str(run_api_key or "").strip())
            if not live_status.available:
                st.session_state["portfolio_codex_auth_required"] = False
                st.warning(live_status.status_text or "Codex CLI не найден.")
                st.rerun()
            if not live_status.authenticated and not has_run_api_key:
                st.session_state["portfolio_codex_auth_required"] = True
                st.warning("Codex CLI не авторизован. Выполните `codex login --device-auth` или укажите CODEX_API_KEY.")
                st.rerun()
            st.session_state["portfolio_codex_auth_required"] = False
            with st.spinner("Codex CLI анализирует CSV-отчет портфеля..."):
                result = run_codex_financial_analysis(
                    csv_text=agent_csv_text,
                    workdir=ROOT_DIR,
                    account_ref=state.account_label or f"{len(state.accounts)} accounts",
                    extra_instructions=extra_prompt,
                    model=model_name or None,
                    api_key=run_api_key or None,
                    timeout_sec=300,
                )
        except CodexCliError as err:
            if "не авторизован" in str(err).lower():
                st.session_state["portfolio_codex_auth_required"] = True
                load_codex_cli_status_cached.clear()
            st.error(str(err))
        else:
            st.session_state["portfolio_codex_analysis_text"] = result.analysis_text
            st.session_state["portfolio_codex_analysis_meta"] = {
                "csv_path": str(result.csv_path),
                "analysis_path": str(result.analysis_path),
                "run_dir": str(result.run_dir),
                "duration_sec": result.duration_sec,
            }

    analysis_text = st.session_state.get("portfolio_codex_analysis_text", "")
    analysis_meta = st.session_state.get("portfolio_codex_analysis_meta", {})
    if analysis_text:
        meta_col1, meta_col2, meta_col3 = st.columns(3)
        meta_col1.metric("Длительность анализа, сек", f"{float(analysis_meta.get('duration_sec', 0.0)):.1f}")
        meta_col2.caption(f"CSV: `{analysis_meta.get('csv_path', 'n/a')}`")
        meta_col3.caption(f"Ответ: `{analysis_meta.get('analysis_path', 'n/a')}`")
        st.markdown(analysis_text)
        st.download_button(
            label="Скачать анализ Codex",
            data=analysis_text.encode("utf-8-sig"),
            file_name=f"codex_portfolio_analysis_{date.today().isoformat()}.md",
            mime="text/markdown",
        )


def _render_instrument_registry_tools(state: PortfolioPageState) -> None:
    st.subheader("Реестр бумаг")
    registry = state.instrument_registry.copy()
    if registry.empty:
        st.info("Instrument registry пока пуст.")
        return

    status_series = registry.get("ARCHIVE_STATUS", pd.Series(index=registry.index, dtype="object")).fillna("unknown").astype(str)
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Всего бумаг", f"{len(registry):,}")
    metric_col2.metric("Active", f"{int(status_series.eq('active').sum()):,}")
    metric_col3.metric("Redeemed/Delisted", f"{int(status_series.isin({'redeemed', 'delisted'}).sum()):,}")
    metric_col4.metric("Archived/Unknown", f"{int(status_series.isin({'archived', 'unknown'}).sum()):,}")

    non_active = registry[status_series.ne("active")].copy()
    if non_active.empty:
        st.caption("Все бумаги в текущем registry сейчас имеют статус `active`.")
    else:
        view_columns = [
            column
            for column in [
                "REGISTRY_IDENTIFIER",
                "LAST_KNOWN_NAME",
                "INSTRUMENT_TYPE",
                "ARCHIVE_STATUS",
                "ARCHIVE_STATUS_SOURCE",
                "ARCHIVE_STATUS_NOTE",
                "LAST_PDF_PERIOD_END",
                "LIVE_ACCOUNTS",
                "PDF_ACCOUNTS",
            ]
            if column in non_active.columns
        ]
        st.dataframe(non_active[view_columns], use_container_width=True, hide_index=True)

    st.download_button(
        label="Скачать instrument registry CSV",
        data=registry.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"instrument_registry_{date.today().isoformat()}.csv",
        mime="text/csv",
    )


def _render_add_bcs_profile_form() -> None:
    with st.form("bcs_add_profile_form", clear_on_submit=False):
        profile_name = st.text_input(
            "Название подключения",
            value="",
            placeholder="Например: ИИС БКС или Брокерский счет БКС",
        )
        token_kind = st.selectbox("Тип токена", options=["refresh", "access"], index=0)
        client_id = st.text_input("client_id", value="trade-api-read")
        token = st.text_input("API ключ / token", type="password")
        set_default = st.checkbox("Сделать подключение основным", value=False)
        submitted = st.form_submit_button("Сохранить")

    if not submitted:
        return

    try:
        profile_id = save_bcs_credentials(
            BcsCredentials(token=token.strip(), kind=token_kind, client_id=client_id.strip() or "trade-api-read"),
            profile_name=profile_name.strip() or None,
            set_default=set_default,
        )
    except CredentialStoreError as err:
        st.error(str(err))
        return

    load_bcs_portfolio_snapshot.clear()
    load_bcs_stock_metadata.clear()
    st.session_state["bcs_show_add_profile_dialog"] = False
    st.session_state["bcs_flash_message"] = f"Профиль `{profile_id}` сохранен в keyring."
    st.rerun()


if BCS_DIALOG_API is not None:
    @BCS_DIALOG_API("Добавить BCS API ключ")
    def _render_add_bcs_profile_dialog() -> None:
        _render_add_bcs_profile_form()
else:
    def _render_add_bcs_profile_dialog() -> None:
        _render_add_bcs_profile_form()


def _prepare_smartlab_cache(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["SECID", "RATING", "RATING_SOURCE"])
    if "SECID" not in df.columns:
        return pd.DataFrame(columns=["SECID", "RATING", "RATING_SOURCE"])

    data = df.copy()
    data["SECID"] = data["SECID"].astype(str).str.strip()
    data = data[data["SECID"] != ""]

    if "RATING" not in data.columns:
        data["RATING"] = pd.NA
    data["RATING"] = data["RATING"].fillna("").astype(str).str.strip()
    data = data[data["RATING"].ne("") & data["RATING"].ne("-")]

    if "RATING_SOURCE" not in data.columns:
        data["RATING_SOURCE"] = "SMARTLAB_SCRAPE"
    if "SMARTLAB_SECTION" not in data.columns:
        data["SMARTLAB_SECTION"] = pd.NA
    if "SMARTLAB_URL" not in data.columns:
        data["SMARTLAB_URL"] = pd.NA
    if "SMARTLAB_FETCHED_AT_UTC" not in data.columns:
        data["SMARTLAB_FETCHED_AT_UTC"] = pd.NA

    keep_cols = ["SECID", "RATING", "RATING_SOURCE", "SMARTLAB_SECTION", "SMARTLAB_URL", "SMARTLAB_FETCHED_AT_UTC"]
    return data[keep_cols].drop_duplicates(subset=["SECID"], keep="first")


def _prepare_share_universe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    data = df.copy()
    numeric_columns = [
        "LAST",
        "WAPRICE",
        "PREVPRICE",
        "MARKETPRICE",
        "MARKETPRICE2",
        "VALTODAY",
        "VALUE",
        "NUMTRADES",
        "LISTLEVEL",
        "LASTCHANGEPRCNT",
        "WAPTOPREVWAPRICEPRCNT",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["moex_price"] = _first_not_null(data, ["LAST", "MARKETPRICE", "MARKETPRICE2", "WAPRICE", "PREVPRICE"])
    data["price_change_pct"] = _first_not_null(data, ["LASTCHANGEPRCNT", "WAPTOPREVWAPRICEPRCNT"])
    data["turnover_rub"] = _first_not_null(data, ["VALTODAY", "VALUE"])
    data["instrumentType"] = "STOCK"
    data["currency"] = data.get("CURRENCYID", pd.Series(index=data.index, dtype="object")).apply(_currency_label)
    data["SECTOR_NAME"] = pd.NA
    return data


def _ensure_bond_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "rating" not in data.columns:
        data["rating"] = pd.NA
    if "rating_raw" not in data.columns:
        data["rating_raw"] = pd.NA
    if "rating_score" not in data.columns:
        data["rating_score"] = pd.Series(float("nan"), index=data.index, dtype="float64")
    if "RATING_SOURCE" not in data.columns:
        data["RATING_SOURCE"] = pd.NA
    if "SMARTLAB_SECTION" not in data.columns:
        data["SMARTLAB_SECTION"] = pd.NA
    if "SMARTLAB_URL" not in data.columns:
        data["SMARTLAB_URL"] = pd.NA
    if "SMARTLAB_FETCHED_AT_UTC" not in data.columns:
        data["SMARTLAB_FETCHED_AT_UTC"] = pd.NA
    return data


def _bond_detail_fallback_mask(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype="bool")

    data = _ensure_bond_metadata_columns(df)
    rating_text = data["rating"].fillna("").astype(str).str.strip()
    rating_raw_text = data["rating_raw"].fillna("").astype(str).str.strip()
    rating_source_text = data["RATING_SOURCE"].fillna("").astype(str).str.strip()
    section_text = data["SMARTLAB_SECTION"].fillna("").astype(str).str.strip()

    missing_mask = rating_text.eq("") | rating_text.str.lower().eq("nan")
    placeholder_nr_mask = rating_text.str.upper().eq("NR") & rating_raw_text.eq("") & rating_source_text.eq("")
    missing_section_mask = section_text.eq("") | section_text.str.lower().isin({"nan", "n/a"})
    return missing_mask | placeholder_nr_mask | missing_section_mask


def _fetch_missing_smartlab_details_for_bonds(df: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    details_by_secid: dict[str, dict[str, Any]] = {}
    status_by_secid: dict[str, str] = {}
    if df.empty or "SECID" not in df.columns:
        return details_by_secid, status_by_secid

    fallback_mask = _bond_detail_fallback_mask(df)
    if fallback_mask.empty or not fallback_mask.any():
        return details_by_secid, status_by_secid

    secids = df.loc[fallback_mask, "SECID"].dropna().astype(str).str.strip()
    for secid in sorted({value for value in secids.tolist() if value}):
        try:
            details = load_smartlab_bond_details(secid)
        except SmartlabFetchError as err:
            status_by_secid[secid] = f"error: {err}"
            continue
        except Exception as err:  # noqa: BLE001
            status_by_secid[secid] = f"error: {err}"
            continue

        details_by_secid[secid] = details
        status_by_secid[secid] = "loaded" if details else "empty"
    return details_by_secid, status_by_secid


def _fill_missing_bond_ratings_from_smartlab_details(
    df: pd.DataFrame,
    *,
    preloaded_details: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    data = _ensure_bond_metadata_columns(df)

    rating_text = data["rating"].fillna("").astype(str).str.strip()
    rating_raw_text = data["rating_raw"].fillna("").astype(str).str.strip()
    rating_source_text = data["RATING_SOURCE"].fillna("").astype(str).str.strip()
    section_text = data["SMARTLAB_SECTION"].fillna("").astype(str).str.strip()

    missing_mask = rating_text.eq("") | rating_text.str.lower().eq("nan")
    placeholder_nr_mask = rating_text.str.upper().eq("NR") & rating_raw_text.eq("") & rating_source_text.eq("")
    missing_section_mask = section_text.eq("") | section_text.str.lower().isin({"nan", "n/a"})
    details_by_secid = dict(preloaded_details or {})

    if not details_by_secid:
        fallback_mask = missing_mask | placeholder_nr_mask | missing_section_mask
        if not fallback_mask.any():
            return data

        for secid in data.loc[fallback_mask, "SECID"].dropna().astype(str).str.strip().unique().tolist():
            if not secid:
                continue
            try:
                details_by_secid[secid] = load_smartlab_bond_details(secid)
            except SmartlabFetchError:
                continue
            except Exception:  # noqa: BLE001
                continue

    if not details_by_secid:
        return data

    for secid, details in details_by_secid.items():
        if not details:
            continue
        rating_raw = str(details.get("SMARTLAB_RATING", "") or "").strip()
        rating = normalize_rating(rating_raw)
        secid_mask = data["SECID"].astype(str).eq(secid)
        rating_target_mask = secid_mask & (missing_mask | placeholder_nr_mask)
        if rating_raw and rating_raw not in {"-", "—"} and rating and rating_target_mask.any():
            data.loc[rating_target_mask, "rating_raw"] = rating_raw
            data.loc[rating_target_mask, "rating"] = rating
            data.loc[rating_target_mask, "rating_score"] = pd.to_numeric(
                pd.Series([RATING_TO_SCORE.get(rating)] * int(rating_target_mask.sum())),
                errors="coerce",
            ).values
            data.loc[rating_target_mask, "RATING_SOURCE"] = "SMARTLAB_DETAIL"

        section_value = str(details.get("SMARTLAB_SECTION", "") or "").strip()
        section_target_mask = secid_mask & missing_section_mask
        if section_value and section_target_mask.any():
            data.loc[section_target_mask, "SMARTLAB_SECTION"] = section_value

        details_target_mask = secid_mask & ((rating_target_mask) | (section_target_mask))
        if details_target_mask.any():
            data.loc[details_target_mask, "SMARTLAB_URL"] = details.get("SMARTLAB_DETAIL_URL")
            data.loc[details_target_mask, "SMARTLAB_FETCHED_AT_UTC"] = details.get("SMARTLAB_FETCHED_AT_UTC")

    return data


def _empty_bondization_payload() -> dict[str, pd.DataFrame]:
    return {"offers": pd.DataFrame(), "coupons": pd.DataFrame(), "amortizations": pd.DataFrame()}


def _clone_bondization_payload(payload: dict[str, pd.DataFrame] | None) -> dict[str, pd.DataFrame]:
    safe_payload = payload or {}
    return {
        "offers": safe_payload.get("offers", pd.DataFrame()).copy(),
        "coupons": safe_payload.get("coupons", pd.DataFrame()).copy(),
        "amortizations": safe_payload.get("amortizations", pd.DataFrame()).copy(),
    }


def _preload_bondization_payloads(df: pd.DataFrame) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, str]]:
    payloads: dict[str, dict[str, pd.DataFrame]] = {}
    status_by_secid: dict[str, str] = {}
    if df.empty or "SECID" not in df.columns:
        return payloads, status_by_secid

    secids = df["SECID"].dropna().astype(str).str.strip()
    for secid in sorted({value for value in secids.tolist() if value}):
        try:
            payloads[secid] = _clone_bondization_payload(load_bondization(secid))
            status_by_secid[secid] = "loaded"
        except Exception as err:  # noqa: BLE001
            payloads[secid] = _empty_bondization_payload()
            status_by_secid[secid] = f"error: {err}"
    return payloads, status_by_secid


def _make_preloaded_bondization_fetcher(
    payloads: dict[str, dict[str, pd.DataFrame]],
) -> Any:
    safe_payloads = {str(secid).strip(): _clone_bondization_payload(payload) for secid, payload in (payloads or {}).items()}

    def _fetch(secid: str) -> dict[str, pd.DataFrame]:
        normalized = str(secid or "").strip()
        if not normalized:
            return _empty_bondization_payload()
        payload = safe_payloads.get(normalized)
        if payload is None:
            return _empty_bondization_payload()
        return _clone_bondization_payload(payload)

    return _fetch


def _bond_has_future_cashflow_expectation(row: pd.Series, valuation_date: pd.Timestamp) -> bool:
    next_coupon = pd.to_datetime(row.get("NEXTCOUPON"), errors="coerce")
    matdate = pd.to_datetime(row.get("MATDATE"), errors="coerce")
    if pd.notna(next_coupon) and next_coupon.normalize() > valuation_date.normalize():
        return True
    if pd.notna(matdate) and matdate.normalize() > valuation_date.normalize():
        return True
    return False


def _bond_has_future_offer_expectation(row: pd.Series, valuation_date: pd.Timestamp) -> bool:
    offer_date = pd.to_datetime(row.get("OFFERDATE"), errors="coerce")
    return bool(pd.notna(offer_date) and offer_date.normalize() > valuation_date.normalize())


def _build_bond_preload_status(
    bond_portfolio: pd.DataFrame,
    *,
    bondization_payloads: dict[str, dict[str, pd.DataFrame]],
    bondization_status: dict[str, str],
    smartlab_detail_status: dict[str, str],
) -> pd.DataFrame:
    if bond_portfolio.empty:
        return pd.DataFrame(
            columns=[
                "SECID",
                "POSITION_NAME",
                "bondization_status",
                "smartlab_detail_status",
                "display_ready",
                "cashflows_ready",
                "offer_ready",
            ]
        )

    valuation_date = pd.Timestamp.utcnow().tz_convert(None).normalize()
    bondization_fetcher = _make_preloaded_bondization_fetcher(bondization_payloads)
    unique_rows = (
        bond_portfolio.sort_values(["currentValueRub", "SECID"], ascending=[False, True], na_position="last")
        .drop_duplicates(subset=["SECID"], keep="first")
    )

    rows: list[dict[str, Any]] = []
    for _, row in unique_rows.iterrows():
        secid = str(row.get("SECID", "")).strip()
        if not secid:
            continue
        flows = _load_bond_events(row, valuation_date, bondization_fetcher)
        offer_event = _build_offer_payment_event(row, valuation_date, bondization_fetcher)
        display_ready = not bool(_bond_detail_fallback_mask(pd.DataFrame([row])).iloc[0])
        cashflows_ready = (not _bond_has_future_cashflow_expectation(row, valuation_date)) or (not flows.empty)
        offer_ready = (not _bond_has_future_offer_expectation(row, valuation_date)) or (not offer_event.empty)
        rows.append(
            {
                "SECID": secid,
                "POSITION_NAME": position_name_from_row(row),
                "bondization_status": bondization_status.get(secid, "n/a"),
                "smartlab_detail_status": smartlab_detail_status.get(secid, "not_needed"),
                "display_ready": bool(display_ready),
                "cashflows_ready": bool(cashflows_ready),
                "offer_ready": bool(offer_ready),
            }
        )

    return pd.DataFrame(rows)


def _build_bond_preload_warnings(status_df: pd.DataFrame) -> pd.DataFrame:
    if status_df.empty:
        return pd.DataFrame(columns=["Тикер", "Название", "Источник", "Проблема", "Что проверить"])

    warnings: list[dict[str, Any]] = []
    for row in status_df.itertuples(index=False):
        secid = str(getattr(row, "SECID", "") or "").strip()
        title = str(getattr(row, "POSITION_NAME", "") or "").strip()
        bondization_status = str(getattr(row, "bondization_status", "") or "").strip()
        detail_status = str(getattr(row, "smartlab_detail_status", "") or "").strip()
        cashflows_ready = bool(getattr(row, "cashflows_ready", False))
        offer_ready = bool(getattr(row, "offer_ready", False))
        display_ready = bool(getattr(row, "display_ready", False))

        if bondization_status.startswith("error:"):
            warnings.append(
                {
                    "Тикер": secid,
                    "Название": title,
                    "Источник": "MOEX bondization",
                    "Проблема": "Не удалось получить график купонов/амортизаций из MOEX.",
                    "Что проверить": "Повторить обновление данных; до этого часть выплат может строиться по fallback-сценарию.",
                }
            )
        if not cashflows_ready:
            warnings.append(
                {
                    "Тикер": secid,
                    "Название": title,
                    "Источник": "Выплаты",
                    "Проблема": "После preload не удалось собрать будущие выплаты по облигации.",
                    "Что проверить": "Проверить карточку бумаги на MOEX и при необходимости дозагрузить или проверить исходные данные.",
                }
            )
        if not offer_ready:
            warnings.append(
                {
                    "Тикер": secid,
                    "Название": title,
                    "Источник": "Оферта",
                    "Проблема": "Есть будущая оферта, но не удалось собрать cashflow события оферты.",
                    "Что проверить": "Проверить цену и дату оферты по MOEX ISS.",
                }
            )
        if detail_status.startswith("error:"):
            warnings.append(
                {
                    "Тикер": secid,
                    "Название": title,
                    "Источник": "Smart-Lab detail",
                    "Проблема": "Не удалось дозагрузить рейтинг или категорию бумаги из Smart-Lab.",
                    "Что проверить": "Проверить доступность страницы Smart-Lab и повторить обновление данных.",
                }
            )
        elif not display_ready:
            warnings.append(
                {
                    "Тикер": secid,
                    "Название": title,
                    "Источник": "Display layer",
                    "Проблема": "После preload остались пустые рейтинг или категория бумаги.",
                    "Что проверить": "Проверить Smart-Lab detail page или исходный snapshot по этой бумаге.",
                }
            )

    if not warnings:
        return pd.DataFrame(columns=["Тикер", "Название", "Источник", "Проблема", "Что проверить"])
    result = pd.DataFrame(warnings)
    return result.drop_duplicates(subset=["Тикер", "Источник", "Проблема"]).reset_index(drop=True)


def _preload_bond_portfolio_data(
    bond_portfolio: pd.DataFrame,
    bond_universe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, pd.DataFrame]], pd.DataFrame, pd.DataFrame]:
    if bond_portfolio.empty:
        return (
            bond_portfolio.copy(),
            bond_universe.copy(),
            {},
            pd.DataFrame(),
            pd.DataFrame(columns=["Тикер", "Название", "Источник", "Проблема", "Что проверить"]),
        )

    prepared_portfolio = _apply_offer_columns(_ensure_bond_metadata_columns(bond_portfolio))
    smartlab_details, smartlab_detail_status = _fetch_missing_smartlab_details_for_bonds(prepared_portfolio)
    enriched_portfolio = _fill_missing_bond_ratings_from_smartlab_details(
        prepared_portfolio,
        preloaded_details=smartlab_details,
    )
    enriched_portfolio = _apply_offer_columns(enriched_portfolio)

    enriched_universe = bond_universe.copy()
    if not enriched_universe.empty and smartlab_details:
        enriched_universe = _fill_missing_bond_ratings_from_smartlab_details(
            enriched_universe,
            preloaded_details=smartlab_details,
        )

    bondization_payloads, bondization_status = _preload_bondization_payloads(enriched_portfolio)
    status_df = _build_bond_preload_status(
        enriched_portfolio,
        bondization_payloads=bondization_payloads,
        bondization_status=bondization_status,
        smartlab_detail_status=smartlab_detail_status,
    )
    warnings_df = _build_bond_preload_warnings(status_df)
    return enriched_portfolio, enriched_universe, bondization_payloads, status_df, warnings_df


def _add_signal_annotation_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    valuation_signal = data.get("valuation_signal", pd.Series(index=data.index, dtype="string")).fillna("").astype(str)
    dcf_signal = data.get("dcf_signal", pd.Series(index=data.index, dtype="string")).fillna("").astype(str)

    underpricing_source = pd.Series(pd.NA, index=data.index, dtype="string")
    both_mask = valuation_signal.eq("Недооценена") & dcf_signal.eq("Недооценена (DCF)")
    fair_mask = valuation_signal.eq("Недооценена") & ~both_mask
    dcf_mask = dcf_signal.eq("Недооценена (DCF)") & ~both_mask

    underpricing_source.loc[both_mask] = "mispricing + DCF"
    underpricing_source.loc[fair_mask] = "mispricing"
    underpricing_source.loc[dcf_mask] = "DCF"
    data["UNDERPRICING_SOURCE"] = underpricing_source

    shortname = data.get("SHORTNAME", pd.Series(index=data.index, dtype="string")).fillna("").astype(str)
    data["SHORTNAME_SIGNAL"] = shortname
    source_mask = underpricing_source.notna() & shortname.ne("")
    data.loc[source_mask, "SHORTNAME_SIGNAL"] = (
        shortname[source_mask] + " [" + underpricing_source[source_mask].astype(str) + "]"
    )
    return data


def _numeric_sum(values: Any) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    if isinstance(numeric, pd.Series):
        return float(numeric.fillna(0).sum())
    if pd.isna(numeric):
        return 0.0
    return float(numeric)


def _section_or_placeholder(
    *,
    df: pd.DataFrame,
    record_type: str,
    section: str,
    account_ref: str,
    generated_at: str,
    empty_note: str,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            [
                {
                    "record_type": record_type,
                    "section": section,
                    "account_ref": account_ref,
                    "generated_at_utc": generated_at,
                    "status": "empty",
                    "note": empty_note,
                }
            ]
        )

    data = _prepare_export_frame(df)
    data.insert(0, "record_type", record_type)
    data.insert(1, "section", section)
    data.insert(2, "account_ref", account_ref)
    data.insert(3, "generated_at_utc", generated_at)
    return data


def _build_agent_dictionary() -> pd.DataFrame:
    rows = [
        {"field_name": "section", "description": AGENT_EXPORT_FIELD_DESCRIPTIONS["section"]},
        {"field_name": "record_type", "description": AGENT_EXPORT_FIELD_DESCRIPTIONS["record_type"]},
        {"field_name": "account_ref", "description": AGENT_EXPORT_FIELD_DESCRIPTIONS["account_ref"]},
        {"field_name": "generated_at_utc", "description": AGENT_EXPORT_FIELD_DESCRIPTIONS["generated_at_utc"]},
    ]
    for section_name, description in AGENT_EXPORT_DESCRIPTIONS.items():
        rows.append({"field_name": f"section:{section_name}", "description": description})
    for field_name, description in AGENT_EXPORT_FIELD_DESCRIPTIONS.items():
        if field_name in {"section", "record_type", "account_ref", "generated_at_utc"}:
            continue
        rows.append({"field_name": field_name, "description": description})
    return pd.DataFrame(rows)


def _build_agent_export(
    *,
    portfolio: pd.DataFrame,
    upcoming_payments: pd.DataFrame,
    cash_summary: pd.DataFrame,
    asset_mix: pd.DataFrame,
    diagnostics: pd.DataFrame,
    accounts: list[str],
    dcf_meta: dict[str, Any],
) -> pd.DataFrame:
    generated_at = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    account_ref = ", ".join(str(value) for value in accounts if str(value).strip())
    sections: list[pd.DataFrame] = []
    bond_portfolio = slice_by_instrument(portfolio, "BONDS")

    summary_rows = [
        {"metric": "export_version", "value": "portfolio-agent-v1", "unit": ""},
        {"metric": "generated_at_utc", "value": generated_at, "unit": ""},
        {"metric": "account_ref", "value": account_ref, "unit": ""},
        {"metric": "positions_count", "value": len(portfolio), "unit": "count"},
        {
            "metric": "bond_positions_count",
            "value": int(len(bond_portfolio)),
            "unit": "count",
        },
        {
            "metric": "stock_positions_count",
            "value": int(len(slice_by_instrument(portfolio, "STOCK"))),
            "unit": "count",
        },
        {"metric": "portfolio_value_rub", "value": _numeric_sum(portfolio.get("currentValueRub")) + _numeric_sum(cash_summary.get("currentValueRub")), "unit": "RUB"},
        {"metric": "securities_value_rub", "value": _numeric_sum(portfolio.get("currentValueRub")), "unit": "RUB"},
        {"metric": "cash_value_rub", "value": _numeric_sum(cash_summary.get("currentValueRub")), "unit": "RUB"},
        {"metric": "unrealized_pl_rub", "value": _numeric_sum(portfolio.get("unrealizedPL")), "unit": "RUB"},
        {"metric": "weighted_ytm_pct", "value": _weighted_average(bond_portfolio, "ytm_pct", "currentValueRub"), "unit": "pct"},
        {"metric": "weighted_duration_days", "value": _weighted_average(bond_portfolio, "duration_days", "currentValueRub"), "unit": "days"},
        {"metric": "weighted_fair_gap_bps", "value": _weighted_average(bond_portfolio, "yield_gap_bps", "currentValueRub"), "unit": "bps"},
    ]
    if dcf_meta:
        for key in ["processed_count", "curve_source", "curve_trade_date", "parallel_workers"]:
            if key in dcf_meta:
                summary_rows.append({"metric": f"dcf_{key}", "value": dcf_meta.get(key), "unit": ""})
    else:
        summary_rows.append({"metric": "dcf_status", "value": "not_run", "unit": ""})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.insert(0, "record_type", "summary_metric")
    summary_df.insert(1, "section", "summary")
    summary_df.insert(2, "account_ref", account_ref)
    summary_df.insert(3, "generated_at_utc", generated_at)
    sections.append(summary_df)

    sections.append(
        _section_or_placeholder(
            df=portfolio.copy(),
            record_type="position",
            section="positions",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="На момент выгрузки позиции отсутствуют.",
        )
    )
    sections.append(
        _section_or_placeholder(
            df=upcoming_payments.copy(),
            record_type="payment",
            section="payments",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="В выбранном горизонте будущие выплаты не найдены.",
        )
    )
    sections.append(
        _section_or_placeholder(
            df=cash_summary.copy(),
            record_type="cash_balance",
            section="cash",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="Денежные остатки отсутствуют.",
        )
    )
    sections.append(
        _section_or_placeholder(
            df=asset_mix.copy(),
            record_type="asset_mix",
            section="asset_mix",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="Разбивка по активам недоступна.",
        )
    )
    sections.append(
        _section_or_placeholder(
            df=diagnostics.copy(),
            record_type="diagnostic",
            section="diagnostics",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="Диагностические метрики недоступны.",
        )
    )

    if dcf_meta:
        dcf_meta_df = pd.DataFrame([dcf_meta])
    else:
        dcf_meta_df = pd.DataFrame([{"status": "not_run", "note": "DCF не запускался для текущего snapshot."}])
    sections.append(
        _section_or_placeholder(
            df=dcf_meta_df,
            record_type="dcf_meta",
            section="dcf_meta",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="DCF-метаданные недоступны.",
        )
    )

    sections.append(
        _section_or_placeholder(
            df=_build_agent_dictionary(),
            record_type="field_definition",
            section="dictionary",
            account_ref=account_ref,
            generated_at=generated_at,
            empty_note="Словарь полей недоступен.",
        )
    )

    return pd.concat(sections, ignore_index=True, sort=False)


def _prepare_export_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    data = df.copy()
    for column in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[column]):
            data[column] = pd.to_datetime(data[column], errors="coerce").dt.strftime("%Y-%m-%d")
    for column in data.columns:
        if column.lower().endswith("date") or "date" in column.lower():
            try:
                converted = pd.to_datetime(data[column], errors="coerce")
            except Exception:  # noqa: BLE001
                continue
            if converted.notna().any():
                data[column] = converted.dt.strftime("%Y-%m-%d")
    return data


def _prepare_display_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    data = df.copy()
    for column in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[column]):
            data[column] = pd.to_datetime(data[column], errors="coerce").dt.date
            continue
        if column.lower().endswith("date") or "date" in column.lower():
            try:
                converted = pd.to_datetime(data[column], errors="coerce")
            except Exception:  # noqa: BLE001
                continue
            if converted.notna().any():
                data[column] = converted.dt.date
    return data


def _render_unified_profile_viewer(portfolio: pd.DataFrame) -> None:
    if portfolio.empty:
        return

    options = portfolio.copy()
    options["account"] = options.get("account", pd.Series(index=options.index, dtype="object")).fillna("").astype(str)
    options["UNIFIED_NAME"] = options.get("UNIFIED_NAME", pd.Series(index=options.index, dtype="object")).fillna("").astype(str)
    options["SECID"] = options.get("SECID", pd.Series(index=options.index, dtype="object")).fillna("").astype(str)
    options["profile_option"] = options.apply(
        lambda row: " | ".join(part for part in [str(row.get("account", "")).strip(), str(row.get("SECID", "")).strip(), str(row.get("UNIFIED_NAME", "")).strip()] if part),
        axis=1,
    )
    options = options[options["profile_option"].astype(str).ne("")].copy()
    if options.empty:
        return

    with st.expander("Профиль бумаги", expanded=False):
        selected_option = st.selectbox(
            "Выберите позицию для просмотра профиля",
            options=options["profile_option"].tolist(),
            key="bcs_unified_profile_option",
        )
        selected_row = options[options["profile_option"].astype(str).eq(str(selected_option))].head(1)
        if selected_row.empty:
            return
        row = selected_row.iloc[0]
        profile_view = build_unified_profile_view(row)
        st.dataframe(profile_view, use_container_width=True, hide_index=True)


def _build_asset_mix(
    total_bond_value: float,
    total_stock_value: float,
    total_other_value: float,
    total_cash_value: float,
    total_portfolio_value: float,
) -> pd.DataFrame:
    rows = [
        {"Актив": "Облигации", "Стоимость, RUB": total_bond_value},
        {"Актив": "Акции", "Стоимость, RUB": total_stock_value},
        {"Актив": "Прочие бумаги", "Стоимость, RUB": total_other_value},
        {"Актив": "Кэш", "Стоимость, RUB": total_cash_value},
    ]
    frame = pd.DataFrame(rows)
    frame["Вес, %"] = frame["Стоимость, RUB"] / max(total_portfolio_value, 1.0) * 100.0
    return frame.sort_values("Стоимость, RUB", ascending=False)


def _build_portfolio_diagnostics(
    *,
    portfolio: pd.DataFrame,
    bond_portfolio: pd.DataFrame,
    total_portfolio_value: float,
    total_cash_value: float,
) -> pd.DataFrame:
    position_weights = pd.to_numeric(portfolio.get("currentValueRub"), errors="coerce").fillna(0.0) / max(total_portfolio_value, 1.0)
    top5_concentration = float(position_weights.sort_values(ascending=False).head(5).sum() * 100.0)
    hhi = float(np.square(position_weights).sum() * 10_000)

    gov_share = 0.0
    complex_share = 0.0
    investment_grade_share = 0.0
    if not bond_portfolio.empty:
        bond_total = max(float(bond_portfolio["currentValueRub"].sum()), 1.0)
        gov_mask = bond_portfolio["SMARTLAB_SECTION"].isin(["OFZ", "Subfed"])
        gov_share = float(bond_portfolio.loc[gov_mask, "currentValueRub"].sum() / bond_total * 100.0)
        complex_mask = pd.Series(False, index=bond_portfolio.index)
        for column in COMPLEX_BOND_FLAGS:
            if column in bond_portfolio.columns:
                complex_mask = complex_mask | bond_portfolio[column].fillna(False).astype(bool)
        complex_share = float(bond_portfolio.loc[complex_mask, "currentValueRub"].sum() / bond_total * 100.0)
        invest_mask = bond_portfolio["rating"].fillna("NR").isin(INVESTMENT_GRADE)
        investment_grade_share = float(bond_portfolio.loc[invest_mask, "currentValueRub"].sum() / bond_total * 100.0)

    rows = [
        {"Метрика": "Топ-5 концентрация", "Значение": _fmt_percent(top5_concentration), "Комментарий": "Доля пяти крупнейших позиций"},
        {"Метрика": "HHI", "Значение": _fmt_num(hhi), "Комментарий": "Чем выше, тем более концентрирован портфель"},
        {"Метрика": "Доля кэша", "Значение": _fmt_percent(total_cash_value / max(total_portfolio_value, 1.0) * 100.0), "Комментарий": "Кэш как часть всего портфеля"},
        {"Метрика": "OFZ + Subfed", "Значение": _fmt_percent(gov_share), "Комментарий": "Доля квазитрежерис в облигационной части"},
        {"Метрика": "Инвесткласс", "Значение": _fmt_percent(investment_grade_share), "Комментарий": "AAA..BBB- в облигационной части"},
        {"Метрика": "Сложные облигации", "Значение": _fmt_percent(complex_share), "Комментарий": "Оферты, флоатеры, амортизация и индексируемые"},
    ]
    return pd.DataFrame(rows)


def _build_offer_bonds_view(bond_portfolio: pd.DataFrame, *, only_future: bool) -> pd.DataFrame:
    if bond_portfolio.empty:
        return pd.DataFrame()

    data = _apply_offer_columns(bond_portfolio)
    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    data = data[data["OFFERDATE"].notna()].copy()
    if only_future:
        data = data[data["OFFERDATE"].dt.normalize() >= today].copy()

    if data.empty:
        return pd.DataFrame()

    data = data.sort_values(["OFFERDATE", "currentValueRub"], ascending=[True, False], na_position="last")
    columns = [
        "SECID",
        "POSITION_NAME",
        "offer_kind",
        "OFFERDATE",
        "days_to_offer",
        "quantity",
        "currentValueRub",
        "portfolio_weight_pct",
        "price_pct_nominal",
        "ytm_pct",
        "duration_days",
        "rating",
        "portfolio_bucket",
        "next_payment_date",
        "next_payment_total",
    ]
    visible_columns = [column for column in columns if column in data.columns]
    return data[visible_columns].copy()


def _build_offer_decision_view(
    bond_portfolio: pd.DataFrame,
    *,
    offer_fee_rub: float,
    bondization_fetcher: Any,
) -> pd.DataFrame:
    if bond_portfolio.empty:
        return pd.DataFrame()

    today = pd.Timestamp.utcnow().tz_convert(None).normalize()
    data = _apply_offer_columns(bond_portfolio)
    data = data[data["OFFERDATE"].notna()].copy()
    data = data[data["OFFERDATE"].dt.normalize() > today].copy()
    if data.empty:
        return pd.DataFrame()

    candidate_kinds = {"Put / держателя", "Оферта"}
    data = data[data.get("offer_kind", pd.Series(index=data.index, dtype="object")).fillna("").astype(str).isin(candidate_kinds)].copy()
    if data.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for _, row in data.iterrows():
        decision_row = _build_offer_decision_row(
            row,
            valuation_date=today,
            offer_fee_rub=float(max(offer_fee_rub, 0.0)),
            bondization_fetcher=bondization_fetcher,
        )
        if decision_row is not None:
            rows.append(decision_row)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result["decision_rank"] = np.where(result["Решение"].eq("Продавать до оферты"), 0, 1)
    result = result.sort_values(["decision_rank", "Дата оферты", "Текущая стоимость, RUB"], ascending=[True, True, False])
    return result.drop(columns=["decision_rank"], errors="ignore").reset_index(drop=True)


def _build_offer_decision_row(
    row: pd.Series,
    *,
    valuation_date: pd.Timestamp,
    offer_fee_rub: float,
    bondization_fetcher: Any,
) -> dict[str, Any] | None:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return None

    offer_date = pd.to_datetime(row.get("OFFERDATE"), errors="coerce")
    if pd.isna(offer_date) or offer_date.normalize() <= valuation_date.normalize():
        return None

    quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
    if quantity <= 0:
        return None

    face_value = _resolve_face_value(row)
    current_total_rub = float(pd.to_numeric(row.get("currentValueRub"), errors="coerce") or 0.0)
    current_unit_clean_rub = _resolve_current_clean_price_per_unit(row, quantity=quantity, face_value=face_value)
    current_clean_price_pct = (current_unit_clean_rub / face_value * 100.0) if face_value > 0 else np.nan

    try:
        payload = bondization_fetcher(secid)
    except Exception:  # noqa: BLE001
        payload = {"offers": pd.DataFrame(), "coupons": pd.DataFrame(), "amortizations": pd.DataFrame()}

    offer_row = _select_matching_offer_row(payload.get("offers", pd.DataFrame()), offer_date, secid=secid, board_id=row.get("BOARDID"))
    offer_price_pct = _resolve_offer_price_pct(offer_row)
    if pd.isna(offer_price_pct) or float(offer_price_pct) <= 0:
        return None

    currency = _currency_label(_coalesce_scalar(row.get("CURRENCYID"), row.get("currency")))
    future_flows = _merge_bond_event_frames(
        detailed=_future_bond_events_from_bondization(payload, valuation_date, face_value, currency),
        synthetic=_future_bond_events_synthetic(row, valuation_date, face_value, currency),
    )
    future_flows["cash_date"] = pd.to_datetime(future_flows.get("cash_date"), errors="coerce")
    future_flows = future_flows.dropna(subset=["cash_date"])
    pre_offer_flows = future_flows[future_flows["cash_date"].dt.normalize() < offer_date.normalize()].copy()
    pre_offer_cashflow_per_unit = float(pd.to_numeric(pre_offer_flows.get("per_unit_cashflow"), errors="coerce").fillna(0.0).sum())
    pre_offer_cashflow_rub = pre_offer_cashflow_per_unit * quantity

    offer_redemption_total_rub = face_value * float(offer_price_pct) / 100.0 * quantity
    offer_net_total_rub = pre_offer_cashflow_rub + offer_redemption_total_rub - float(offer_fee_rub)
    offer_net_diff_vs_now_rub = offer_net_total_rub - current_total_rub
    offer_net_return_pct = offer_net_diff_vs_now_rub / max(current_total_rub, 1e-9) * 100.0 if current_total_rub > 0 else np.nan
    annualized_offer_return_pct = _annualize_total_return_pct(
        current_total_rub=current_total_rub,
        future_total_rub=offer_net_total_rub,
        days=max(int((offer_date.normalize() - valuation_date.normalize()).days), 1),
    )

    break_even_sale_price_pct = float(offer_price_pct) - (float(offer_fee_rub) / max(quantity * face_value, 1e-9) * 100.0)
    price_gap_pct_pt = current_clean_price_pct - break_even_sale_price_pct if pd.notna(current_clean_price_pct) else np.nan

    decision = "Продавать до оферты" if offer_net_total_rub <= current_total_rub else "Держать до оферты"
    reason = (
        "Чистый результат через оферту после комиссии уже хуже текущей рыночной стоимости позиции."
        if decision == "Продавать до оферты"
        else "Даже после комиссии сценарий оферты пока лучше текущей рыночной стоимости позиции."
    )

    return {
        "Тикер": secid,
        "Название": position_name_from_row(row),
        "Тип оферты": str(row.get("offer_kind") or "Оферта"),
        "Дата оферты": offer_date.normalize(),
        "Дней до оферты": max(int((offer_date.normalize() - valuation_date.normalize()).days), 0),
        "Количество": quantity,
        "Цена BCS сейчас, %": current_clean_price_pct,
        "Текущая цена, RUB/шт": current_unit_clean_rub,
        "Текущая стоимость, RUB": current_total_rub,
        "Цена оферты, %": float(offer_price_pct),
        "Купоны до оферты, RUB": pre_offer_cashflow_rub,
        "Комиссия оферты, RUB": float(offer_fee_rub),
        "Чистый результат через оферту, RUB": offer_net_total_rub,
        "Δ к текущей цене, RUB": offer_net_diff_vs_now_rub,
        "Доходность до оферты после комиссии, %": offer_net_return_pct,
        "Годовая after-fee, %": annualized_offer_return_pct,
        "Порог продажи за день до оферты, %": break_even_sale_price_pct,
        "Запас к порогу, п.п.": price_gap_pct_pt,
        "Решение": decision,
        "Причина": reason,
    }


def _select_matching_offer_row(offers: pd.DataFrame, offer_date: pd.Timestamp, *, secid: str, board_id: Any) -> pd.Series | None:
    if offers is None or offers.empty:
        return None

    data = offers.copy()
    data["offerdate"] = pd.to_datetime(data.get("offerdate"), errors="coerce")
    data = data.dropna(subset=["offerdate"])
    if data.empty:
        return None

    if "secid" in data.columns:
        data = data[data["secid"].astype(str).eq(secid)].copy()
    if data.empty:
        return None

    board = str(board_id or "").strip()
    if board and "primary_boardid" in data.columns:
        board_match = data[data["primary_boardid"].astype(str).eq(board)].copy()
        if not board_match.empty:
            data = board_match

    target = offer_date.normalize()
    exact = data[data["offerdate"].dt.normalize().eq(target)].copy()
    if not exact.empty:
        return exact.sort_values("offerdate").iloc[0]

    future = data[data["offerdate"].dt.normalize() >= target].copy()
    if not future.empty:
        return future.sort_values("offerdate").iloc[0]
    return data.sort_values("offerdate").iloc[-1]


def _resolve_offer_price_pct(offer_row: pd.Series | None) -> float:
    if offer_row is None:
        return float("nan")

    price_pct = pd.to_numeric(offer_row.get("price"), errors="coerce")
    if pd.notna(price_pct) and float(price_pct) > 0:
        return float(price_pct)

    offer_value = pd.to_numeric(offer_row.get("value"), errors="coerce")
    offer_face = pd.to_numeric(offer_row.get("facevalue"), errors="coerce")
    if pd.notna(offer_value) and pd.notna(offer_face) and float(offer_face) > 0:
        return float(offer_value) / float(offer_face) * 100.0
    return float("nan")


def _resolve_current_clean_price_per_unit(row: pd.Series, *, quantity: float, face_value: float) -> float:
    current_price = pd.to_numeric(row.get("currentPrice"), errors="coerce")
    if pd.notna(current_price) and float(current_price) > 0:
        return float(current_price)

    current_total = pd.to_numeric(row.get("currentValueRub"), errors="coerce")
    if pd.notna(current_total) and float(current_total) > 0 and quantity > 0:
        return float(current_total) / quantity

    bcs_price_pct = pd.to_numeric(row.get("bcs_price_pct_nominal"), errors="coerce")
    if pd.notna(bcs_price_pct) and float(bcs_price_pct) > 0 and face_value > 0:
        return face_value * float(bcs_price_pct) / 100.0

    moex_price_pct = pd.to_numeric(row.get("price_pct_nominal"), errors="coerce")
    if pd.notna(moex_price_pct) and float(moex_price_pct) > 0 and face_value > 0:
        return face_value * float(moex_price_pct) / 100.0

    return float("nan")


def _annualize_total_return_pct(*, current_total_rub: float, future_total_rub: float, days: int) -> float:
    if current_total_rub <= 0 or future_total_rub <= 0 or days <= 0:
        return float("nan")
    ratio = future_total_rub / current_total_rub
    if ratio <= 0:
        return float("nan")
    return (math.pow(ratio, 365.25 / max(days, 1)) - 1.0) * 100.0


def _apply_offer_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    data = df.copy()
    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    for column in ["OFFERDATE", "PUTOPTIONDATE", "CALLOPTIONDATE", "BUYBACKDATE"]:
        if column in data.columns:
            data[column] = pd.to_datetime(data[column], errors="coerce")

    empty_dates = pd.Series(pd.NaT, index=data.index)
    offer_date = pd.to_datetime(data.get("OFFERDATE", empty_dates), errors="coerce")
    put_date = pd.to_datetime(data.get("PUTOPTIONDATE", empty_dates), errors="coerce")
    call_date = pd.to_datetime(data.get("CALLOPTIONDATE", empty_dates), errors="coerce")
    buyback_date = pd.to_datetime(data.get("BUYBACKDATE", empty_dates), errors="coerce")

    offer_candidates = pd.DataFrame(
        {
            "offer": offer_date,
            "put": put_date,
            "call": call_date,
            "buyback": buyback_date,
        },
        index=data.index,
    )
    effective_offer_date = offer_candidates.min(axis=1)
    effective_offer_norm = effective_offer_date.dt.normalize()

    offer_kind = pd.Series(pd.NA, index=data.index, dtype="object")
    resolved_kinds = np.select(
        [
            effective_offer_norm.eq(put_date.dt.normalize()),
            effective_offer_norm.eq(call_date.dt.normalize()),
            effective_offer_norm.eq(buyback_date.dt.normalize()),
            effective_offer_norm.eq(offer_date.dt.normalize()),
        ],
        [
            "Put / держателя",
            "Call / эмитента",
            "Buyback",
            "Оферта",
        ],
        default="Оферта",
    )
    has_effective_offer = effective_offer_date.notna()
    offer_kind.loc[has_effective_offer] = resolved_kinds[has_effective_offer]

    data["OFFERDATE"] = effective_offer_date
    data["offer_kind"] = offer_kind
    data["days_to_offer"] = (effective_offer_norm - today).dt.days
    data.loc[~has_effective_offer, "days_to_offer"] = np.nan
    return data


def _group_weights(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=[column, "currentValueRub", "weight_pct"])
    grouped = (
        df.groupby(column, dropna=False, as_index=False)["currentValueRub"].sum().sort_values("currentValueRub", ascending=False)
    )
    total = float(grouped["currentValueRub"].sum())
    grouped["weight_pct"] = grouped["currentValueRub"] / max(total, 1.0) * 100.0
    grouped[column] = grouped[column].fillna("n/a")
    return grouped


def _weighted_average(df: pd.DataFrame, value_col: str, weight_col: str) -> float | None:
    if value_col not in df.columns or weight_col not in df.columns:
        return None
    values = pd.to_numeric(df[value_col], errors="coerce")
    weights = pd.to_numeric(df[weight_col], errors="coerce")
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return None
    return float(np.average(values[mask], weights=weights[mask]))


def _weighted_rating_label(df: pd.DataFrame) -> str:
    if df.empty or "rating" not in df.columns:
        return "n/a"
    data = df.copy()
    data["rating_score_local"] = data["rating"].fillna("NR").map(RATING_TO_SCORE)
    avg_score = _weighted_average(data, "rating_score_local", "currentValueRub")
    if avg_score is None:
        return "n/a"
    best_rating = min(RATING_SCALE, key=lambda rating: abs(RATING_TO_SCORE[rating] - avg_score))
    return best_rating


def _build_upcoming_payments(
    *,
    bond_portfolio: pd.DataFrame,
    stock_portfolio: pd.DataFrame,
    bondization_fetcher: Any,
    dividends_fetcher: Any,
    horizon_days: int | None,
) -> pd.DataFrame:
    valuation_date = pd.Timestamp.utcnow().tz_convert(None).normalize()
    cutoff = valuation_date + pd.Timedelta(days=horizon_days) if horizon_days is not None else None
    events: list[pd.DataFrame] = []

    for _, row in bond_portfolio.iterrows():
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if quantity <= 0:
            continue
        flows = _load_bond_events(row, valuation_date, bondization_fetcher)
        offer_event = _build_offer_payment_event(row, valuation_date, bondization_fetcher)
        if flows.empty and offer_event.empty:
            continue

        event_frames: list[pd.DataFrame] = []
        if not flows.empty:
            item = flows.copy()
            item["event_date"] = pd.to_datetime(item["cash_date"], errors="coerce").dt.normalize()
            item = item.dropna(subset=["event_date"])
            event_frames.append(item)
        if not offer_event.empty:
            offer_item = offer_event.copy()
            offer_item["event_date"] = pd.to_datetime(offer_item["cash_date"], errors="coerce").dt.normalize()
            offer_item = offer_item.dropna(subset=["event_date"])
            event_frames.append(offer_item)
        if not event_frames:
            continue

        item = pd.concat(event_frames, ignore_index=True, sort=False)
        offer_date = pd.to_datetime(row.get("OFFERDATE"), errors="coerce")
        if pd.notna(offer_date):
            item = item[item["event_date"] <= offer_date.normalize()]
        if cutoff is not None:
            item = item[item["event_date"] <= cutoff]
        if item.empty:
            continue

        item["SECID"] = str(row.get("SECID", "")).strip()
        item["POSITION_NAME"] = position_name_from_row(row)
        item["instrumentType"] = "BONDS"
        item["quantity"] = quantity
        item["per_unit_cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce")
        item["total_cashflow"] = item["per_unit_cashflow"] * quantity
        item["currency"] = item["currency"].apply(_currency_label)
        item["cashflow_rub"] = np.where(item["currency"].eq("RUB"), item["total_cashflow"], np.nan)
        events.append(item[["event_date", "SECID", "POSITION_NAME", "instrumentType", "event_type", "quantity", "per_unit_cashflow", "total_cashflow", "cashflow_rub", "currency", "source"]])

    for _, row in stock_portfolio.iterrows():
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if quantity <= 0:
            continue
        flows = _load_stock_dividend_events(row, valuation_date, dividends_fetcher)
        if flows.empty:
            continue
        item = flows.copy()
        item["event_date"] = pd.to_datetime(item["cash_date"], errors="coerce").dt.normalize()
        item = item.dropna(subset=["event_date"])
        if cutoff is not None:
            item = item[item["event_date"] <= cutoff]
        if item.empty:
            continue
        item["SECID"] = str(row.get("SECID", "")).strip()
        item["POSITION_NAME"] = position_name_from_row(row)
        item["instrumentType"] = "STOCK"
        item["quantity"] = quantity
        item["per_unit_cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce")
        item["total_cashflow"] = item["per_unit_cashflow"] * quantity
        item["currency"] = item["currency"].apply(_currency_label)
        item["cashflow_rub"] = np.where(item["currency"].eq("RUB"), item["total_cashflow"], np.nan)
        events.append(item[["event_date", "SECID", "POSITION_NAME", "instrumentType", "event_type", "quantity", "per_unit_cashflow", "total_cashflow", "cashflow_rub", "currency", "source"]])

    if not events:
        return pd.DataFrame(columns=["event_date", "SECID", "POSITION_NAME", "instrumentType", "event_type", "quantity", "per_unit_cashflow", "total_cashflow", "cashflow_rub", "currency", "source"])

    result = pd.concat(events, ignore_index=True)
    result = result.sort_values(["event_date", "instrumentType", "SECID", "event_type"]).reset_index(drop=True)
    return result


def _build_offer_payment_event(row: pd.Series, valuation_date: pd.Timestamp, bondization_fetcher: Any) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    offer_date = pd.to_datetime(row.get("OFFERDATE"), errors="coerce")
    if pd.isna(offer_date) or offer_date.normalize() <= valuation_date.normalize():
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    try:
        payload = bondization_fetcher(secid)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    offer_row = _select_matching_offer_row(
        payload.get("offers", pd.DataFrame()),
        offer_date,
        secid=secid,
        board_id=_coalesce_scalar(row.get("BOARDID"), row.get("board")),
    )
    offer_price_pct = _resolve_offer_price_pct(offer_row)
    if pd.isna(offer_price_pct) or float(offer_price_pct) <= 0:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    face_value = _resolve_face_value(row)
    currency = _currency_label(_coalesce_scalar(row.get("CURRENCYID"), row.get("currency")))
    event_type = _offer_payment_event_type(row, offer_row)
    return pd.DataFrame(
        [
            {
                "cash_date": offer_date.normalize(),
                "per_unit_cashflow": face_value * float(offer_price_pct) / 100.0,
                "event_type": event_type,
                "currency": currency,
                "source": "MOEX offers",
            }
        ]
    )


def _offer_payment_event_type(row: pd.Series, offer_row: pd.Series | None) -> str:
    offer_kind = str(row.get("offer_kind") or "").strip()
    if offer_kind:
        return offer_kind

    offer_type = ""
    if offer_row is not None:
        offer_type = str(offer_row.get("offertype", "") or "").strip()
    offer_type_lower = offer_type.lower()
    if "погаш" in offer_type_lower:
        return "Call / эмитента"
    if "buyback" in offer_type_lower or "выкуп" in offer_type_lower:
        return "Buyback"
    return offer_type or "Оферта"


def _next_payment_by_security(payments: pd.DataFrame) -> pd.DataFrame:
    if payments.empty:
        return pd.DataFrame(columns=["SECID", "next_payment_date", "next_payment_type", "next_payment_total"])
    ordered = payments.sort_values(["event_date", "SECID", "event_type"]).copy()
    first = ordered.drop_duplicates(subset=["SECID"], keep="first")
    first = first[["SECID", "event_date", "event_type", "total_cashflow", "currency"]].copy()
    first["next_payment_date"] = pd.to_datetime(first["event_date"], errors="coerce").dt.date
    first["next_payment_type"] = first["event_type"]
    first["next_payment_total"] = first["total_cashflow"].round(2).astype(str) + " " + first["currency"].fillna("")
    return first[["SECID", "next_payment_date", "next_payment_type", "next_payment_total"]]


def _build_payment_calendar(payments: pd.DataFrame) -> pd.DataFrame:
    if payments.empty:
        return pd.DataFrame(columns=["Месяц", "Сумма, RUB"])
    rub_only = payments[pd.to_numeric(payments["cashflow_rub"], errors="coerce").notna()].copy()
    if rub_only.empty:
        return pd.DataFrame(columns=["Месяц", "Сумма, RUB"])
    rub_only["month"] = pd.to_datetime(rub_only["event_date"], errors="coerce").dt.to_period("M").astype(str)
    grouped = rub_only.groupby("month", as_index=False)["cashflow_rub"].sum().sort_values("month")
    grouped = grouped.rename(columns={"month": "Месяц", "cashflow_rub": "Сумма, RUB"})
    return grouped


def _filter_account_portfolio(df: pd.DataFrame, account_id: str) -> pd.DataFrame:
    if df.empty or "account" not in df.columns:
        return df.copy()
    return df[df["account"].astype(str).eq(str(account_id))].copy()


def _build_tax_period_payments(
    *,
    bond_portfolio: pd.DataFrame,
    stock_portfolio: pd.DataFrame,
    bondization_fetcher: Any,
    dividends_fetcher: Any,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> pd.DataFrame:
    if period_end < period_start:
        return pd.DataFrame(
            columns=[
                "event_date",
                "SECID",
                "POSITION_NAME",
                "instrumentType",
                "event_type",
                "tax_category",
                "quantity",
                "per_unit_cashflow",
                "total_cashflow",
                "cashflow_rub",
                "taxable_cashflow_rub",
                "currency",
                "source",
            ]
        )

    events: list[pd.DataFrame] = []

    for _, row in bond_portfolio.iterrows():
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if quantity <= 0:
            continue
        flows = _load_bond_events_for_period(row, period_start, period_end, bondization_fetcher)
        if flows.empty:
            continue
        item = flows.copy()
        item["event_date"] = pd.to_datetime(item["cash_date"], errors="coerce").dt.normalize()
        item = item.dropna(subset=["event_date"])
        item = item[(item["event_date"] >= period_start) & (item["event_date"] <= period_end)]
        if item.empty:
            continue
        item["SECID"] = str(row.get("SECID", "")).strip()
        item["POSITION_NAME"] = position_name_from_row(row)
        item["instrumentType"] = "BONDS"
        item["quantity"] = quantity
        item["per_unit_cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce")
        item["total_cashflow"] = item["per_unit_cashflow"] * quantity
        item["currency"] = item["currency"].apply(_currency_label)
        item["cashflow_rub"] = np.where(item["currency"].eq("RUB"), item["total_cashflow"], np.nan)
        item["tax_category"] = item["event_type"].apply(_tax_category_from_event)
        item["taxable_cashflow_rub"] = np.where(item["tax_category"].eq("Налоговая база"), item["cashflow_rub"], 0.0)
        events.append(
            item[
                [
                    "event_date",
                    "SECID",
                    "POSITION_NAME",
                    "instrumentType",
                    "event_type",
                    "tax_category",
                    "quantity",
                    "per_unit_cashflow",
                    "total_cashflow",
                    "cashflow_rub",
                    "taxable_cashflow_rub",
                    "currency",
                    "source",
                ]
            ]
        )

    for _, row in stock_portfolio.iterrows():
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if quantity <= 0:
            continue
        flows = _load_stock_dividend_events_for_period(row, period_start, period_end, dividends_fetcher)
        if flows.empty:
            continue
        item = flows.copy()
        item["event_date"] = pd.to_datetime(item["cash_date"], errors="coerce").dt.normalize()
        item = item.dropna(subset=["event_date"])
        item = item[(item["event_date"] >= period_start) & (item["event_date"] <= period_end)]
        if item.empty:
            continue
        item["SECID"] = str(row.get("SECID", "")).strip()
        item["POSITION_NAME"] = position_name_from_row(row)
        item["instrumentType"] = "STOCK"
        item["quantity"] = quantity
        item["per_unit_cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce")
        item["total_cashflow"] = item["per_unit_cashflow"] * quantity
        item["currency"] = item["currency"].apply(_currency_label)
        item["cashflow_rub"] = np.where(item["currency"].eq("RUB"), item["total_cashflow"], np.nan)
        item["tax_category"] = item["event_type"].apply(_tax_category_from_event)
        item["taxable_cashflow_rub"] = np.where(item["tax_category"].eq("Налоговая база"), item["cashflow_rub"], 0.0)
        events.append(
            item[
                [
                    "event_date",
                    "SECID",
                    "POSITION_NAME",
                    "instrumentType",
                    "event_type",
                    "tax_category",
                    "quantity",
                    "per_unit_cashflow",
                    "total_cashflow",
                    "cashflow_rub",
                    "taxable_cashflow_rub",
                    "currency",
                    "source",
                ]
            ]
        )

    if not events:
        return pd.DataFrame(
            columns=[
                "event_date",
                "SECID",
                "POSITION_NAME",
                "instrumentType",
                "event_type",
                "tax_category",
                "quantity",
                "per_unit_cashflow",
                "total_cashflow",
                "cashflow_rub",
                "taxable_cashflow_rub",
                "currency",
                "source",
            ]
        )

    result = pd.concat(events, ignore_index=True)
    return result.sort_values(["event_date", "instrumentType", "SECID", "event_type"]).reset_index(drop=True)


def _build_tax_metrics(
    *,
    payments: pd.DataFrame,
    manual_taxable_adjustment: float,
    manual_deductible_expenses: float,
    withheld_tax_rub: float,
    tax_rate_pct: float,
    deduction_base_rub: float,
    deduction_base_cap_rub: float,
    deduction_rate_pct: float,
) -> dict[str, float]:
    taxable_events = payments[payments.get("tax_category", pd.Series(index=payments.index, dtype="object")).astype(str).eq("Налоговая база")].copy()
    taxable_rub = pd.to_numeric(taxable_events.get("cashflow_rub"), errors="coerce")
    scheduled_taxable_income_rub = float(taxable_rub.fillna(0.0).sum()) if taxable_rub is not None else 0.0

    principal_events = payments[payments.get("tax_category", pd.Series(index=payments.index, dtype="object")).astype(str).eq("Возврат тела")].copy()
    principal_rub = pd.to_numeric(principal_events.get("cashflow_rub"), errors="coerce")
    principal_return_rub = float(principal_rub.fillna(0.0).sum()) if principal_rub is not None else 0.0

    excluded_non_rub_taxable_events = 0
    if not taxable_events.empty:
        excluded_non_rub_taxable_events = int(pd.to_numeric(taxable_events.get("cashflow_rub"), errors="coerce").isna().sum())

    base_before_expenses_rub = scheduled_taxable_income_rub + float(manual_taxable_adjustment)
    taxable_base_rub = max(base_before_expenses_rub - float(manual_deductible_expenses), 0.0)
    gross_tax_rub = taxable_base_rub * max(float(tax_rate_pct), 0.0) / 100.0
    deduction_base_effective_rub = min(max(float(deduction_base_rub), 0.0), max(float(deduction_base_cap_rub), 0.0))
    expected_deduction_rub = deduction_base_effective_rub * max(float(deduction_rate_pct), 0.0) / 100.0
    tax_after_withholding_rub = max(gross_tax_rub - max(float(withheld_tax_rub), 0.0), 0.0)
    reserve_after_deduction_rub = max(tax_after_withholding_rub - expected_deduction_rub, 0.0)

    return {
        "scheduled_taxable_income_rub": scheduled_taxable_income_rub,
        "principal_return_rub": principal_return_rub,
        "manual_taxable_adjustment_rub": float(manual_taxable_adjustment),
        "manual_deductible_expenses_rub": float(manual_deductible_expenses),
        "withheld_tax_rub": max(float(withheld_tax_rub), 0.0),
        "taxable_base_rub": taxable_base_rub,
        "gross_tax_rub": gross_tax_rub,
        "deduction_base_effective_rub": deduction_base_effective_rub,
        "expected_deduction_rub": expected_deduction_rub,
        "tax_after_withholding_rub": tax_after_withholding_rub,
        "reserve_after_deduction_rub": reserve_after_deduction_rub,
        "excluded_non_rub_taxable_events": int(excluded_non_rub_taxable_events),
    }


def _build_tax_summary_frame(metrics: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"Показатель": "Купоны и дивиденды по графику", "Значение, RUB": metrics["scheduled_taxable_income_rub"], "Комментарий": "Включается в базу, если выплата в RUB"},
        {"Показатель": "Возврат тела долга / амортизация", "Значение, RUB": metrics["principal_return_rub"], "Комментарий": "Денежный поток, но не налоговая база"},
        {"Показатель": "Ручная корректировка базы", "Значение, RUB": metrics["manual_taxable_adjustment_rub"], "Комментарий": "Сделки и прочие облагаемые доходы вне доступного API"},
        {"Показатель": "Ручные уменьшения базы", "Значение, RUB": metrics["manual_deductible_expenses_rub"], "Комментарий": "Комиссии, убытки и иные вычитаемые расходы"},
        {"Показатель": "База к налогу", "Значение, RUB": metrics["taxable_base_rub"], "Комментарий": "Не опускается ниже нуля"},
        {"Показатель": "Налог до удержаний", "Значение, RUB": metrics["gross_tax_rub"], "Комментарий": "База * ставка НДФЛ"},
        {"Показатель": "Уже удержано", "Значение, RUB": metrics["withheld_tax_rub"], "Комментарий": "Ручной ввод по брокерскому отчету"},
        {"Показатель": "Эффективная база вычета", "Значение, RUB": metrics["deduction_base_effective_rub"], "Комментарий": "С учетом лимита базы"},
        {"Показатель": "Ожидаемый вычет", "Значение, RUB": metrics["expected_deduction_rub"], "Комментарий": "База вычета * ставка вычета"},
        {"Показатель": "Резерв после вычета", "Значение, RUB": metrics["reserve_after_deduction_rub"], "Комментарий": "Оценка суммы, которую стоит держать под налог"},
    ]
    return pd.DataFrame(rows)


def _build_tax_event_mix(payments: pd.DataFrame) -> pd.DataFrame:
    if payments.empty:
        return pd.DataFrame(columns=["Категория", "Событий", "Сумма, RUB"])
    data = payments.copy()
    data["cashflow_rub"] = pd.to_numeric(data["cashflow_rub"], errors="coerce")
    grouped = data.groupby("tax_category", as_index=False).agg(
        events_count=("tax_category", "size"),
        cashflow_rub=("cashflow_rub", "sum"),
    )
    grouped = grouped.rename(columns={"tax_category": "Категория", "events_count": "Событий", "cashflow_rub": "Сумма, RUB"})
    return grouped.sort_values(["Категория"]).reset_index(drop=True)


def _build_tax_year_summary(payments: pd.DataFrame, *, tax_rate_pct: float) -> pd.DataFrame:
    if payments.empty:
        return pd.DataFrame(columns=["Год", "Купоны + дивиденды, RUB", "Возврат тела, RUB", "Событий", "Оценка налога, RUB"])

    data = payments.copy()
    data["event_date"] = pd.to_datetime(data["event_date"], errors="coerce")
    data = data.dropna(subset=["event_date"])
    if data.empty:
        return pd.DataFrame(columns=["Год", "Купоны + дивиденды, RUB", "Возврат тела, RUB", "Событий", "Оценка налога, RUB"])
    data["year"] = data["event_date"].dt.year.astype(int)
    data["cashflow_rub"] = pd.to_numeric(data["cashflow_rub"], errors="coerce")

    taxable = (
        data[data["tax_category"].astype(str).eq("Налоговая база")]
        .groupby("year", as_index=False)["cashflow_rub"]
        .sum()
        .rename(columns={"cashflow_rub": "Купоны + дивиденды, RUB"})
    )
    principal = (
        data[data["tax_category"].astype(str).eq("Возврат тела")]
        .groupby("year", as_index=False)["cashflow_rub"]
        .sum()
        .rename(columns={"cashflow_rub": "Возврат тела, RUB"})
    )
    event_counts = data.groupby("year", as_index=False).size().rename(columns={"size": "Событий"})

    years = pd.DataFrame({"year": sorted(data["year"].unique(), reverse=True)})
    years = years.merge(taxable, on="year", how="left")
    years = years.merge(principal, on="year", how="left")
    years = years.merge(event_counts, on="year", how="left")
    for column in ["Купоны + дивиденды, RUB", "Возврат тела, RUB"]:
        years[column] = pd.to_numeric(years[column], errors="coerce").fillna(0.0)
    years["Событий"] = pd.to_numeric(years["Событий"], errors="coerce").fillna(0).astype(int)
    years["Оценка налога, RUB"] = years["Купоны + дивиденды, RUB"] * max(float(tax_rate_pct), 0.0) / 100.0
    years = years.rename(columns={"year": "Год"})
    return years


def _build_portfolio_projection(
    *,
    bond_portfolio: pd.DataFrame,
    stock_portfolio: pd.DataFrame,
    other_positions: pd.DataFrame,
    cash_positions: pd.DataFrame,
    bondization_fetcher: Any,
    dividends_fetcher: Any,
) -> pd.DataFrame:
    initial_cash = float(pd.to_numeric(cash_positions.get("currentValueRub"), errors="coerce").fillna(0).sum())
    static_securities = float(pd.to_numeric(stock_portfolio.get("currentValueRub"), errors="coerce").fillna(0).sum())
    static_securities += float(pd.to_numeric(other_positions.get("currentValueRub"), errors="coerce").fillna(0).sum())

    valuation_date = pd.Timestamp.utcnow().tz_convert(None).normalize()
    cash_events: list[pd.DataFrame] = []
    bond_specs: dict[str, dict[str, float]] = {}
    bond_cashflows: list[pd.DataFrame] = []

    for _, row in bond_portfolio.iterrows():
        secid = str(row.get("SECID", "")).strip()
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if not secid or quantity <= 0:
            continue

        flows = _load_bond_events(row, valuation_date, bondization_fetcher)
        if flows.empty:
            continue

        item = flows.copy()
        item["cash_date"] = pd.to_datetime(item["cash_date"], errors="coerce")
        item = item.dropna(subset=["cash_date"])
        item["cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce").fillna(0.0) * quantity
        item["SECID"] = secid
        item["currency"] = item["currency"].apply(_currency_label)
        rub_item = item[item["currency"].eq("RUB")].copy()
        if rub_item.empty:
            continue
        cash_events.append(rub_item[["cash_date", "cashflow"]].copy())

        ytm_pct = pd.to_numeric(row.get("ytm_pct"), errors="coerce")
        if pd.isna(ytm_pct) or float(ytm_pct) <= 0:
            ytm_pct = 12.0
        rub_item["ytm_pct"] = float(ytm_pct)
        bond_cashflows.append(rub_item[["cash_date", "cashflow", "SECID", "ytm_pct"]])

        current_value = float(pd.to_numeric(row.get("currentValueRub"), errors="coerce") or 0.0)
        last_cash_date = rub_item["cash_date"].max()
        initial_days = max(int((last_cash_date - valuation_date).days), 1) if pd.notna(last_cash_date) else 1
        initial_terms = ((rub_item["cash_date"] - valuation_date).dt.days / 365.25).clip(lower=1 / 365.25)
        discount = np.power(1.0 + max(float(ytm_pct) / 100.0, 0.0001), initial_terms.to_numpy(dtype=float))
        modeled_today = float(np.sum(rub_item["cashflow"].to_numpy(dtype=float) / discount))
        bond_specs[secid] = {
            "current_value": current_value,
            "modeled_today": modeled_today,
            "initial_days": float(initial_days),
        }

    for _, row in stock_portfolio.iterrows():
        quantity = float(pd.to_numeric(row.get("quantity"), errors="coerce") or 0.0)
        if quantity <= 0:
            continue
        flows = _load_stock_dividend_events(row, valuation_date, dividends_fetcher)
        if flows.empty:
            continue
        item = flows.copy()
        item["cash_date"] = pd.to_datetime(item["cash_date"], errors="coerce")
        item = item.dropna(subset=["cash_date"])
        item["currency"] = item["currency"].apply(_currency_label)
        item["cashflow"] = pd.to_numeric(item["per_unit_cashflow"], errors="coerce").fillna(0.0) * quantity
        rub_item = item[item["currency"].eq("RUB")].copy()
        if rub_item.empty:
            continue
        cash_events.append(rub_item[["cash_date", "cashflow"]].copy())

    if not cash_events and not bond_cashflows:
        return pd.DataFrame(
            [{"date": valuation_date.date(), "cash_rub": initial_cash, "securities_rub": static_securities, "total_rub": initial_cash + static_securities}]
        )

    cashflow_frame = pd.concat(cash_events, ignore_index=True) if cash_events else pd.DataFrame(columns=["cash_date", "cashflow"])
    if not cashflow_frame.empty:
        cashflow_frame["cash_date"] = pd.to_datetime(cashflow_frame["cash_date"], errors="coerce")
        cashflow_frame = cashflow_frame.dropna(subset=["cash_date"])
        cashflow_frame = cashflow_frame[cashflow_frame["cash_date"] >= valuation_date]

    if bond_cashflows:
        bond_cashflow_frame = pd.concat(bond_cashflows, ignore_index=True)
        bond_cashflow_frame["cash_date"] = pd.to_datetime(bond_cashflow_frame["cash_date"], errors="coerce")
        bond_cashflow_frame = bond_cashflow_frame.dropna(subset=["cash_date"])
        bond_cashflow_frame = bond_cashflow_frame[bond_cashflow_frame["cash_date"] >= valuation_date]
    else:
        bond_cashflow_frame = pd.DataFrame(columns=["cash_date", "cashflow", "SECID", "ytm_pct"])

    if cashflow_frame.empty and bond_cashflow_frame.empty:
        return pd.DataFrame(
            [{"date": valuation_date.date(), "cash_rub": initial_cash, "securities_rub": static_securities, "total_rub": initial_cash + static_securities}]
        )

    last_date_candidates = []
    if not cashflow_frame.empty:
        last_date_candidates.append(cashflow_frame["cash_date"].max().normalize())
    if not bond_cashflow_frame.empty:
        last_date_candidates.append(bond_cashflow_frame["cash_date"].max().normalize())
    last_date = max(last_date_candidates) if last_date_candidates else valuation_date.normalize()

    monthly_dates = pd.date_range(start=valuation_date.normalize(), end=last_date.normalize(), freq="MS")
    event_dates = []
    if not cashflow_frame.empty:
        event_dates.extend(pd.to_datetime(cashflow_frame["cash_date"].dt.normalize().unique()).tolist())
    if not bond_cashflow_frame.empty:
        event_dates.extend(pd.to_datetime(bond_cashflow_frame["cash_date"].dt.normalize().unique()).tolist())
    timeline = pd.DatetimeIndex(sorted(set(monthly_dates.tolist() + event_dates + [valuation_date.normalize(), last_date.normalize()])))

    rows: list[dict[str, Any]] = []
    for point in timeline:
        cumulative_cash = initial_cash
        if not cashflow_frame.empty:
            cumulative_cash += float(cashflow_frame.loc[cashflow_frame["cash_date"] <= point, "cashflow"].sum())

        bond_securities = 0.0
        if not bond_cashflow_frame.empty:
            for secid, sec_flows in bond_cashflow_frame.groupby("SECID", sort=False):
                remaining = sec_flows[sec_flows["cash_date"] > point].copy()
                if remaining.empty:
                    continue
                terms = ((remaining["cash_date"] - point).dt.days / 365.25).clip(lower=1 / 365.25)
                ytm = float(sec_flows["ytm_pct"].iloc[0]) / 100.0
                discount = np.power(1.0 + max(ytm, 0.0001), terms.to_numpy(dtype=float))
                modeled_value = float(np.sum(remaining["cashflow"].to_numpy(dtype=float) / discount))
                spec = bond_specs.get(secid, {})
                current_value = float(spec.get("current_value", modeled_value))
                modeled_today = float(spec.get("modeled_today", modeled_value))
                initial_days = max(float(spec.get("initial_days", 1.0)), 1.0)
                remaining_days = max(float((remaining["cash_date"].max() - point).days), 0.0)
                adjustment_weight = remaining_days / initial_days
                adjustment = (current_value - modeled_today) * adjustment_weight
                bond_securities += modeled_value + adjustment

        securities_value = static_securities + bond_securities
        rows.append(
            {
                "date": point.date(),
                "cash_rub": cumulative_cash,
                "securities_rub": securities_value,
                "total_rub": cumulative_cash + securities_value,
            }
        )

    result = pd.DataFrame(rows).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return result


def _tax_category_from_event(event_type: Any) -> str:
    label = str(event_type or "").strip()
    if label in TAXABLE_PAYMENT_EVENT_TYPES:
        return "Налоговая база"
    if label in PRINCIPAL_PAYMENT_EVENT_TYPES:
        return "Возврат тела"
    return "Прочее"


def _load_bond_events_for_period(
    row: pd.Series,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    bondization_fetcher: Any,
) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    face_value = _resolve_face_value(row)
    currency = _currency_label(_coalesce_scalar(row.get("CURRENCYID"), row.get("currency")))

    try:
        payload = bondization_fetcher(secid)
        detailed = _bond_events_from_bondization_range(payload, period_start, period_end, face_value, currency)
    except Exception:  # noqa: BLE001
        detailed = pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    synthetic = _bond_events_synthetic_range(row, period_start, period_end, face_value, currency)
    return _merge_bond_event_frames(detailed=detailed, synthetic=synthetic)


def _bond_events_from_bondization_range(
    payload: dict[str, pd.DataFrame],
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    face_value: float,
    currency: str,
) -> pd.DataFrame:
    coupons = payload.get("coupons", pd.DataFrame()).copy()
    amorts = payload.get("amortizations", pd.DataFrame()).copy()
    events: list[pd.DataFrame] = []

    if not coupons.empty and {"coupondate", "value"} <= set(coupons.columns):
        coupons["coupondate"] = pd.to_datetime(coupons["coupondate"], errors="coerce")
        coupons["value"] = pd.to_numeric(coupons["value"], errors="coerce")
        coupon_events = coupons[
            coupons["coupondate"].between(period_start, period_end, inclusive="both")
        ][["coupondate", "value"]].dropna()
        if not coupon_events.empty:
            coupon_events = coupon_events.rename(columns={"coupondate": "cash_date", "value": "per_unit_cashflow"})
            coupon_events["event_type"] = "Купон"
            coupon_events["currency"] = currency
            events.append(coupon_events)

    if not amorts.empty and {"amortdate"} <= set(amorts.columns):
        amorts["amortdate"] = pd.to_datetime(amorts["amortdate"], errors="coerce")
        amorts["value"] = pd.to_numeric(amorts.get("value"), errors="coerce")
        amorts["facevalue"] = pd.to_numeric(amorts.get("facevalue"), errors="coerce")
        amorts["valueprc"] = pd.to_numeric(amorts.get("valueprc"), errors="coerce")
        fallback_value = amorts["facevalue"] * (amorts["valueprc"] / 100.0)
        amorts["per_unit_cashflow"] = amorts["value"].fillna(fallback_value)
        amort_events = amorts[
            amorts["amortdate"].between(period_start, period_end, inclusive="both")
        ][["amortdate", "per_unit_cashflow", "valueprc"]].dropna(subset=["amortdate", "per_unit_cashflow"])
        if not amort_events.empty:
            amort_events = amort_events.rename(columns={"amortdate": "cash_date"})
            amort_events["event_type"] = np.where(
                amort_events["valueprc"].fillna(0) >= 99.0,
                "Погашение",
                np.where(amort_events["per_unit_cashflow"].fillna(0) >= face_value * 0.95, "Погашение", "Амортизация"),
            )
            amort_events["currency"] = currency
            events.append(amort_events[["cash_date", "per_unit_cashflow", "event_type", "currency"]])

    if not events:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    combined = pd.concat(events, ignore_index=True)
    combined["per_unit_cashflow"] = pd.to_numeric(combined["per_unit_cashflow"], errors="coerce")
    combined = combined.dropna(subset=["cash_date", "per_unit_cashflow"])
    combined = combined[combined["per_unit_cashflow"] > 0]
    return combined.sort_values(["cash_date", "event_type"]).reset_index(drop=True)


def _bond_events_synthetic_range(
    row: pd.Series,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    face_value: float,
    currency: str,
) -> pd.DataFrame:
    matdate = pd.to_datetime(row.get("MATDATE"), errors="coerce")
    if pd.isna(matdate):
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    coupon_value = pd.to_numeric(row.get("COUPONVALUE"), errors="coerce")
    if pd.isna(coupon_value) or coupon_value <= 0:
        coupon_percent = pd.to_numeric(row.get("COUPONPERCENT"), errors="coerce")
        coupon_period = pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce")
        if pd.notna(coupon_percent) and pd.notna(coupon_period):
            coupon_value = float(face_value) * (float(coupon_percent) / 100.0) * (float(coupon_period) / 365.25)
        else:
            coupon_value = 0.0

    period_days = int(pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce") or 182)
    period_days = max(period_days, 30)
    next_coupon = pd.to_datetime(row.get("NEXTCOUPON"), errors="coerce")
    if pd.isna(next_coupon):
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    earliest_seed = period_start - pd.Timedelta(days=period_days)
    cursor = next_coupon.normalize()
    for _ in range(600):
        previous = cursor - pd.Timedelta(days=period_days)
        if previous < earliest_seed:
            break
        cursor = previous

    flows: list[dict[str, Any]] = []
    for _ in range(800):
        if cursor > period_end or cursor > matdate:
            break
        if cursor >= period_start and coupon_value > 0:
            flows.append({"cash_date": cursor.normalize(), "per_unit_cashflow": float(coupon_value), "event_type": "Купон", "currency": currency})
        cursor = cursor + pd.Timedelta(days=period_days)

    if period_start <= matdate.normalize() <= period_end:
        flows.append({"cash_date": matdate.normalize(), "per_unit_cashflow": float(face_value), "event_type": "Погашение", "currency": currency})

    if not flows:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    synthetic = pd.DataFrame(flows)
    synthetic = synthetic.drop_duplicates(subset=["cash_date", "event_type", "per_unit_cashflow"])
    synthetic = synthetic.sort_values(["cash_date", "event_type"])
    return synthetic.reset_index(drop=True)


def _load_bond_events(row: pd.Series, valuation_date: pd.Timestamp, bondization_fetcher: Any) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    face_value = _resolve_face_value(row)
    currency = _currency_label(_coalesce_scalar(row.get("CURRENCYID"), row.get("currency")))

    try:
        payload = bondization_fetcher(secid)
        detailed = _future_bond_events_from_bondization(payload, valuation_date, face_value, currency)
    except Exception:  # noqa: BLE001
        detailed = pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    synthetic = _future_bond_events_synthetic(row, valuation_date, face_value, currency)
    return _merge_bond_event_frames(detailed=detailed, synthetic=synthetic)


def _merge_bond_event_frames(*, detailed: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    detailed_frame = detailed.copy()
    synthetic_frame = synthetic.copy()

    if not detailed_frame.empty:
        detailed_frame["source"] = "MOEX bondization"
    if not synthetic_frame.empty:
        synthetic_frame["source"] = "Synthetic fallback"

    if detailed_frame.empty and synthetic_frame.empty:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])
    if detailed_frame.empty:
        return synthetic_frame.sort_values(["cash_date", "event_type"]).reset_index(drop=True)
    if synthetic_frame.empty:
        return detailed_frame.sort_values(["cash_date", "event_type"]).reset_index(drop=True)

    principal_event_types = {"Амортизация", "Погашение"}
    if detailed_frame.get("event_type", pd.Series(dtype="object")).isin(principal_event_types).any():
        synthetic_frame = synthetic_frame[~synthetic_frame["event_type"].isin(principal_event_types)].copy()

    combined = pd.concat([detailed_frame, synthetic_frame], ignore_index=True, sort=False)
    combined["cash_date"] = pd.to_datetime(combined["cash_date"], errors="coerce")
    combined["per_unit_cashflow"] = pd.to_numeric(combined["per_unit_cashflow"], errors="coerce")
    combined = combined.dropna(subset=["cash_date", "per_unit_cashflow"])
    combined = combined[combined["per_unit_cashflow"] > 0]
    combined = combined.sort_values(["cash_date", "event_type", "source"])
    combined = combined.drop_duplicates(subset=["cash_date", "event_type"], keep="first")
    return combined.reset_index(drop=True)


def _future_bond_events_from_bondization(
    payload: dict[str, pd.DataFrame],
    valuation_date: pd.Timestamp,
    face_value: float,
    currency: str,
) -> pd.DataFrame:
    coupons = payload.get("coupons", pd.DataFrame()).copy()
    amorts = payload.get("amortizations", pd.DataFrame()).copy()

    events: list[pd.DataFrame] = []

    if not coupons.empty and {"coupondate", "value"} <= set(coupons.columns):
        coupons["coupondate"] = pd.to_datetime(coupons["coupondate"], errors="coerce")
        coupons["value"] = pd.to_numeric(coupons["value"], errors="coerce")
        coupon_events = coupons[coupons["coupondate"] > valuation_date][["coupondate", "value"]].dropna()
        if not coupon_events.empty:
            coupon_events = coupon_events.rename(columns={"coupondate": "cash_date", "value": "per_unit_cashflow"})
            coupon_events["event_type"] = "Купон"
            coupon_events["currency"] = currency
            events.append(coupon_events)

    if not amorts.empty and {"amortdate"} <= set(amorts.columns):
        amorts["amortdate"] = pd.to_datetime(amorts["amortdate"], errors="coerce")
        amorts["value"] = pd.to_numeric(amorts.get("value"), errors="coerce")
        amorts["facevalue"] = pd.to_numeric(amorts.get("facevalue"), errors="coerce")
        amorts["valueprc"] = pd.to_numeric(amorts.get("valueprc"), errors="coerce")
        fallback_value = amorts["facevalue"] * (amorts["valueprc"] / 100.0)
        amorts["per_unit_cashflow"] = amorts["value"].fillna(fallback_value)
        amort_events = amorts[amorts["amortdate"] > valuation_date][["amortdate", "per_unit_cashflow", "valueprc"]].dropna(subset=["amortdate", "per_unit_cashflow"])
        if not amort_events.empty:
            amort_events = amort_events.rename(columns={"amortdate": "cash_date"})
            amort_events["event_type"] = np.where(
                amort_events["valueprc"].fillna(0) >= 99.0,
                "Погашение",
                np.where(amort_events["per_unit_cashflow"].fillna(0) >= face_value * 0.95, "Погашение", "Амортизация"),
            )
            amort_events["currency"] = currency
            events.append(amort_events[["cash_date", "per_unit_cashflow", "event_type", "currency"]])

    if not events:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    combined = pd.concat(events, ignore_index=True)
    combined["per_unit_cashflow"] = pd.to_numeric(combined["per_unit_cashflow"], errors="coerce")
    combined = combined.dropna(subset=["cash_date", "per_unit_cashflow"])
    combined = combined[combined["per_unit_cashflow"] > 0]
    return combined.sort_values(["cash_date", "event_type"]).reset_index(drop=True)


def _future_bond_events_synthetic(
    row: pd.Series,
    valuation_date: pd.Timestamp,
    face_value: float,
    currency: str,
) -> pd.DataFrame:
    matdate = pd.to_datetime(row.get("MATDATE"), errors="coerce")
    if pd.isna(matdate) or matdate <= valuation_date:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency"])

    coupon_value = pd.to_numeric(row.get("COUPONVALUE"), errors="coerce")
    if pd.isna(coupon_value) or coupon_value <= 0:
        coupon_percent = pd.to_numeric(row.get("COUPONPERCENT"), errors="coerce")
        coupon_period = pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce")
        if pd.notna(coupon_percent) and pd.notna(coupon_period):
            coupon_value = float(face_value) * (float(coupon_percent) / 100.0) * (float(coupon_period) / 365.25)
        else:
            coupon_value = 0.0

    period_days = int(pd.to_numeric(row.get("COUPONPERIOD"), errors="coerce") or 182)
    period_days = max(period_days, 30)
    next_coupon = pd.to_datetime(row.get("NEXTCOUPON"), errors="coerce")
    if pd.isna(next_coupon) or next_coupon <= valuation_date:
        next_coupon = valuation_date + pd.Timedelta(days=period_days)

    flows: list[dict[str, Any]] = []
    cursor = next_coupon
    for _ in range(600):
        if cursor > matdate:
            break
        if coupon_value > 0:
            flows.append({"cash_date": cursor.normalize(), "per_unit_cashflow": float(coupon_value), "event_type": "Купон", "currency": currency})
        cursor = cursor + pd.Timedelta(days=period_days)

    flows.append({"cash_date": matdate.normalize(), "per_unit_cashflow": float(face_value), "event_type": "Погашение", "currency": currency})
    synthetic = pd.DataFrame(flows)
    synthetic = synthetic.drop_duplicates(subset=["cash_date", "event_type", "per_unit_cashflow"])
    synthetic = synthetic.sort_values(["cash_date", "event_type"])
    return synthetic[synthetic["cash_date"] > valuation_date]


def _load_stock_dividend_events(row: pd.Series, valuation_date: pd.Timestamp, dividends_fetcher: Any) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    try:
        dividends = dividends_fetcher(secid)
    except Exception:  # noqa: BLE001
        dividends = pd.DataFrame()

    if dividends.empty or {"registryclosedate", "value"} - set(dividends.columns):
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    data = dividends.copy()
    data["registryclosedate"] = pd.to_datetime(data["registryclosedate"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data[data["registryclosedate"] > valuation_date]
    data = data.dropna(subset=["registryclosedate", "value"])
    if data.empty:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    events = data.rename(columns={"registryclosedate": "cash_date", "value": "per_unit_cashflow"})
    events["event_type"] = "Дивиденд (реестр)"
    events["currency"] = events.get("currencyid", row.get("currency", "RUB")).fillna(row.get("currency", "RUB"))
    events["source"] = "MOEX dividends"
    return events[["cash_date", "per_unit_cashflow", "event_type", "currency", "source"]].sort_values("cash_date")


def _load_stock_dividend_events_for_period(
    row: pd.Series,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    dividends_fetcher: Any,
) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    try:
        dividends = dividends_fetcher(secid)
    except Exception:  # noqa: BLE001
        dividends = pd.DataFrame()

    if dividends.empty or {"registryclosedate", "value"} - set(dividends.columns):
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    data = dividends.copy()
    data["registryclosedate"] = pd.to_datetime(data["registryclosedate"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data[data["registryclosedate"].between(period_start, period_end, inclusive="both")]
    data = data.dropna(subset=["registryclosedate", "value"])
    if data.empty:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    events = data.rename(columns={"registryclosedate": "cash_date", "value": "per_unit_cashflow"})
    events["event_type"] = "Дивиденд (реестр)"
    events["currency"] = events.get("currencyid", row.get("currency", "RUB")).fillna(row.get("currency", "RUB"))
    events["source"] = "MOEX dividends"
    return events[["cash_date", "per_unit_cashflow", "event_type", "currency", "source"]].sort_values("cash_date")


def _infer_sector_from_indices(indices: pd.DataFrame) -> str:
    if indices.empty:
        return "n/a"

    data = indices.copy()
    data["FROM"] = pd.to_datetime(data.get("FROM"), errors="coerce")
    data["TILL"] = pd.to_datetime(data.get("TILL"), errors="coerce")
    today = pd.Timestamp.utcnow().tz_convert(None).normalize()
    active = data[(data["FROM"].isna() | (data["FROM"] <= today)) & (data["TILL"].isna() | (data["TILL"] >= today))].copy()
    if active.empty:
        active = data.copy()

    for _, row in active.iterrows():
        sector = _extract_sector_from_index_text(str(row.get("SHORTNAME", "")), str(row.get("SECID", "")))
        if sector:
            return sector
    return "n/a"


def _extract_sector_from_index_text(shortname: str, secid: str) -> str | None:
    text = f"{shortname} {secid}".strip().lower()
    for needle, sector in SECTOR_KEYWORDS.items():
        if needle in text:
            return sector
    return None


def _build_portfolio_market_map(portfolio: pd.DataFrame) -> pd.DataFrame:
    if portfolio.empty:
        return pd.DataFrame()
    data = portfolio.copy()
    data = data.sort_values("currentValueRub", ascending=False).head(40)
    data["map_label"] = data["POSITION_NAME"].fillna(data["SECID"])
    data["map_meta1"] = data["instrumentType"].fillna("n/a") + " | " + data["portfolio_weight_pct"].map(lambda x: _fmt_percent(x))
    data["map_meta2"] = "P/L " + data["unrealizedPercentPL"].map(lambda x: _fmt_percent(x))
    data["map_size"] = pd.to_numeric(data["currentValueRub"], errors="coerce").fillna(0.0)
    data["map_color"] = data["unrealizedPercentPL"].apply(_pct_to_color)
    data["map_supergroup"] = np.where(
        bond_instrument_mask(data),
        "Облигации",
        np.where(stock_instrument_mask(data), "Акции", "Прочее"),
    )
    data["map_group"] = data["portfolio_bucket"].fillna(data["instrumentType"]).fillna("n/a")
    return data[["map_label", "map_meta1", "map_meta2", "map_size", "map_color", "map_group", "map_supergroup"]]


def _build_bond_market_map(universe: pd.DataFrame) -> pd.DataFrame:
    if universe.empty:
        return pd.DataFrame()
    data = _best_market_rows(universe)
    data = data.sort_values("turnover_rub", ascending=False).head(40).copy()
    data["map_label"] = data.apply(_bond_market_label_from_row, axis=1)
    data["map_meta1"] = data.apply(_bond_market_meta1_from_row, axis=1)
    data["map_meta2"] = data.apply(_bond_market_meta2_from_row, axis=1)
    data["map_size"] = pd.to_numeric(data["turnover_rub"], errors="coerce").fillna(0.0)
    data["map_color"] = data["valuation_signal"].apply(_signal_to_color)
    data["map_group"] = data.apply(_bond_market_group_label, axis=1)
    return data[["map_label", "map_meta1", "map_meta2", "map_size", "map_color", "map_group"]]


def _build_share_market_map(universe: pd.DataFrame) -> pd.DataFrame:
    if universe.empty:
        return pd.DataFrame()
    data = _best_market_rows(universe)
    data = data.sort_values("turnover_rub", ascending=False).head(40).copy()
    data["map_label"] = data["SHORTNAME"].fillna(data["SECID"])
    data["map_meta1"] = data["moex_price"].map(lambda x: f"Цена {_fmt_num(x)}")
    data["map_meta2"] = data["price_change_pct"].map(lambda x: f"День {_fmt_percent(x)}")
    data["map_size"] = pd.to_numeric(data["turnover_rub"], errors="coerce").fillna(0.0)
    data["map_color"] = data["price_change_pct"].apply(_pct_to_color)
    data["map_group"] = data["SECTOR_NAME"].fillna("n/a")
    return data[["map_label", "map_meta1", "map_meta2", "map_size", "map_color", "map_group"]]


def _text_or_empty(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return text


def _bond_market_label_from_row(row: pd.Series) -> str:
    shortname = _text_or_empty(row.get("SHORTNAME_SIGNAL")) or _text_or_empty(row.get("SHORTNAME"))
    secname = _text_or_empty(row.get("SECNAME"))
    secid = _text_or_empty(row.get("SECID"))

    # For very code-like shortnames, prefer a fuller bond name if it still fits on a tile.
    if shortname and " " not in shortname and len(shortname) <= 12 and secname and len(secname) <= 28:
        return secname
    if shortname:
        return shortname
    if secname:
        return secname
    return secid or "n/a"


def _bond_market_meta1_from_row(row: pd.Series) -> str:
    rating = _text_or_empty(row.get("rating"))
    if not rating:
        rating = "NR"
    return f"{rating} | YTM {_fmt_percent(pd.to_numeric(row.get('ytm_pct'), errors='coerce'))}"


def _bond_market_meta2_from_row(row: pd.Series) -> str:
    signal = _text_or_empty(row.get("valuation_signal")) or "Нет оценки"
    gap = pd.to_numeric(row.get("yield_gap_bps"), errors="coerce")
    if pd.isna(gap):
        return signal
    return f"{signal} | gap {_fmt_num(gap)}"


def _bond_market_group_label(row: pd.Series | Any) -> str:
    if isinstance(row, pd.Series):
        return format_bond_group_label(
            row.get("SMARTLAB_SECTION"),
            bond_type=row.get("BONDTYPE"),
            issuer_type=row.get("issuer_type"),
            secid=row.get("SECID"),
        )
    return format_bond_group_label(row)


def _best_market_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "SECID" not in df.columns:
        return df.copy()
    data = df.copy()
    data["turnover_rub"] = pd.to_numeric(data.get("turnover_rub"), errors="coerce").fillna(-1.0)
    board_col = data.get("BOARDID", pd.Series(index=data.index, dtype="object")).fillna("").astype(str)
    primary_rank = board_col.isin(["TQBR", "TQOB", "SPEQ"]).astype(int)
    data["primary_rank"] = primary_rank
    data = data.sort_values(["SECID", "primary_rank", "turnover_rub"], ascending=[True, False, False])
    return data.drop_duplicates(subset=["SECID"], keep="first")


def _render_market_map_tiles(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("Нет данных для карты.")
        return

    data = df.copy()
    data["map_group"] = data.get("map_group", pd.Series(index=data.index, dtype="object")).fillna("Все")
    data["map_size"] = pd.to_numeric(data["map_size"], errors="coerce").fillna(0.0)
    data = data[data["map_size"] > 0].copy()
    if data.empty:
        st.info("Нет данных для карты.")
        return

    total_size = float(data["map_size"].sum())
    supergroups = data.get("map_supergroup")
    if supergroups is not None and supergroups.fillna("").astype(str).nunique() > 1:
        data["map_supergroup"] = supergroups.fillna("Рынок").astype(str)
        super_order = (
            data.groupby("map_supergroup", dropna=False)["map_size"].sum().sort_values(ascending=False).reset_index()
        )
        super_rects = _binary_treemap(super_order["map_size"].tolist(), 0.0, 0.0, 100.0, 100.0)
        group_blocks: list[str] = []
        for idx, super_row in super_order.iterrows():
            super_name = str(super_row["map_supergroup"] or "Рынок")
            super_total = float(super_row["map_size"])
            rect = super_rects[idx]
            if rect["w"] <= 0 or rect["h"] <= 0:
                continue
            super_items = data[data["map_supergroup"].eq(super_name)].copy()
            super_share = super_total / max(total_size, 1.0) * 100.0
            group_blocks.append(
                "<div class='market-supergroup' "
                f"style='left:{rect['x']:.4f}%; top:{rect['y']:.4f}%; width:{rect['w']:.4f}%; height:{rect['h']:.4f}%;'>"
                f"<div class='market-supergroup-header'>{html.escape(super_name.upper())} "
                f"<span class='market-group-share'>{_fmt_percent(super_share)}</span></div>"
                f"<div class='market-supergroup-body'>{_build_market_group_blocks(super_items, super_total)}</div>"
                "</div>"
            )
        market_html = "".join(group_blocks)
    else:
        market_html = _build_market_group_blocks(data, total_size)

    html_block = """
    <style>
    .market-canvas {position:relative; width:100%; height:760px; background:#0f1115; border-radius:14px; overflow:hidden;}
    .market-supergroup {position:absolute; box-sizing:border-box; border:2px solid #0f1115; overflow:hidden;}
    .market-supergroup-header {height:24px; background:#090b0f; color:#f7fafc; font-size:13px; font-weight:800; line-height:24px; padding:0 10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .market-supergroup-body {position:relative; width:100%; height:calc(100% - 24px); background:#0f1115;}
    .market-group {position:absolute; box-sizing:border-box; border:1px solid #0f1115; overflow:hidden;}
    .market-group-header {height:22px; background:#1c1f26; color:#f1f4f8; font-size:12px; font-weight:700; line-height:22px; padding:0 8px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .market-group-share {font-weight:500; opacity:0.8;}
    .market-group-body {position:relative; width:100%; height:calc(100% - 22px); background:#101316;}
    .market-tile {position:absolute; box-sizing:border-box; border:1px solid rgba(15,17,21,0.95); color:#ffffff; padding:8px 10px; overflow:hidden;}
    .market-title {font-weight:700; line-height:1.05; margin-bottom:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .market-meta {line-height:1.2; opacity:0.95; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    </style>
    <div class='market-canvas'>
    """ + market_html + "</div>"
    st.markdown(html_block, unsafe_allow_html=True)


def _build_market_group_blocks(data: pd.DataFrame, parent_total: float) -> str:
    if data.empty:
        return ""

    group_order = (
        data.groupby("map_group", dropna=False)["map_size"].sum().sort_values(ascending=False).reset_index()
    )
    group_rects = _binary_treemap(group_order["map_size"].tolist(), 0.0, 0.0, 100.0, 100.0)

    group_blocks: list[str] = []
    for idx, group_row in group_order.iterrows():
        group_name = str(group_row["map_group"] or "n/a")
        group_total = float(group_row["map_size"])
        rect = group_rects[idx]
        if rect["w"] <= 0 or rect["h"] <= 0:
            continue

        group_items = data[data["map_group"].astype(str).eq(group_name)].sort_values("map_size", ascending=False).copy()
        item_rects = _binary_treemap(group_items["map_size"].tolist(), 0.0, 0.0, 100.0, 100.0)
        content_height = max(rect["h"] * 0.9, 1.0)
        group_share = group_total / max(parent_total, 1.0) * 100.0

        tile_blocks: list[str] = []
        for item_idx, (_, item_row) in enumerate(group_items.iterrows()):
            item_rect = item_rects[item_idx]
            tile_area = (rect["w"] * item_rect["w"] / 100.0) * (content_height * item_rect["h"] / 100.0)
            title_size = min(38.0, max(12.0, math.sqrt(max(tile_area, 1.0)) * 1.1))
            meta_size = min(22.0, max(10.0, title_size * 0.45))
            label = html.escape(str(item_row.get("map_label", "n/a")))
            meta1 = html.escape(str(item_row.get("map_meta1", "")))
            meta2 = html.escape(str(item_row.get("map_meta2", "")))
            color = str(item_row.get("map_color", "#dfe7e2"))
            meta_html = ""
            if tile_area >= 30:
                meta_html += f"<div class='market-meta' style='font-size:{meta_size:.1f}px'>{meta1}</div>"
            if tile_area >= 70:
                meta_html += f"<div class='market-meta' style='font-size:{meta_size:.1f}px'>{meta2}</div>"
            tile_blocks.append(
                "<div class='market-tile' "
                f"style='left:{item_rect['x']:.4f}%; top:{item_rect['y']:.4f}%; width:{item_rect['w']:.4f}%; height:{item_rect['h']:.4f}%; background:{color};'>"
                f"<div class='market-title' style='font-size:{title_size:.1f}px'>{label}</div>"
                f"{meta_html}"
                "</div>"
            )

        group_blocks.append(
            "<div class='market-group' "
            f"style='left:{rect['x']:.4f}%; top:{rect['y']:.4f}%; width:{rect['w']:.4f}%; height:{rect['h']:.4f}%;'>"
            f"<div class='market-group-header'>{html.escape(group_name)} "
            f"<span class='market-group-share'>{_fmt_percent(group_share)}</span></div>"
            f"<div class='market-group-body'>{''.join(tile_blocks)}</div>"
            "</div>"
        )
    return "".join(group_blocks)


def _binary_treemap(sizes: list[float], x: float, y: float, w: float, h: float) -> list[dict[str, float]]:
    if not sizes:
        return []

    normalized = [max(float(size), 0.0) for size in sizes]
    total = sum(normalized)
    if total <= 0:
        return [{"x": x, "y": y, "w": w, "h": h} for _ in normalized]

    rects: list[dict[str, float] | None] = [None] * len(normalized)

    def _split(indices: list[int], left: float, top: float, width: float, height: float) -> None:
        if not indices:
            return
        if len(indices) == 1:
            rects[indices[0]] = {"x": left, "y": top, "w": width, "h": height}
            return

        subtotal = sum(normalized[index] for index in indices)
        if subtotal <= 0:
            chunk = width / len(indices) if width >= height else height / len(indices)
            for offset, index in enumerate(indices):
                if width >= height:
                    rects[index] = {"x": left + offset * chunk, "y": top, "w": chunk, "h": height}
                else:
                    rects[index] = {"x": left, "y": top + offset * chunk, "w": width, "h": chunk}
            return

        target = subtotal / 2.0
        running = 0.0
        split_at = 1
        for offset, index in enumerate(indices, start=1):
            running += normalized[index]
            split_at = offset
            if running >= target:
                break

        split_at = min(max(split_at, 1), len(indices) - 1)
        first = indices[:split_at]
        second = indices[split_at:]
        first_total = sum(normalized[index] for index in first)
        ratio = first_total / subtotal if subtotal > 0 else 0.5

        if width >= height:
            first_width = width * ratio
            _split(first, left, top, first_width, height)
            _split(second, left + first_width, top, width - first_width, height)
        else:
            first_height = height * ratio
            _split(first, left, top, width, first_height)
            _split(second, left, top + first_height, width, height - first_height)

    _split(list(range(len(normalized))), x, y, w, h)
    return [rect for rect in rects if rect is not None]


def _resolve_face_value(row: pd.Series) -> float:
    for key in ("FACEVALUEONSETTLEDATE", "FACEVALUE", "faceValue"):
        value = pd.to_numeric(row.get(key), errors="coerce")
        if pd.notna(value) and float(value) > 0:
            return float(value)
    return 1000.0


def _first_not_null(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [column for column in columns if column in df.columns]
    if not existing:
        return pd.Series(pd.NA, index=df.index)
    return df[existing].bfill(axis=1).iloc[:, 0]


def _coalesce_scalar(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except TypeError:
            pass
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _currency_label(value: Any) -> str:
    return format_currency_label(value)


def _smartlab_section_label(value: Any) -> str:
    return format_smartlab_section_label(value)


def _signal_to_color(value: Any) -> str:
    text = str(value or "").strip().lower()
    if "недооцен" in text:
        return "#b8e3c5"
    if "переоцен" in text:
        return "#f1c2bc"
    return "#dce6e2"


def _pct_to_color(value: Any) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "#dce6e2"
    clipped = max(min(float(number), 12.0), -12.0)
    if clipped >= 0:
        intensity = int(210 - clipped / 12.0 * 70)
        return f"rgb({intensity}, 232, {intensity})"
    intensity = int(215 - abs(clipped) / 12.0 * 70)
    return f"rgb(242, {intensity}, {intensity})"


def _fmt_percent(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.2f}%"


def _fmt_days(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.0f} дн."


def _fmt_num(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:,.2f}"


if __name__ == "__main__":
    main()
