from __future__ import annotations

import html
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from bond_analyzer.analytics import RATING_SCALE, enrich_bonds_dataframe
from bond_analyzer.bcs_client import BcsApiError, BcsTradeApiClient
from bond_analyzer.codex_cli import (
    CodexCliError,
    get_codex_cli_status,
    login_codex_with_api_key,
    run_codex_financial_analysis,
)
from bond_analyzer.dcf import DCF_DEFAULT_GAP_THRESHOLD_PCT, run_dcf_valuation
from bond_analyzer.moex_client import IssApiError, MoexIssClient
from bond_analyzer.secure_store import load_bcs_credentials
from bond_analyzer.smartlab_cache import load_smartlab_ratings_cache


ROOT_DIR = Path(__file__).resolve().parents[1]


DISPLAY_COLUMNS = {
    "SECID": "Тикер",
    "POSITION_NAME": "Название",
    "instrumentType": "Тип инструмента",
    "portfolio_bucket": "Корзина",
    "SMARTLAB_SECTION": "Категория Smart-Lab",
    "SECTOR_NAME": "Сектор",
    "rating": "Рейтинг",
    "quantity": "Количество",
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
    "portfolio_weight_pct",
    "currentValueRub",
    "unrealizedPL",
    "ytm_pct",
    "duration_days",
    "yield_gap_bps",
    "valuation_signal",
    "next_payment_date",
    "next_payment_total",
    "dcf_gap_pct",
    "dcf_signal",
]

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
    "quantity": "Количество бумаг в позиции.",
    "currentValueRub": "Текущая стоимость позиции в RUB по данным BCS.",
    "balanceValueRub": "Стоимость входа/балансовая стоимость позиции в RUB.",
    "portfolio_weight_pct": "Вес позиции в общем портфеле, %. ",
    "unrealizedPL": "Нереализованный финансовый результат в RUB.",
    "unrealizedPercentPL": "Нереализованный финансовый результат в процентах.",
    "currency": "Валюта инструмента или денежного остатка.",
    "ytm_pct": "Текущая доходность облигации к расчетной дате MOEX, % годовых.",
    "duration_days": "Дюрация/срок до расчетной даты в днях.",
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


@st.cache_data(ttl=60)
def load_bcs_portfolio_snapshot() -> pd.DataFrame:
    client = BcsTradeApiClient.from_secure_store()
    return client.fetch_portfolio_snapshot()


@st.cache_data(ttl=86400)
def load_bcs_stock_metadata(tickers: tuple[str, ...]) -> pd.DataFrame:
    client = BcsTradeApiClient.from_secure_store()
    return client.fetch_stock_metadata_by_tickers(list(tickers))


@st.cache_data(ttl=600)
def load_bonds_snapshot() -> pd.DataFrame:
    return MoexIssClient().fetch_bonds_snapshot()


@st.cache_data(ttl=600)
def load_shares_snapshot() -> pd.DataFrame:
    return MoexIssClient().fetch_shares_snapshot()


@st.cache_data(ttl=600)
def load_zcyc_snapshot() -> pd.DataFrame:
    return MoexIssClient().fetch_zcyc_securities()


@st.cache_data(ttl=86400)
def load_bondization(secid: str) -> dict[str, pd.DataFrame]:
    return MoexIssClient().fetch_bondization(secid)


@st.cache_data(ttl=86400)
def load_security_dividends(secid: str) -> pd.DataFrame:
    return MoexIssClient().fetch_security_dividends(secid)


@st.cache_data(ttl=86400)
def load_security_indices(secid: str) -> pd.DataFrame:
    return MoexIssClient().fetch_security_indices(secid)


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
    st.set_page_config(page_title="BCS Portfolio", page_icon=":briefcase:", layout="wide")
    title_slot = st.empty()
    title_slot.title("Анализ счета в БКС")
    st.caption("Текущий срез портфеля из BCS API. Это snapshot позиций и денежных остатков, а не история операций.")

    creds = load_bcs_credentials()
    if creds is None:
        st.warning("BCS token не найден в secure storage. Добавьте токен и откройте страницу снова.")
        return

    action_col1, action_col2 = st.columns([1, 3])
    if action_col1.button("Обновить портфель BCS"):
        load_bcs_portfolio_snapshot.clear()
        st.rerun()
    action_col2.caption("Источники анализа: BCS portfolio endpoint + MOEX ISS + Smart-Lab cache для рейтингов.")

    try:
        with st.spinner("Загрузка портфеля BCS..."):
            portfolio_raw = load_bcs_portfolio_snapshot()
    except BcsApiError as err:
        st.error(str(err))
        return

    if portfolio_raw.empty:
        st.info("BCS API вернул пустой портфель.")
        return

    accounts = sorted(portfolio_raw["account"].dropna().astype(str).unique().tolist())
    account_label = ""
    if accounts:
        account_label = accounts[0] if len(accounts) == 1 else ", ".join(accounts)
        title_slot.title(f"Анализ счета #{account_label} в БКС")

    portfolio_filtered = portfolio_raw.copy()

    cash = portfolio_filtered[portfolio_filtered["type"].astype(str).eq("moneyLimit")].copy()
    positions = portfolio_filtered[portfolio_filtered["type"].astype(str).eq("depoLimit")].copy()

    if positions.empty and cash.empty:
        st.info("В выбранных счетах нет позиций.")
        return

    positions = _prepare_portfolio_positions(positions)

    try:
        with st.spinner("Загрузка рынка MOEX для анализа портфеля..."):
            bond_universe = load_analyzed_bond_universe()
            share_universe = load_prepared_share_universe()
    except IssApiError as err:
        st.error(str(err))
        return

    bond_positions = positions[positions["instrumentType"].astype(str).eq("BONDS")].copy()
    stock_positions = positions[positions["instrumentType"].astype(str).eq("STOCK")].copy()
    other_positions = positions[~positions["instrumentType"].astype(str).isin(["BONDS", "STOCK"])].copy()

    stock_sector_meta = pd.DataFrame()
    stock_tickers = tuple(sorted(stock_positions["SECID"].dropna().astype(str).unique().tolist()))
    if stock_tickers:
        try:
            stock_sector_meta = load_bcs_stock_metadata(stock_tickers)
        except BcsApiError:
            stock_sector_meta = pd.DataFrame()

    bond_portfolio = _attach_universe_to_positions(bond_positions, bond_universe)
    stock_portfolio = _attach_universe_to_positions(stock_positions, share_universe)
    stock_portfolio = _enrich_stock_portfolio(stock_portfolio, stock_sector_meta)
    other_portfolio = _prepare_other_portfolio(other_positions)

    total_securities_value = float(positions["currentValueRub"].sum())
    total_cash_value = float(pd.to_numeric(cash.get("currentValueRub"), errors="coerce").fillna(0).sum())
    total_portfolio_value = total_securities_value + total_cash_value
    total_bond_value = float(bond_positions["currentValueRub"].sum())
    total_stock_value = float(stock_positions["currentValueRub"].sum())
    total_other_value = float(other_positions["currentValueRub"].sum())
    total_pl = float(positions["unrealizedPL"].sum())

    portfolio = pd.concat([bond_portfolio, stock_portfolio, other_portfolio], ignore_index=True, sort=False)
    portfolio = _finalize_portfolio(portfolio, total_portfolio_value)
    bond_portfolio = portfolio[portfolio["instrumentType"].astype(str).eq("BONDS")].copy()
    stock_portfolio = portfolio[portfolio["instrumentType"].astype(str).eq("STOCK")].copy()

    horizon_days = st.slider("Горизонт списка выплат, дней", min_value=30, max_value=1095, value=365, step=30)
    upcoming_payments = _build_upcoming_payments(
        bond_portfolio=bond_portfolio,
        stock_portfolio=stock_portfolio,
        bondization_fetcher=load_bondization,
        dividends_fetcher=load_security_dividends,
        horizon_days=horizon_days,
    )
    payment_summary = _next_payment_by_security(upcoming_payments)
    if not payment_summary.empty:
        portfolio = portfolio.merge(payment_summary, on="SECID", how="left")
        bond_portfolio = portfolio[portfolio["instrumentType"].astype(str).eq("BONDS")].copy()
        stock_portfolio = portfolio[portfolio["instrumentType"].astype(str).eq("STOCK")].copy()

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Всего позиций", f"{len(positions):,}")
    metric2.metric("Стоимость портфеля, RUB", _fmt_num(total_portfolio_value))
    metric3.metric("Денежные остатки, RUB", _fmt_num(total_cash_value))
    metric4.metric("Нереализованный P/L, RUB", _fmt_num(total_pl))

    metric5, metric6, metric7, metric8 = st.columns(4)
    metric5.metric("Облигации, RUB", _fmt_num(total_bond_value))
    metric6.metric("Акции, RUB", _fmt_num(total_stock_value))
    metric7.metric("Прочие бумаги, RUB", _fmt_num(total_other_value))
    metric8.metric("Средневзвешенная YTM", _fmt_percent(_weighted_average(bond_portfolio, "ytm_pct", "currentValueRub")))

    metric9, metric10, metric11, metric12 = st.columns(4)
    metric9.metric("Средневзвешенная дюрация", _fmt_days(_weighted_average(bond_portfolio, "duration_days", "currentValueRub")))
    metric10.metric("Bond gap, б.п.", _fmt_num(_weighted_average(bond_portfolio, "yield_gap_bps", "currentValueRub")))
    metric11.metric("Недооценены по fair", f"{bond_portfolio['valuation_signal'].eq('Недооценена').sum():,}")
    metric12.metric("Средний рейтинг облигаций", _weighted_rating_label(bond_portfolio))

    asset_mix = _build_asset_mix(total_bond_value, total_stock_value, total_other_value, total_cash_value, total_portfolio_value)
    portfolio_diagnostics = _build_portfolio_diagnostics(
        portfolio=portfolio,
        bond_portfolio=bond_portfolio,
        total_portfolio_value=total_portfolio_value,
        total_cash_value=total_cash_value,
    )

    bucket_alloc = _group_weights(portfolio, "portfolio_bucket").rename(
        columns={"portfolio_bucket": "Корзина", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
    )
    rating_alloc = _group_weights(bond_portfolio, "rating").rename(
        columns={"rating": "Рейтинг", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
    )
    sector_alloc = _group_weights(stock_portfolio, "SECTOR_NAME").rename(
        columns={"SECTOR_NAME": "Сектор", "currentValueRub": "Стоимость, RUB", "weight_pct": "Вес, %"}
    )
    top_positions = (
        portfolio[["POSITION_NAME", "instrumentType", "currentValueRub", "portfolio_weight_pct", "unrealizedPL"]]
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

    eval_col1, eval_col2, eval_col3 = st.columns(3)
    eval_col1.subheader("Структура портфеля")
    eval_col1.dataframe(asset_mix, use_container_width=True, hide_index=True)
    eval_col2.subheader("Диагностика")
    eval_col2.dataframe(portfolio_diagnostics, use_container_width=True, hide_index=True)
    eval_col3.subheader("Топ-позиции")
    eval_col3.dataframe(top_positions, use_container_width=True, hide_index=True)

    alloc_col1, alloc_col2, alloc_col3 = st.columns(3)
    alloc_col1.subheader("Корзины портфеля")
    alloc_col1.dataframe(bucket_alloc, use_container_width=True, hide_index=True)
    alloc_col2.subheader("Рейтинги облигаций")
    alloc_col2.dataframe(rating_alloc, use_container_width=True, hide_index=True)
    alloc_col3.subheader("Секторы акций")
    alloc_col3.dataframe(sector_alloc, use_container_width=True, hide_index=True)

    cash_summary = _build_cash_summary(cash)
    if not cash_summary.empty:
        with st.expander("Денежные остатки", expanded=False):
            st.dataframe(
                cash_summary.rename(columns={"currency": "Валюта", "currentValueRub": "Стоимость, RUB", "quantity": "Количество"}),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Ближайшие выплаты")
    st.caption("Для облигаций показываются купоны, амортизация и погашение. Для акций MOEX в публичном ISS дает дату закрытия реестра, если дивиденд уже объявлен.")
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
        pay_col2.dataframe(
            _build_payment_calendar(upcoming_payments),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Карта рынка")
    map_mode = st.radio(
        "Режим карты",
        options=["Портфель", "Облигации MOEX", "Акции MOEX"],
        horizontal=True,
    )
    if map_mode == "Портфель":
        st.caption("Размер плитки = стоимость позиции в портфеле. Сначала карта делится на Облигации / Акции / Прочее, внутри них позиции объединяются по категориям. Цвет = текущий P/L позиции.")
        _render_market_map_tiles(_build_portfolio_market_map(portfolio))
    elif map_mode == "Облигации MOEX":
        st.caption("Размер плитки = оборот MOEX. Группы = категории облигаций. Цвет = fair-сигнал по mispricing.")
        _render_market_map_tiles(_build_bond_market_map(bond_universe))
    else:
        st.caption("Размер плитки = оборот MOEX. Группы = секторы акций. Цвет = изменение цены за день.")
        _render_market_map_tiles(_build_share_market_map(share_universe))

    dcf_signature = tuple(sorted(bond_portfolio["SECID"].dropna().astype(str).unique().tolist()))
    dcf_target = bond_portfolio.dropna(subset=["BOARDID"]).drop_duplicates(subset=["SECID", "BOARDID"]).copy()
    dcf_results = pd.DataFrame()
    dcf_meta: dict[str, Any] = {}
    run_dcf_clicked = st.button("Запустить DCF по портфелю", disabled=dcf_target.empty)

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
                universe_df=bond_universe,
                target_df=dcf_target,
                zcyc_df=zcyc,
                bondization_fetcher=load_bondization,
                use_detailed_cashflows=True,
                recovery_rate=0.4,
                gap_threshold_pct=float(DCF_DEFAULT_GAP_THRESHOLD_PCT),
                progress_callback=_update_dcf_progress,
            )
            st.session_state["portfolio_dcf_signature"] = dcf_signature
            st.session_state["portfolio_dcf_results"] = dcf_results.copy()
            st.session_state["portfolio_dcf_meta"] = dict(dcf_meta)
        except IssApiError as err:
            st.warning(f"Не удалось получить данные для DCF: {err}")
        except Exception as err:  # noqa: BLE001
            st.warning(f"Ошибка расчета DCF по портфелю: {err}")
        finally:
            progress_bar.empty()
            progress_text.empty()

    stored_signature = st.session_state.get("portfolio_dcf_signature")
    stored_results = st.session_state.get("portfolio_dcf_results")
    if stored_signature == dcf_signature and isinstance(stored_results, pd.DataFrame):
        dcf_results = stored_results.copy()
        dcf_meta = dict(st.session_state.get("portfolio_dcf_meta", {}))

    if not dcf_results.empty:
        portfolio = portfolio.merge(dcf_results, on=["SECID", "BOARDID"], how="left")
        portfolio = _add_signal_annotation_columns(portfolio)
        portfolio["POSITION_NAME"] = portfolio.apply(_position_name_from_row, axis=1)
        bond_portfolio = portfolio[portfolio["instrumentType"].astype(str).eq("BONDS")].copy()
        dcf_metric_col1, dcf_metric_col2, dcf_metric_col3 = st.columns(3)
        dcf_metric_col1.metric("DCF рассчитан", f"{int(dcf_meta.get('processed_count', len(dcf_results))):,}")
        dcf_metric_col2.metric("Недооценены по DCF", f"{bond_portfolio['dcf_signal'].eq('Недооценена (DCF)').sum():,}")
        dcf_metric_col3.metric("Средневзвешенный DCF gap", _fmt_num(_weighted_average(bond_portfolio, "dcf_gap_pct", "currentValueRub")))
        st.caption(
            f"DCF портфеля: кривая {dcf_meta.get('curve_source', 'n/a')}, "
            f"дата {dcf_meta.get('curve_trade_date', 'n/a')}, "
            f"потоков {dcf_meta.get('parallel_workers', 1)}."
        )

    st.subheader("Позиции")
    selected_columns = st.multiselect(
        "Столбцы",
        options=[key for key in DISPLAY_COLUMNS if key in portfolio.columns],
        default=[col for col in DEFAULT_DISPLAY_COLUMNS if col in portfolio.columns],
        format_func=lambda key: DISPLAY_COLUMNS.get(key, key),
    )
    if not selected_columns:
        st.warning("Выберите хотя бы один столбец.")
        return

    view = portfolio[selected_columns].copy()
    if "next_payment_date" in view.columns:
        view["next_payment_date"] = pd.to_datetime(view["next_payment_date"], errors="coerce").dt.date
    view = view.rename(columns=DISPLAY_COLUMNS)
    st.dataframe(view, use_container_width=True, hide_index=True)

    agent_export = _build_agent_export(
        portfolio=portfolio,
        upcoming_payments=upcoming_payments,
        cash_summary=cash_summary,
        asset_mix=asset_mix,
        diagnostics=portfolio_diagnostics,
        accounts=accounts,
        dcf_meta=dcf_meta,
    )
    csv_text = view.to_csv(index=False)
    agent_csv_text = agent_export.to_csv(index=False)
    csv = csv_text.encode("utf-8-sig")
    agent_csv = agent_csv_text.encode("utf-8-sig")
    export_col1, export_col2 = st.columns(2)
    export_col1.download_button(
        label="Скачать позиции CSV",
        data=csv,
        file_name=f"bcs_portfolio_{date.today().isoformat()}.csv",
        mime="text/csv",
    )
    export_col2.download_button(
        label="Скачать CSV для ИИ",
        data=agent_csv,
        file_name=f"bcs_portfolio_agent_{date.today().isoformat()}.csv",
        mime="text/csv",
        help="Единый CSV с секциями summary, positions, payments, cash, asset_mix, diagnostics и dcf_meta.",
    )

    st.subheader("Codex CLI")
    auth_required = bool(st.session_state.get("portfolio_codex_auth_required", False))
    codex_status = load_codex_cli_status_cached()
    if not codex_status.get("available"):
        st.warning(codex_status.get("status_text", "Codex CLI не найден."))
    else:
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
                st.caption("Codex CLI использует ChatGPT login или OpenAI API key. Логин/пароль не поддерживаются.")
                if auth_required:
                    st.warning("Перед отправкой CSV нужна авторизация Codex CLI.")
                api_key = st.text_input("OpenAI API key", type="password", key="codex_cli_api_key")
                auth_col1, auth_col2 = st.columns([1, 2])
                if auth_col1.button("Сохранить API key в Codex CLI"):
                    try:
                        login_codex_with_api_key(api_key)
                    except CodexCliError as err:
                        st.error(str(err))
                    else:
                        st.session_state["portfolio_codex_auth_required"] = False
                        load_codex_cli_status_cached.clear()
                        st.rerun()
                auth_col2.code("codex login --device-auth", language="bash")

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
        if st.button("Проанализировать CSV через Codex CLI", disabled=not codex_status.get("available")):
            try:
                live_status = get_codex_cli_status()
                load_codex_cli_status_cached.clear()
                if not live_status.available:
                    st.session_state["portfolio_codex_auth_required"] = False
                    st.warning(live_status.status_text or "Codex CLI не найден.")
                    st.rerun()
                if not live_status.authenticated:
                    st.session_state["portfolio_codex_auth_required"] = True
                    st.warning("Codex CLI не авторизован. Откройте блок авторизации.")
                    st.rerun()
                st.session_state["portfolio_codex_auth_required"] = False
                with st.spinner("Codex CLI анализирует CSV-отчет портфеля..."):
                    result = run_codex_financial_analysis(
                        csv_text=agent_csv_text,
                        workdir=ROOT_DIR,
                        account_ref=account_label,
                        extra_instructions=extra_prompt,
                        model=model_name or None,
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


def _prepare_portfolio_positions(df: pd.DataFrame) -> pd.DataFrame:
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


def _prepare_other_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    data = df.copy()
    data["portfolio_bucket"] = data["instrumentType"].fillna("n/a")
    data["currency"] = data.get("currency", pd.Series(index=data.index, dtype="object")).apply(_currency_label)
    data["POSITION_NAME"] = data.apply(_position_name_from_row, axis=1)
    return data


def _attach_universe_to_positions(positions: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    if positions.empty:
        return positions.copy()
    if universe.empty:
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


def _enrich_stock_portfolio(df: pd.DataFrame, stock_meta: pd.DataFrame | None = None) -> pd.DataFrame:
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

    data["instrumentType"] = _first_not_null(data, ["instrumentType", "instrumentType_x", "instrumentType_y", "instrumentType_ISS"]).fillna("STOCK")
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
            indices = load_security_indices(secid)
        except IssApiError:
            indices = pd.DataFrame()
        sector = _infer_sector_from_indices(indices)
        if sector and sector != "n/a":
            data.loc[data["SECID"].eq(secid), "SECTOR_NAME"] = sector
            data.loc[data["SECID"].eq(secid), "SECTOR_SOURCE"] = "MOEX indices"

    data["portfolio_bucket"] = data["SECTOR_NAME"].fillna("Акции / без сектора")
    return data


def _finalize_portfolio(df: pd.DataFrame, total_portfolio_value: float) -> pd.DataFrame:
    data = df.copy()
    data["currency"] = data.get("currency", pd.Series(index=data.index, dtype="object")).apply(_currency_label)
    if "SMARTLAB_SECTION" in data.columns:
        data["SMARTLAB_SECTION"] = data["SMARTLAB_SECTION"].apply(_smartlab_section_label)
    else:
        data["SMARTLAB_SECTION"] = pd.NA

    if "portfolio_bucket" not in data.columns:
        data["portfolio_bucket"] = pd.NA
    bond_bucket = data["instrumentType"].astype(str).eq("BONDS")
    data.loc[bond_bucket, "portfolio_bucket"] = data.loc[bond_bucket, "SMARTLAB_SECTION"].fillna("Bond / n/a")
    data["portfolio_bucket"] = data["portfolio_bucket"].fillna(data["instrumentType"].fillna("n/a"))
    data["portfolio_weight_pct"] = data["currentValueRub"] / max(total_portfolio_value, 1.0) * 100.0
    data["POSITION_NAME"] = data.apply(_position_name_from_row, axis=1)
    return data


def _position_name_from_row(row: pd.Series) -> str:
    for key in ("SHORTNAME_SIGNAL", "SHORTNAME", "displayName", "SECNAME", "SECID"):
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return "n/a"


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


def _build_cash_summary(cash: pd.DataFrame) -> pd.DataFrame:
    if cash.empty:
        return pd.DataFrame()
    frame = cash.copy()
    frame["currency"] = frame["currency"].apply(_currency_label)
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["currentValueRub"] = pd.to_numeric(frame["currentValueRub"], errors="coerce")
    summary = frame.groupby("currency", as_index=False)[["quantity", "currentValueRub"]].sum()
    return summary.sort_values("currentValueRub", ascending=False)


def _numeric_sum(values: Any) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    if isinstance(numeric, pd.Series):
        return float(numeric.fillna(0).sum())
    if pd.isna(numeric):
        return 0.0
    return float(numeric)


def _slice_by_instrument(df: pd.DataFrame, instrument_type: str) -> pd.DataFrame:
    if df.empty or "instrumentType" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    mask = df["instrumentType"].astype(str).eq(instrument_type)
    return df.loc[mask].copy()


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
    bond_portfolio = _slice_by_instrument(portfolio, "BONDS")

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
            "value": int(len(_slice_by_instrument(portfolio, "STOCK"))),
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
        item["POSITION_NAME"] = _position_name_from_row(row)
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
        item["POSITION_NAME"] = _position_name_from_row(row)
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


def _load_bond_events(row: pd.Series, valuation_date: pd.Timestamp, bondization_fetcher: Any) -> pd.DataFrame:
    secid = str(row.get("SECID", "")).strip()
    if not secid:
        return pd.DataFrame(columns=["cash_date", "per_unit_cashflow", "event_type", "currency", "source"])

    face_value = _resolve_face_value(row)
    currency = _currency_label(row.get("CURRENCYID") or row.get("currency"))

    try:
        payload = bondization_fetcher(secid)
        detailed = _future_bond_events_from_bondization(payload, valuation_date, face_value, currency)
        if not detailed.empty:
            detailed["source"] = "MOEX bondization"
            return detailed
    except Exception:  # noqa: BLE001
        pass

    synthetic = _future_bond_events_synthetic(row, valuation_date, face_value, currency)
    if synthetic.empty:
        return synthetic
    synthetic["source"] = "Synthetic fallback"
    return synthetic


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
        data["instrumentType"].astype(str).eq("BONDS"),
        "Облигации",
        np.where(data["instrumentType"].astype(str).eq("STOCK"), "Акции", "Прочее"),
    )
    data["map_group"] = data["portfolio_bucket"].fillna(data["instrumentType"]).fillna("n/a")
    return data[["map_label", "map_meta1", "map_meta2", "map_size", "map_color", "map_group", "map_supergroup"]]


def _build_bond_market_map(universe: pd.DataFrame) -> pd.DataFrame:
    if universe.empty:
        return pd.DataFrame()
    data = _best_market_rows(universe)
    data = data.sort_values("turnover_rub", ascending=False).head(40).copy()
    data["map_label"] = data["SHORTNAME"].fillna(data["SECID"])
    data["map_meta1"] = data["ytm_pct"].map(lambda x: f"YTM {_fmt_percent(x)}")
    data["map_meta2"] = data["valuation_signal"].fillna("Нет оценки") + " | gap " + data["yield_gap_bps"].map(lambda x: _fmt_num(x))
    data["map_size"] = pd.to_numeric(data["turnover_rub"], errors="coerce").fillna(0.0)
    data["map_color"] = data["valuation_signal"].apply(_signal_to_color)
    data["map_group"] = data["SMARTLAB_SECTION"].fillna("n/a")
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
            f"<div class='market-group-header'>{html.escape(group_name.upper())} "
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


def _currency_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    code = str(value).strip().upper()
    if not code:
        return "n/a"
    return CURRENCY_LABELS.get(code, code)


def _smartlab_section_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    key = str(value).strip().lower()
    if not key:
        return "n/a"
    return SMARTLAB_SECTION_LABELS.get(key, key)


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
