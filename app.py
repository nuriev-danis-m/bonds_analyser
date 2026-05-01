from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from bond_analyzer.analytics import DEFAULT_FAIR_GAP_BPS, RATING_SCALE, enrich_bonds_dataframe, min_rating_score
from bond_analyzer.bcs_cache import CACHE_FILE as BCS_CACHE_FILE
from bond_analyzer.bcs_cache import load_bcs_ratings_cache, save_bcs_ratings_cache
from bond_analyzer.bcs_client import (
    BCS_RISK_CLASS_ORDER,
    BcsApiError,
    BcsTradeApiClient,
    bcs_risk_class_label,
    normalize_bcs_risk_class,
)
from bond_analyzer.dcf import DCF_DEFAULT_GAP_THRESHOLD_PCT, run_dcf_valuation
from bond_analyzer.market_data import (
    fetch_bondization,
    fetch_bonds_snapshot,
    fetch_smartlab_bond_details,
    fetch_zcyc_snapshot,
)
from bond_analyzer.moex_client import IssApiError, MoexIssClient
from bond_analyzer.secure_store import keyring_available, load_bcs_credentials
from bond_analyzer.smartlab_cache import CACHE_FILE as SMARTLAB_CACHE_FILE
from bond_analyzer.smartlab_cache import load_smartlab_ratings_cache, save_smartlab_ratings_cache
from bond_analyzer.smartlab_client import SmartlabFetchError, SmartlabRatingsClient
from bond_analyzer.ui_shared import (
    display_optional_value,
    format_currency_label,
    format_smartlab_section_label,
    prepare_search_diagnostic_frame,
    prepare_smartlab_detail_frame,
)


DISPLAY_COLUMNS = {
    "SECID": "Тикер",
    "SHORTNAME": "Краткое имя",
    "SHORTNAME_SIGNAL": "Название",
    "UNDERPRICING_SOURCE": "Источник недооценки",
    "SECNAME": "Полное имя",
    "ISIN": "ISIN",
    "FACEUNIT": "Валюта номинала",
    "CURRENCYID": "Валюта расчета",
    "issuer_type": "Тип эмитента",
    "BONDTYPE": "Тип облигации",
    "BONDSUBTYPE": "Подтип облигации",
    "LISTLEVEL": "Уровень листинга",
    "rating": "Рейтинг (нормализованный)",
    "ytm_pct": "Доходность, %",
    "custom_ytm_pct": "Своя доходность, %",
    "price_pct_nominal": "Цена, % от номинала",
    "offer_price_pct_nominal": "Цена покупки OFFER, %",
    "purchase_price_dirty_pct_nominal": "Цена покупки dirty, %",
    "COUPONPERCENT": "Купон, %",
    "COUPONVALUE": "Купон, значение",
    "COUPONPERIOD": "Период купона, дней",
    "NEXTCOUPON": "Следующий купон",
    "MATDATE": "Погашение",
    "custom_settlement_date": "Settle T+2",
    "custom_redemption_date": "Погашение (раб. день)",
    "custom_days_to_redemption": "Срок от T+2, дней",
    "custom_calc_reason": "Своя доходность: причина n/a",
    "years_to_maturity": "Срок до погашения, лет",
    "days_to_offer": "Дней до оферты",
    "duration_days": "Дюрация, дней",
    "NUMTRADES": "Сделок за день",
    "turnover_rub": "Оборот за день",
    "liquidity_score": "Ликвидность (0-100)",
    "issue_volume_bln": "Объём в обращении, млрд",
    "ISSUESIZEPLACED": "Выпущено, шт.",
    "LOTSIZE": "Минимальный лот",
    "fair_yield_pct": "Справедливая доходность, %",
    "yield_gap_bps": "Отклонение к fair, б.п.",
    "mispricing_z": "Z-отклонение",
    "peer_group_size": "Размер peer-группы",
    "fair_yield_source": "Источник fair-yield",
    "valuation_signal": "Оценка",
    "valuation_confidence": "Надёжность оценки",
    "valuation_exclusion_reason": "Причина отсутствия оценки",
    "fair_price_pct_nominal": "Справедливая цена, % номинала",
    "potential_price_upside_pct": "Потенциал цены, п.п.",
    "dcf_rf_mat_yield_pct": "DCF риск-фри (мат), %",
    "dcf_base_spread_bps": "DCF base spread, б.п.",
    "dcf_liquidity_spread_bps": "DCF liquidity spread, б.п.",
    "dcf_listlevel_spread_bps": "DCF listlevel spread, б.п.",
    "dcf_unrated_spread_bps": "DCF unrated spread, б.п.",
    "dcf_final_spread_bps": "DCF итоговый spread, б.п.",
    "dcf_discount_rate_mat_pct": "DCF ставка дисконта (мат), %",
    "dcf_clean_price_pct": "DCF fair clean price, %",
    "dcf_dirty_price_pct": "DCF fair dirty price, %",
    "dcf_gap_pct": "DCF gap (fair - market), п.п.",
    "dcf_signal": "DCF оценка",
    "dcf_peer_spread_source": "DCF источник spread",
    "dcf_peer_spread_count": "DCF peer count",
    "dcf_cashflow_source": "DCF источник cashflow",
    "dcf_num_cashflows": "DCF cashflow count",
    "implied_pd_1y_pct": "Implied PD 1Y, %",
    "implied_pd_to_mat_pct": "Implied PD до погаш., %",
    "BCS_CREDIT_RATING": "BCS creditRating (код)",
    "BCS_LIQUIDITY_RATING": "BCS liquidityRating (код)",
    "BCS_CREDIT_RATING_LABEL": "BCS creditRating",
    "BCS_LIQUIDITY_RATING_LABEL": "BCS liquidityRating",
    "BCS_SCORE": "BCS score",
    "BCS_SCORE_COLOR": "BCS score color",
    "RATING_SOURCE": "Источник рейтинга",
    "SMARTLAB_SECTION": "Категория Smart-Lab",
    "SMARTLAB_URL": "Источник Smart-Lab",
    "SMARTLAB_FETCHED_AT_UTC": "Smart-Lab загрузка, UTC",
    "has_offer": "Есть оферта",
    "custom_calc_is_eligible": "Своя доходность доступна",
    "has_call_option": "Callable",
    "has_put_option": "Puttable",
    "is_index_linked": "Индексируемая",
    "is_amortizing": "Амортизируемая",
    "is_floating_coupon": "Флоатер",
    "is_structured": "Структурная",
    "is_convertible": "Конвертируемая",
    "is_perpetual": "Бессрочная",
    "composite_score": "Композитный скор",
}

DEFAULT_DISPLAY_COLUMNS = [
    "SECID",
    "SHORTNAME_SIGNAL",
    "SMARTLAB_SECTION",
    "rating",
    "ytm_pct",
    "custom_ytm_pct",
    "COUPONPERCENT",
    "price_pct_nominal",
    "years_to_maturity",
    "duration_days",
    "liquidity_score",
    "issue_volume_bln",
    "fair_yield_pct",
    "yield_gap_bps",
    "valuation_signal",
    "dcf_gap_pct",
    "dcf_signal",
]

SORT_OPTIONS = {
    "Композитный скор": "composite_score",
    "Доходность": "ytm_pct",
    "Своя доходность (стакан/T+2)": "custom_ytm_pct",
    "Ликвидность": "liquidity_score",
    "Рейтинг": "rating_score",
    "Срок до погашения": "years_to_maturity",
    "Объём в обращении": "issue_volume_bln",
    "Отклонение от fair (б.п.)": "yield_gap_bps",
    "Z-отклонение": "mispricing_z",
    "Потенциал цены": "potential_price_upside_pct",
    "Оценка (fair)": "valuation_signal_order",
    "DCF gap (п.п.)": "dcf_gap_pct",
    "DCF fair clean price": "dcf_clean_price_pct",
    "Оценка (DCF)": "dcf_signal_order",
    "Implied PD 1Y": "implied_pd_1y_pct",
}

VALUATION_SIGNAL_ORDER = {
    "Недооценена": 0,
    "Близко к fair": 1,
    "Переоценена": 2,
    "Нет оценки": 3,
}

DCF_SIGNAL_ORDER = {
    "Недооценена (DCF)": 0,
    "Близко к fair (DCF)": 1,
    "Переоценена (DCF)": 2,
    "Нет оценки": 3,
}

BCS_AUTO_MODE = "Авто (кэш на диске, автообновление 24ч)"
BCS_CACHE_ONLY_MODE = "Только локальный кэш"
BCS_API_ONLY_MODE = "Только API (игнорировать кэш)"


@st.cache_data(ttl=600)
def load_bonds_snapshot() -> pd.DataFrame:
    return fetch_bonds_snapshot()


@st.cache_data(ttl=900)
def load_cci_ratings(source_id: int | None) -> pd.DataFrame:
    return MoexIssClient().fetch_cci_agg_ratings(source_id=source_id)


@st.cache_data(ttl=900)
def load_zcyc_snapshot() -> pd.DataFrame:
    return fetch_zcyc_snapshot()


@st.cache_data(ttl=1200)
def load_bcs_ratings(tickers: tuple[str, ...]) -> pd.DataFrame:
    client = BcsTradeApiClient.from_secure_store()
    return client.fetch_ratings_by_tickers(list(tickers), batch_size=30)


@st.cache_data(ttl=86400)
def load_bondization(secid: str) -> dict[str, pd.DataFrame]:
    return fetch_bondization(secid)


@st.cache_data(ttl=3600)
def load_smartlab_bond_details(identifier: str) -> dict[str, Any]:
    return fetch_smartlab_bond_details(identifier)


def main() -> None:
    st.set_page_config(page_title="MOEX Bond Analyzer", page_icon=":bar_chart:", layout="wide")
    st.title("Анализатор облигаций MOEX ISS")
    st.caption(
        "Источники: `/iss/engines/stock/markets/bonds/securities`, `/iss/reference`, `/iss/index`. "
        "Рейтинги: `/iss/cci/rating/agg/securities` (обычно по подписке)."
    )

    if st.button("Обновить данные ISS"):
        st.cache_data.clear()
        _clear_dcf_state()
        st.rerun()

    try:
        with st.spinner("Загрузка облигаций из ISS..."):
            raw_data = load_bonds_snapshot()
    except IssApiError as err:
        st.error(str(err))
        return

    rating_source_options = [
        "Без рейтинга",
        "ISS CCI (если есть подписка)",
        "Smart-Lab (скрейп + кэш 24ч)",
        "BCS API (secure token)",
        "Локальный CSV (колонки SECID/ISIN + RATING)",
    ]
    rating_source = st.selectbox(
        "Источник рейтингов",
        options=rating_source_options,
        index=rating_source_options.index("Smart-Lab (скрейп + кэш 24ч)"),
    )

    ratings_df: pd.DataFrame | None = None
    ratings_extra_df: pd.DataFrame | None = None
    if rating_source == "ISS CCI (если есть подписка)":
        source_id_input = st.text_input("ID рейтингового агентства (`source_id`, опционально)")
        source_id = int(source_id_input) if source_id_input.isdigit() else None
        try:
            with st.spinner("Загрузка агрегированных рейтингов CCI..."):
                ratings_df = load_cci_ratings(source_id=source_id)
            if ratings_df.empty:
                st.warning("CCI вернул пустой набор рейтингов.")
            else:
                st.success(f"Загружено рейтингов: {len(ratings_df):,}")
        except IssApiError as err:
            st.warning(f"Рейтинг из CCI недоступен: {err}")

    if rating_source == "Локальный CSV (колонки SECID/ISIN + RATING)":
        file = st.file_uploader("CSV с рейтингами", type=["csv"])
        if file is not None:
            try:
                ratings_df = pd.read_csv(file)
                st.success(f"Загружено строк рейтингов: {len(ratings_df):,}")
            except Exception as err:  # noqa: BLE001
                st.error(f"Не удалось прочитать CSV: {err}")

    if rating_source == "Smart-Lab (скрейп + кэш 24ч)":
        refresh_smartlab = st.button("Обновить рейтинги из Smart-Lab", key="smartlab_refresh")
        st.caption(f"Локальный кэш Smart-Lab: `{SMARTLAB_CACHE_FILE}`")

        cached_smartlab_df, cached_smartlab_meta = load_smartlab_ratings_cache()
        cached_smartlab_df = _prepare_smartlab_cache(cached_smartlab_df)
        cache_stale = _is_bcs_cache_stale(cached_smartlab_meta, max_age_hours=24)

        if cached_smartlab_meta:
            updated_at = str(cached_smartlab_meta.get("updated_at_utc", "n/a"))
            rows = int(cached_smartlab_meta.get("rows", 0))
            st.caption(f"Кэш Smart-Lab: {rows:,} строк, обновлен: {updated_at}.")
            if cache_stale:
                st.warning("Кэш Smart-Lab старше 24 часов. Можно обновить кнопкой выше.")

        smartlab_df = cached_smartlab_df.copy()
        if refresh_smartlab or smartlab_df.empty:
            try:
                with st.spinner("Загрузка рейтингов со страниц Smart-Lab..."):
                    fresh_smartlab_df = SmartlabRatingsClient().fetch_ratings()
                if fresh_smartlab_df.empty:
                    st.warning("Smart-Lab не вернул рейтинги в таблицах.")
                else:
                    smartlab_df = _prepare_smartlab_cache(fresh_smartlab_df)
                    meta = save_smartlab_ratings_cache(smartlab_df)
                    st.success(
                        f"Smart-Lab: загружено рейтингов {len(smartlab_df):,}. Кэш обновлен: {meta.get('updated_at_utc')}."
                    )
            except SmartlabFetchError as err:
                if smartlab_df.empty:
                    st.error(f"Не удалось получить рейтинги Smart-Lab: {err}")
                else:
                    st.warning(f"Smart-Lab недоступен, используем кэш: {err}")

        if not smartlab_df.empty:
            ratings_df = smartlab_df[["SECID", "RATING", "RATING_SOURCE"]].copy()
            ratings_extra_df = smartlab_df[
                ["SECID", "RATING_SOURCE", "SMARTLAB_SECTION", "SMARTLAB_URL", "SMARTLAB_FETCHED_AT_UTC"]
            ].copy()
            st.caption(
                "Smart-Lab используется как учебный источник рейтингов для валидации алгоритма. "
                "Рекомендуется обновлять вручную не чаще 1 раза в день."
            )
            st.caption("Для категорий `ofz` и `subfed` автоматически применяется рейтинг `AAA` и treasury-override в DCF.")

    if rating_source == "BCS API (secure token)":
        bcs_mode_col, bcs_btn_col = st.columns([4, 1])
        bcs_mode = bcs_mode_col.selectbox(
            "Режим BCS-рейтингов",
            options=[BCS_AUTO_MODE, BCS_CACHE_ONLY_MODE, BCS_API_ONLY_MODE],
            index=0,
        )
        force_bcs_refresh = bcs_btn_col.button("Обновить BCS")
        st.caption(f"Локальный кэш BCS: `{BCS_CACHE_FILE}`")

        universe_tickers = tuple(raw_data["SECID"].dropna().astype(str).tolist())
        cached_bcs_df, cached_bcs_meta = load_bcs_ratings_cache()
        cached_bcs_df = _prepare_bcs_cache_for_universe(cached_bcs_df, universe_tickers)
        cache_coverage = _bcs_cache_coverage(cached_bcs_df, universe_tickers)
        cache_stale = _is_bcs_cache_stale(cached_bcs_meta, max_age_hours=24)
        if cached_bcs_meta:
            updated_at = str(cached_bcs_meta.get("updated_at_utc", "n/a"))
            rows = int(cached_bcs_meta.get("rows", 0))
            st.caption(f"Кэш: {rows:,} строк, обновлен: {updated_at}, покрытие текущего среза: {cache_coverage:.1%}.")

        creds = load_bcs_credentials()
        if creds is None:
            st.warning(
                "BCS token не найден. Сохраните токен в secure storage: "
                "`python scripts/bcs_credentials.py set --kind refresh` "
                "или задайте переменную `BCS_API_ACCESS_TOKEN` / `BCS_API_REFRESH_TOKEN`."
            )
            if not keyring_available():
                st.caption(
                    "Системный keyring backend не обнаружен. Для Linux обычно нужен SecretService "
                    "(gnome-keyring/libsecret)."
                )
        else:
            st.caption(f"Найден BCS token: kind={creds.kind}, client_id={creds.client_id}")
        need_api_refresh = False
        if force_bcs_refresh:
            need_api_refresh = True
        elif bcs_mode == BCS_API_ONLY_MODE:
            need_api_refresh = True
        elif bcs_mode == BCS_AUTO_MODE:
            need_api_refresh = cached_bcs_df.empty or cache_stale or (cache_coverage < 0.90)

        bcs_df = cached_bcs_df.copy()
        used_cache = not bcs_df.empty
        if need_api_refresh:
            if creds is None:
                if bcs_df.empty:
                    st.error("Нельзя обновить BCS без токена, а локальный кэш пуст.")
                else:
                    st.warning("Обновление BCS пропущено: нет токена, используем локальный кэш.")
            else:
                try:
                    load_bcs_ratings.clear()
                    with st.spinner("Загрузка рейтингов из BCS API..."):
                        fresh_bcs_df = load_bcs_ratings(universe_tickers)
                    if fresh_bcs_df.empty:
                        st.warning("BCS API вернул пустой набор рейтингов.")
                    else:
                        bcs_df = fresh_bcs_df
                        meta = save_bcs_ratings_cache(bcs_df, rating_mode="BCS_API_HEURISTIC")
                        used_cache = False
                        st.success(f"Загружено рейтингов BCS: {len(bcs_df):,}. Кэш обновлен: {meta.get('updated_at_utc')}.")
                except BcsApiError as err:
                    if bcs_df.empty:
                        st.error(str(err))
                    else:
                        st.warning(f"BCS API недоступен, используем кэш: {err}")
        elif bcs_mode == BCS_CACHE_ONLY_MODE and bcs_df.empty:
            st.warning("Локальный кэш BCS пуст. Нажмите `Обновить BCS`, чтобы загрузить рейтинги из API.")

        if used_cache and not bcs_df.empty:
            st.info(f"Используются локальные рейтинги BCS из кэша ({len(bcs_df):,} строк).")

        if not bcs_df.empty:
            ratings_df = bcs_df[["SECID", "ISIN", "RATING", "RATING_SOURCE"]].copy()
            ratings_extra_df = bcs_df[
                [
                    "SECID",
                    "ISIN",
                    "BCS_CREDIT_RATING",
                    "BCS_LIQUIDITY_RATING",
                    "BCS_CREDIT_RATING_LABEL",
                    "BCS_LIQUIDITY_RATING_LABEL",
                    "BCS_SCORE",
                    "BCS_SCORE_COLOR",
                    "RATING_SOURCE",
                ]
            ].copy()
            st.caption(
                "Важно: `Рейтинг` для BCS — технический нормализованный маппинг (AAA..D/NR) для фильтров, "
                "это не агентский кредитный рейтинг."
            )

    _render_smartlab_detail_lookup()

    data = enrich_bonds_dataframe(raw_data, ratings_df=ratings_df)
    if ratings_extra_df is not None and not ratings_extra_df.empty:
        merge_keys = [key for key in ["SECID", "ISIN"] if key in data.columns and key in ratings_extra_df.columns]
        if merge_keys:
            data = data.merge(ratings_extra_df, on=merge_keys, how="left")
    if data.empty:
        st.warning("Нет данных по облигациям.")
        return

    st.subheader("Фильтры")
    strategy_col, search_col = st.columns([1, 2])
    strategy = strategy_col.selectbox(
        "Базовая стратегия",
        options=["Без стратегии", "Консервативная", "Сбалансированная", "Высокодоходная"],
    )
    search_text = search_col.text_input("Поиск по тикеру/ISIN/названию")

    col1, col2, col3, col4 = st.columns(4)
    currency_options = _sorted_values(data, "CURRENCYID")
    currencies = col1.multiselect(
        "Валюта",
        options=currency_options,
        format_func=_currency_label,
    )
    smartlab_sections = col2.multiselect(
        "Категория Smart-Lab",
        options=_sorted_values(data, "SMARTLAB_SECTION"),
        format_func=_smartlab_section_label,
    )
    list_levels = col3.multiselect("Качество / листинг", options=_sorted_values(data, "LISTLEVEL"))

    ratings = col4.multiselect("Рейтинг (AAA..D/NR)", options=_sorted_ratings(data))
    min_rating = col4.selectbox("Минимальный рейтинг", options=["Любой"] + [r for r in RATING_SCALE if r != "NR"])
    bcs_credit_filters = col4.multiselect(
        "BCS creditRating (внутренняя шкала)",
        options=_sorted_bcs_risk_levels(data, "BCS_CREDIT_RATING"),
        format_func=lambda value: bcs_risk_class_label(value) or str(value),
    )
    bcs_liq_filters = col4.multiselect(
        "BCS liquidityRating (внутренняя шкала)",
        options=_sorted_bcs_risk_levels(data, "BCS_LIQUIDITY_RATING"),
        format_func=lambda value: bcs_risk_class_label(value) or str(value),
    )
    col4.caption("`creditRating/liquidityRating` — внутренние категории BCS, не агентская шкала AAA..D.")
    bcs_score_range = _numeric_slider(col4, data["BCS_SCORE"], "BCS score", step=1.0) if "BCS_SCORE" in data.columns else None

    num1, num2, num3, num4 = st.columns(4)
    ytm_range = _numeric_slider(num1, data["ytm_pct"], "Доходность, %", step=0.1)
    maturity_range = _numeric_slider(num1, data["years_to_maturity"], "Срок до погашения, лет", step=0.1)

    duration_range = _numeric_slider(num2, data["duration_days"], "Дюрация, дней", step=1.0)
    coupon_range = _numeric_slider(num2, data["COUPONPERCENT"], "Купон, %", step=0.1)

    liquidity_range = _numeric_slider(num3, data["liquidity_score"], "Ликвидность (0-100)", step=1.0)
    price_range = _numeric_slider(num3, data["price_pct_nominal"], "Цена, % от номинала", step=0.1)

    volume_range = _numeric_slider(num4, data["issue_volume_bln"], "Объём в обращении, млрд", step=0.1)
    lot_range = _numeric_slider(num4, data["LOTSIZE"], "Минимальный лот", step=1.0)

    date1, date2 = st.columns(2)
    matdate_range = _date_range_input(date1, data.get("MATDATE"), "Дата погашения")
    coupon_date_range = _date_range_input(date2, data.get("NEXTCOUPON"), "Дата следующего купона")

    st.markdown("**Дополнительные параметры выпуска**")
    st.caption(
        "Все тумблеры по умолчанию выключены: в выборке остаются обычные бумаги без оферты, "
        "права инвестора/эмитента на досрочный выкуп, амортизации, плавающего купона, индексации, "
        "структурных, конвертируемых и бессрочных признаков."
    )
    extra_row1 = st.columns(4)
    include_offer = extra_row1[0].toggle(
        "Оферта / досрочный выкуп",
        value=False,
        help="Оферта - это ближайшая дата, когда выпуск может быть выкуплен по правилам эмиссии.",
    )
    offer_days_range = None
    if include_offer and "days_to_offer" in data.columns:
        offer_series = data.loc[data["has_offer"].fillna(False), "days_to_offer"]
        offer_days_range = _numeric_slider(extra_row1[0], offer_series, "Дней до оферты", step=1.0)

    include_puttable = extra_row1[1].toggle(
        "Право инвестора на выкуп (puttable)",
        value=False,
        help="Puttable - это право инвестора предъявить бумагу к выкупу эмитенту.",
    )
    include_callable = extra_row1[2].toggle(
        "Право эмитента на выкуп (callable)",
        value=False,
        help="Callable - это право эмитента досрочно выкупить выпуск.",
    )
    include_index_linked = extra_row1[3].toggle(
        "Индексируемые",
        value=False,
        help="Индексируемые - это бумаги, где номинал или купон привязаны к индексу, обычно к инфляции.",
    )

    extra_row2 = st.columns(5)
    include_amortizing = extra_row2[0].toggle(
        "Амортизация",
        value=False,
        help="Амортизация - это возврат номинала частями, а не одной суммой в конце.",
    )
    include_floating = extra_row2[1].toggle(
        "Плавающий купон",
        value=False,
        help="Плавающий купон - это купон, который меняется по формуле, а не фиксирован на весь срок.",
    )
    include_structured = extra_row2[2].toggle(
        "Структурные",
        value=False,
        help="Структурные - это облигации, где доход зависит от дополнительного условия или базового актива.",
    )
    include_convertible = extra_row2[3].toggle(
        "Конвертируемые",
        value=False,
        help="Конвертируемые - это бумаги, которые можно обменять на другой инструмент, обычно на акции.",
    )
    include_perpetual = extra_row2[4].toggle(
        "Бессрочные",
        value=False,
        help="Бессрочные - это бумаги без фиксированной даты окончательного погашения.",
    )
    with st.expander("Что означают эти типы бумаг", expanded=False):
        st.markdown(
            "- `Оферта / досрочный выкуп`: у бумаги есть ближайшая дата, когда выпуск может быть выкуплен по правилам эмиссии.\n"
            "- `Право инвестора на выкуп (puttable)`: инвестор может предъявить бумагу к выкупу эмитенту.\n"
            "- `Право эмитента на выкуп (callable)`: эмитент может досрочно выкупить бумагу.\n"
            "- `Индексируемые`: номинал или купон привязаны к индексу, обычно к инфляции.\n"
            "- `Амортизация`: номинал возвращается частями, а не одной суммой в конце.\n"
            "- `Плавающий купон`: купон меняется по формуле, а не фиксирован на весь срок.\n"
            "- `Структурные`: доходность зависит от дополнительного условия или базового актива.\n"
            "- `Конвертируемые`: бумагу можно конвертировать в другой инструмент, обычно в акции.\n"
            "- `Бессрочные`: у бумаги нет фиксированной даты окончательного погашения."
        )

    st.markdown("**Оценка переоценки/недооценки**")
    val1, val2, val3, val4 = st.columns(4)
    valuation_mode = val1.selectbox(
        "Режим оценки",
        options=[
            "Все бумаги",
            "Только с fair-оценкой",
            "Недооцененные",
            "Переоцененные",
            "Около fair",
        ],
    )
    min_gap_bps = val2.slider(
        "Порог отклонения, б.п.",
        min_value=0,
        max_value=500,
        value=max(50, int(DEFAULT_FAIR_GAP_BPS)),
        step=5,
    )
    min_peer_group = val3.slider("Мин. размер peer-группы", min_value=1, max_value=50, value=8, step=1)
    confidence_filter = val4.selectbox(
        "Надёжность оценки",
        options=["Любая", "Средняя и выше", "Только высокая"],
        index=1,
    )
    min_abs_z = st.slider("Мин. |Z|-отклонение", min_value=0.0, max_value=5.0, value=0.75, step=0.05)
    signal_filter_col1, signal_filter_col2 = st.columns(2)
    valuation_signal_filter = signal_filter_col1.selectbox(
        "Фильтр fair-сигнала",
        options=["Все", "Недооценена", "Переоценена", "Близко к fair", "Нет оценки"],
    )
    dcf_signal_filter = signal_filter_col2.selectbox(
        "Фильтр DCF-сигнала",
        options=["Все", "Недооценена (DCF)", "Переоценена (DCF)", "Близко к fair (DCF)", "Нет оценки"],
    )
    signal_filter_col2.caption("Фильтр DCF активен после запуска расчета.")

    filtered = data.copy()
    search_matches = pd.DataFrame()
    exact_search_matches = pd.DataFrame()
    filtered = _apply_strategy(filtered, strategy)

    if search_text:
        needle = search_text.strip().lower()
        mask = (
            filtered.get("SECID", pd.Series(index=filtered.index, dtype="string"))
            .fillna("")
            .astype(str)
            .str.lower()
            .str.contains(needle, regex=False)
            | filtered.get("ISIN", pd.Series(index=filtered.index, dtype="string"))
            .fillna("")
            .astype(str)
            .str.lower()
            .str.contains(needle, regex=False)
            | filtered.get("SHORTNAME", pd.Series(index=filtered.index, dtype="string"))
            .fillna("")
            .astype(str)
            .str.lower()
            .str.contains(needle, regex=False)
            | filtered.get("SECNAME", pd.Series(index=filtered.index, dtype="string"))
            .fillna("")
            .astype(str)
            .str.lower()
            .str.contains(needle, regex=False)
        )
        filtered = filtered[mask]
        search_matches = filtered.copy()
        exact_mask = (
            filtered.get("SECID", pd.Series(index=filtered.index, dtype="string")).fillna("").astype(str).str.lower().eq(needle)
            | filtered.get("ISIN", pd.Series(index=filtered.index, dtype="string")).fillna("").astype(str).str.lower().eq(needle)
        )
        exact_search_matches = filtered[exact_mask].copy()

    if currencies:
        filtered = filtered[filtered["CURRENCYID"].isin(currencies)]
    if list_levels:
        filtered = filtered[filtered["LISTLEVEL"].astype("Int64").astype(str).isin(list_levels)]
    if smartlab_sections and "SMARTLAB_SECTION" in filtered.columns:
        filtered = filtered[filtered["SMARTLAB_SECTION"].isin(smartlab_sections)]
    if ratings:
        filtered = filtered[filtered["rating"].isin(ratings)]
    if min_rating != "Любой":
        threshold = min_rating_score(min_rating)
        if threshold is not None:
            filtered = filtered[filtered["rating_score"].fillna(-1) >= threshold]
    if bcs_credit_filters:
        filtered = filtered[filtered["BCS_CREDIT_RATING"].isin(bcs_credit_filters)]
    if bcs_liq_filters:
        filtered = filtered[filtered["BCS_LIQUIDITY_RATING"].isin(bcs_liq_filters)]

    filtered = _apply_numeric_range(filtered, "ytm_pct", ytm_range)
    filtered = _apply_numeric_range(filtered, "years_to_maturity", maturity_range)
    filtered = _apply_numeric_range(filtered, "duration_days", duration_range)
    filtered = _apply_numeric_range(filtered, "COUPONPERCENT", coupon_range)
    filtered = _apply_numeric_range(filtered, "liquidity_score", liquidity_range)
    filtered = _apply_numeric_range(filtered, "price_pct_nominal", price_range)
    filtered = _apply_numeric_range(filtered, "issue_volume_bln", volume_range)
    filtered = _apply_numeric_range(filtered, "LOTSIZE", lot_range)
    filtered = _apply_numeric_range(filtered, "BCS_SCORE", bcs_score_range)

    filtered = _apply_date_range(filtered, "MATDATE", matdate_range)
    filtered = _apply_date_range(filtered, "NEXTCOUPON", coupon_date_range)

    if not include_offer:
        filtered = filtered[~filtered["has_offer"].fillna(False)]
    elif offer_days_range is not None:
        offer_lower, offer_upper = offer_days_range
        offer_mask = filtered["days_to_offer"].between(offer_lower, offer_upper, inclusive="both")
        filtered = filtered[(~filtered["has_offer"].fillna(False)) | offer_mask]

    if not include_puttable:
        filtered = filtered[~filtered["has_put_option"].fillna(False)]
    if not include_callable:
        filtered = filtered[~filtered["has_call_option"].fillna(False)]
    if not include_index_linked:
        filtered = filtered[~filtered["is_index_linked"].fillna(False)]
    if not include_amortizing:
        filtered = filtered[~filtered["is_amortizing"].fillna(False)]
    if not include_floating:
        filtered = filtered[~filtered["is_floating_coupon"].fillna(False)]
    if not include_structured:
        filtered = filtered[~filtered["is_structured"].fillna(False)]
    if not include_convertible:
        filtered = filtered[~filtered["is_convertible"].fillna(False)]
    if not include_perpetual:
        filtered = filtered[~filtered["is_perpetual"].fillna(False)]

    valuation_universe = filtered.copy()
    valuation_eligible_mask = (
        valuation_universe["fair_yield_pct"].notna()
        & (valuation_universe["peer_group_size"].fillna(0) >= min_peer_group)
    )
    if confidence_filter == "Средняя и выше":
        valuation_eligible_mask &= valuation_universe["valuation_confidence"].isin(["Средняя", "Высокая"])
    if confidence_filter == "Только высокая":
        valuation_eligible_mask &= valuation_universe["valuation_confidence"].eq("Высокая")
    if min_abs_z > 0:
        valuation_eligible_mask &= valuation_universe["mispricing_z"].abs() >= float(min_abs_z)
    valuation_eligible = valuation_universe[valuation_eligible_mask]

    if valuation_mode == "Только с fair-оценкой":
        filtered = valuation_eligible
    elif valuation_mode == "Недооцененные":
        filtered = valuation_eligible[valuation_eligible["yield_gap_bps"] >= float(min_gap_bps)]
    elif valuation_mode == "Переоцененные":
        filtered = valuation_eligible[valuation_eligible["yield_gap_bps"] <= -float(min_gap_bps)]
    elif valuation_mode == "Около fair":
        filtered = valuation_eligible[valuation_eligible["yield_gap_bps"].abs() < float(min_gap_bps)]
    if valuation_signal_filter != "Все" and "valuation_signal" in filtered.columns:
        filtered = filtered[filtered["valuation_signal"].eq(valuation_signal_filter)]
    if search_text and filtered.empty:
        diagnosis_frame = exact_search_matches if not exact_search_matches.empty else search_matches
        if not diagnosis_frame.empty:
            st.warning(
                f"Поиск по `{search_text.strip()}` нашел бумагу в ISS, но текущие фильтры или режим оценки скрыли ее из итоговой таблицы."
            )
            st.dataframe(
                prepare_search_diagnostic_frame(diagnosis_frame),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("**DCF-модель (discounted cash flow)**")
    dcf_scope = "Текущий фильтр"
    dcf_universe_size = max(1, int(len(filtered)))
    dcf_max_bonds = dcf_universe_size
    dcf_cashflow_mode = "Bondization + fallback"
    dcf_gap_threshold = float(DCF_DEFAULT_GAP_THRESHOLD_PCT)
    dcf_recovery = 0.4

    with st.expander("Параметры DCF (скрываемые)", expanded=False):
        dcf_c1, dcf_c2, dcf_c3, dcf_c4 = st.columns(4)
        dcf_scope = dcf_c1.selectbox(
            "Срез DCF",
            options=["Текущий фильтр", "Топ по ликвидности"],
        )
        dcf_max_bonds = dcf_c2.number_input(
            "Бумаг для DCF",
            min_value=1,
            max_value=dcf_universe_size,
            value=dcf_universe_size,
            step=1,
        )
        dcf_cashflow_mode = dcf_c3.selectbox(
            "Cashflow",
            options=["Bondization + fallback", "Только synthetic"],
        )
        dcf_gap_threshold = dcf_c4.slider(
            "Порог DCF gap, п.п.",
            min_value=0.5,
            max_value=10.0,
            value=float(DCF_DEFAULT_GAP_THRESHOLD_PCT),
            step=0.1,
        )
        dcf_recovery = st.slider(
            "Recovery rate для implied PD",
            min_value=0.1,
            max_value=0.8,
            value=0.4,
            step=0.05,
        )

    dcf_results = pd.DataFrame()
    dcf_meta: dict[str, Any] = {}
    dcf_target_total = 0
    dcf_processed_count = 0
    dcf_success_count = 0
    dcf_target = filtered.copy()
    if dcf_scope == "Топ по ликвидности":
        dcf_target = dcf_target.sort_values("liquidity_score", ascending=False, na_position="last")
    dcf_target = dcf_target.head(int(dcf_max_bonds))
    dcf_target_total = int(len(dcf_target))

    use_detailed_cashflows = dcf_cashflow_mode == "Bondization + fallback"
    current_dcf_signature = _build_dcf_signature(
        dcf_target,
        dcf_scope=dcf_scope,
        dcf_max_bonds=int(dcf_max_bonds),
        dcf_cashflow_mode=dcf_cashflow_mode,
        dcf_gap_threshold=float(dcf_gap_threshold),
        dcf_recovery=float(dcf_recovery),
    )

    dcf_button_col1, dcf_button_col2 = st.columns(2)
    run_dcf_clicked = dcf_button_col1.button("Запустить DCF", disabled=dcf_target_total == 0)
    clear_dcf_clicked = dcf_button_col2.button("Очистить DCF")

    if clear_dcf_clicked:
        _clear_dcf_state()

    if run_dcf_clicked and dcf_target_total > 0:
        bondization_fetcher = load_bondization if use_detailed_cashflows else None
        progress_text = st.empty()
        progress_bar = st.progress(0)

        def _update_dcf_progress(current: int, total: int, secid: str) -> None:
            ratio = 0.0 if total <= 0 else float(current / total)
            progress_bar.progress(ratio)
            progress_text.caption(f"DCF: обработано {current:,} из {total:,} бумаг ({secid})")

        try:
            zcyc = load_zcyc_snapshot()
            dcf_results, dcf_meta = run_dcf_valuation(
                universe_df=data,
                target_df=dcf_target,
                zcyc_df=zcyc,
                bondization_fetcher=bondization_fetcher,
                use_detailed_cashflows=use_detailed_cashflows,
                recovery_rate=float(dcf_recovery),
                gap_threshold_pct=float(dcf_gap_threshold),
                progress_callback=_update_dcf_progress,
            )
            dcf_processed_count = int(dcf_meta.get("processed_count", len(dcf_results)))
            dcf_success_count = int(dcf_meta.get("success_count", 0))
            st.session_state["dcf_signature"] = current_dcf_signature
            st.session_state["dcf_results"] = dcf_results.copy()
            st.session_state["dcf_meta"] = dict(dcf_meta)
            st.session_state["dcf_target_total"] = dcf_target_total
            st.session_state["dcf_processed_count"] = dcf_processed_count
            st.session_state["dcf_success_count"] = dcf_success_count
        except IssApiError as err:
            st.warning(f"Не удалось получить данные для DCF: {err}")
        except Exception as err:  # noqa: BLE001
            st.warning(f"Ошибка расчета DCF: {err}")
        finally:
            progress_bar.empty()
            progress_text.empty()

    stored_dcf_signature = st.session_state.get("dcf_signature")
    stored_dcf_results = st.session_state.get("dcf_results")
    if current_dcf_signature is not None and stored_dcf_signature == current_dcf_signature and isinstance(
        stored_dcf_results, pd.DataFrame
    ):
        dcf_results = stored_dcf_results.copy()
        dcf_meta = dict(st.session_state.get("dcf_meta", {}))
        dcf_target_total = int(st.session_state.get("dcf_target_total", dcf_target_total))
        dcf_processed_count = int(st.session_state.get("dcf_processed_count", len(dcf_results)))
        dcf_success_count = int(st.session_state.get("dcf_success_count", 0))
    elif stored_dcf_signature is not None and current_dcf_signature is not None:
        st.info("Срез или параметры DCF изменились. Нажмите `Запустить DCF`, чтобы пересчитать модель.")

    if not dcf_results.empty:
        filtered = filtered.merge(dcf_results, on=["SECID", "BOARDID"], how="left")
        if dcf_signal_filter != "Все" and "dcf_signal" in filtered.columns:
            filtered = filtered[filtered["dcf_signal"].eq(dcf_signal_filter)]
        st.caption(
            f"DCF обработал {dcf_processed_count:,} из {dcf_target_total:,} бумаг; "
            f"fair-цена получена для {dcf_success_count:,}. "
            f"Кривая: {dcf_meta.get('curve_source', 'n/a')}, "
            f"дата: {dcf_meta.get('curve_trade_date', 'n/a')}, "
            f"узлов: {dcf_meta.get('curve_points', 0)}, "
            f"потоков: {dcf_meta.get('parallel_workers', 1)}."
        )
    elif dcf_signal_filter != "Все":
        st.info("Выбран фильтр DCF-сигнала, но DCF еще не рассчитан для текущего среза.")

    filtered = _add_signal_sort_columns(filtered)
    filtered = _add_signal_annotation_columns(filtered)

    sort_col, sort_dir_col, limit_col = st.columns([1, 1, 1])
    sort_key_label = sort_col.selectbox("Сортировка", options=list(SORT_OPTIONS.keys()))
    sort_desc = sort_dir_col.checkbox("По убыванию", value=True)
    limit = int(limit_col.number_input("Показать строк", min_value=10, max_value=5000, value=300, step=10))
    sort_key = SORT_OPTIONS[sort_key_label]

    if sort_key in filtered.columns:
        filtered = filtered.sort_values(sort_key, ascending=not sort_desc, na_position="last")

    st.subheader("Результат")
    st.caption(
        "Колонка `Своя доходность, %` считается отдельно от MOEX YTM: по `OFFER` + НКД, "
        "через `T+2`, с переносом погашения на ближайший рабочий день. "
        "Расчет заполняется только для бумаг без оферты, с plain fixed coupon и рейтингом не ниже `BBB-`."
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Найдено облигаций", f"{len(filtered):,}")
    metric2.metric("Медианная доходность", _fmt_percent(filtered["ytm_pct"].median()))
    metric3.metric("Медианная дюрация", _fmt_days(filtered["duration_days"].median()))
    metric4.metric("Суммарный объём, млрд", _fmt_num(filtered["issue_volume_bln"].sum()))

    val_metric1, val_metric2, val_metric3, val_metric4 = st.columns(4)
    val_metric1.metric("С fair-оценкой", f"{len(valuation_eligible):,}")
    val_metric2.metric(
        "Недооцененных",
        f"{(valuation_eligible['yield_gap_bps'] >= float(min_gap_bps)).sum():,}",
    )
    val_metric3.metric(
        "Переоцененных",
        f"{(valuation_eligible['yield_gap_bps'] <= -float(min_gap_bps)).sum():,}",
    )
    val_metric4.metric("Медианный gap, б.п.", _fmt_num(valuation_eligible["yield_gap_bps"].median()))

    if "dcf_signal" in filtered.columns:
        dcf_view = filtered[filtered["dcf_signal"].notna()].copy()
        if not dcf_view.empty:
            dcf_m1, dcf_m2, dcf_m3, dcf_m4 = st.columns(4)
            dcf_m1.metric("DCF обработано", f"{dcf_processed_count:,} / {dcf_target_total:,}")
            dcf_m2.metric("DCF с fair-ценой", f"{dcf_success_count:,}")
            dcf_m3.metric("DCF недооцененных", f"{(dcf_view['dcf_signal'] == 'Недооценена (DCF)').sum():,}")
            dcf_m4.metric("Медианный DCF gap, п.п.", _fmt_num(dcf_view["dcf_gap_pct"].median()))

    selected_columns = st.multiselect(
        "Столбцы таблицы",
        options=[key for key in DISPLAY_COLUMNS if key in filtered.columns],
        default=[col for col in DEFAULT_DISPLAY_COLUMNS if col in filtered.columns],
        format_func=lambda key: DISPLAY_COLUMNS.get(key, key),
    )
    if not selected_columns:
        st.warning("Выберите хотя бы один столбец.")
        return

    view = filtered[selected_columns].head(limit).copy()
    if "CURRENCYID" in view.columns:
        view["CURRENCYID"] = view["CURRENCYID"].apply(_currency_label)
    if "FACEUNIT" in view.columns:
        view["FACEUNIT"] = view["FACEUNIT"].apply(_currency_label)
    view = view.rename(columns=DISPLAY_COLUMNS)
    st.dataframe(view, use_container_width=True, hide_index=True)

    st.subheader("Топы по mispricing")
    top_cols = [
        col
        for col in [
            "SECID",
            "SHORTNAME_SIGNAL",
            "rating",
            "ytm_pct",
            "fair_yield_pct",
            "yield_gap_bps",
            "potential_price_upside_pct",
            "years_to_maturity",
            "liquidity_score",
            "peer_group_size",
            "valuation_confidence",
        ]
        if col in valuation_eligible.columns
    ]
    cheap = valuation_eligible[valuation_eligible["yield_gap_bps"] >= float(min_gap_bps)].sort_values(
        "yield_gap_bps",
        ascending=False,
    )
    rich = valuation_eligible[valuation_eligible["yield_gap_bps"] <= -float(min_gap_bps)].sort_values(
        "yield_gap_bps",
        ascending=True,
    )
    cheap_col, rich_col = st.columns(2)
    cheap_col.markdown("**Недооцененные (cheap)**")
    cheap_col.dataframe(
        cheap[top_cols].rename(columns=DISPLAY_COLUMNS).head(20),
        use_container_width=True,
        hide_index=True,
    )
    rich_col.markdown("**Переоцененные (rich)**")
    rich_col.dataframe(
        rich[top_cols].rename(columns=DISPLAY_COLUMNS).head(20),
        use_container_width=True,
        hide_index=True,
    )

    csv = view.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Скачать CSV",
        data=csv,
        file_name=f"moex_bonds_{date.today().isoformat()}.csv",
        mime="text/csv",
    )


def _apply_strategy(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "Без стратегии":
        return df

    filtered = df.copy()
    if strategy == "Консервативная":
        mask = (
            filtered["ytm_pct"].between(0, 15, inclusive="both")
            & filtered["years_to_maturity"].between(0, 8, inclusive="both")
            & (filtered["liquidity_score"] >= 25)
            & (filtered["LISTLEVEL"].fillna(99) <= 2)
        )
        if filtered["rating_score"].notna().any():
            threshold = min_rating_score("A-")
            if threshold is not None:
                mask &= filtered["rating_score"].fillna(0) >= threshold
        return filtered[mask]

    if strategy == "Сбалансированная":
        mask = (
            filtered["ytm_pct"].between(8, 20, inclusive="both")
            & filtered["years_to_maturity"].between(0, 12, inclusive="both")
            & (filtered["liquidity_score"] >= 15)
        )
        return filtered[mask]

    if strategy == "Высокодоходная":
        mask = (
            (filtered["ytm_pct"] >= 14)
            & filtered["years_to_maturity"].between(0, 10, inclusive="both")
            & (filtered["liquidity_score"] >= 5)
        )
        return filtered[mask]

    return filtered


def _apply_numeric_range(df: pd.DataFrame, column: str, range_value: tuple[float, float] | None) -> pd.DataFrame:
    if range_value is None or column not in df.columns:
        return df
    lower, upper = range_value
    return df[df[column].between(lower, upper, inclusive="both") | df[column].isna()]


def _apply_date_range(df: pd.DataFrame, column: str, range_value: tuple[date, date] | None) -> pd.DataFrame:
    if range_value is None or column not in df.columns:
        return df
    start, end = range_value
    series = df[column]
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series, errors="coerce")
    mask = series.dt.date.between(start, end, inclusive="both") | series.isna()
    return df[mask]


def _numeric_slider(
    container: Any,
    series: pd.Series,
    label: str,
    step: float,
) -> tuple[float, float] | None:
    valid = series.dropna()
    if valid.empty:
        container.caption(f"{label}: нет данных")
        return None

    min_value = float(valid.min())
    max_value = float(valid.max())
    if min_value == max_value:
        container.caption(f"{label}: фиксированное значение {min_value:.2f}")
        return (min_value, max_value)

    if max_value - min_value < step:
        step = max((max_value - min_value) / 10, 0.01)

    return container.slider(
        label=label,
        min_value=min_value,
        max_value=max_value,
        value=(min_value, max_value),
        step=float(step),
    )


def _date_range_input(
    container: Any,
    series: pd.Series | None,
    label: str,
) -> tuple[date, date] | None:
    if series is None:
        return None
    valid = pd.to_datetime(series, errors="coerce").dropna()
    if valid.empty:
        container.caption(f"{label}: нет данных")
        return None

    min_date = valid.min().date()
    max_date = valid.max().date()
    selected = container.date_input(
        label=label,
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(selected, tuple) and len(selected) == 2:
        return selected
    return (min_date, max_date)


def _render_smartlab_detail_lookup() -> None:
    with st.expander("Smart-Lab карточка по одной бумаге", expanded=False):
        lookup_value = st.text_input(
            "SECID Smart-Lab или полная ссылка",
            key="smartlab_detail_lookup",
            help="Например: `SU26250RMFS9` или `https://smart-lab.ru/q/bonds/SU26250RMFS9/`.",
        )
        fetch_col, clear_col = st.columns([1, 1])
        if fetch_col.button("Загрузить Smart-Lab карточку", key="smartlab_detail_fetch"):
            st.session_state["smartlab_detail_target"] = lookup_value.strip()
        if clear_col.button("Очистить карточку", key="smartlab_detail_clear"):
            st.session_state.pop("smartlab_detail_target", None)

        target = str(st.session_state.get("smartlab_detail_target", "") or "").strip()
        if not target:
            return

        try:
            details = load_smartlab_bond_details(target)
        except SmartlabFetchError as err:
            st.error(f"Не удалось получить карточку Smart-Lab: {err}")
            return

        metric_cols = st.columns(4)
        metric_cols[0].metric("Котировка, %", display_optional_value(details.get("SMARTLAB_PRICE_PCT")))
        metric_cols[1].metric("Доходность, %", display_optional_value(details.get("SMARTLAB_YTM_PCT")))
        metric_cols[2].metric("Следующий купон", display_optional_value(details.get("SMARTLAB_NEXT_COUPON_DATE")))
        metric_cols[3].metric("Погашение", display_optional_value(details.get("SMARTLAB_MATURITY_DATE")))

        summary = str(details.get("SMARTLAB_SUMMARY", "") or "").strip()
        if summary:
            st.caption(summary)

        frame = prepare_smartlab_detail_frame(details)
        if not frame.empty:
            st.dataframe(frame, use_container_width=True, hide_index=True)
def _clear_dcf_state() -> None:
    for key in [
        "dcf_signature",
        "dcf_results",
        "dcf_meta",
        "dcf_target_total",
        "dcf_processed_count",
        "dcf_success_count",
    ]:
        if key in st.session_state:
            del st.session_state[key]


def _build_dcf_signature(
    dcf_target: pd.DataFrame,
    *,
    dcf_scope: str,
    dcf_max_bonds: int,
    dcf_cashflow_mode: str,
    dcf_gap_threshold: float,
    dcf_recovery: float,
) -> tuple[Any, ...] | None:
    if dcf_target.empty:
        return None

    secids = tuple(dcf_target.get("SECID", pd.Series(dtype="string")).fillna("").astype(str).tolist())
    boardids = tuple(dcf_target.get("BOARDID", pd.Series(dtype="string")).fillna("").astype(str).tolist())
    return (
        secids,
        boardids,
        str(dcf_scope),
        int(dcf_max_bonds),
        str(dcf_cashflow_mode),
        round(float(dcf_gap_threshold), 4),
        round(float(dcf_recovery), 4),
    )


def _add_signal_sort_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "valuation_signal" in data.columns:
        data["valuation_signal_order"] = (
            data["valuation_signal"].fillna("Нет оценки").astype(str).map(VALUATION_SIGNAL_ORDER).fillna(99)
        )
    else:
        data["valuation_signal_order"] = 99

    if "dcf_signal" in data.columns:
        data["dcf_signal_order"] = data["dcf_signal"].fillna("Нет оценки").astype(str).map(DCF_SIGNAL_ORDER).fillna(99)
    else:
        data["dcf_signal_order"] = 99

    return data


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


def _prepare_bcs_cache_for_universe(df: pd.DataFrame, universe_tickers: tuple[str, ...]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if "SECID" not in df.columns:
        return pd.DataFrame()

    data = df.copy()
    data["SECID"] = data["SECID"].astype(str).str.strip()
    data = data[data["SECID"] != ""]

    if universe_tickers:
        allowed = set(str(value).strip() for value in universe_tickers if str(value).strip())
        if allowed:
            data = data[data["SECID"].isin(allowed)]

    for column in ["BCS_CREDIT_RATING", "BCS_LIQUIDITY_RATING"]:
        if column in data.columns:
            data[column] = data[column].apply(normalize_bcs_risk_class)
        else:
            data[column] = pd.NA

    if "BCS_CREDIT_RATING_LABEL" not in data.columns:
        data["BCS_CREDIT_RATING_LABEL"] = data["BCS_CREDIT_RATING"].apply(bcs_risk_class_label)
    if "BCS_LIQUIDITY_RATING_LABEL" not in data.columns:
        data["BCS_LIQUIDITY_RATING_LABEL"] = data["BCS_LIQUIDITY_RATING"].apply(bcs_risk_class_label)
    if "RATING_SOURCE" not in data.columns:
        data["RATING_SOURCE"] = "BCS_API_HEURISTIC"

    required_columns = [
        "SECID",
        "ISIN",
        "RATING",
        "RATING_SOURCE",
        "BCS_CREDIT_RATING",
        "BCS_LIQUIDITY_RATING",
        "BCS_CREDIT_RATING_LABEL",
        "BCS_LIQUIDITY_RATING_LABEL",
        "BCS_SCORE",
        "BCS_SCORE_COLOR",
    ]
    for column in required_columns:
        if column not in data.columns:
            data[column] = pd.NA
    return data[required_columns].drop_duplicates(subset=["SECID"], keep="first")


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


def _bcs_cache_coverage(df: pd.DataFrame, universe_tickers: tuple[str, ...]) -> float:
    if not universe_tickers:
        return 0.0
    universe = set(str(value).strip() for value in universe_tickers if str(value).strip())
    if not universe:
        return 0.0
    if df.empty or "SECID" not in df.columns:
        return 0.0

    covered = set(df["SECID"].dropna().astype(str).str.strip())
    return len(universe & covered) / len(universe)


def _is_bcs_cache_stale(meta: dict[str, Any], max_age_hours: int) -> bool:
    updated = str(meta.get("updated_at_utc", "")).strip() if meta else ""
    if not updated:
        return True
    parsed = pd.to_datetime(updated, utc=True, errors="coerce")
    if pd.isna(parsed):
        return True
    now = datetime.now(timezone.utc)
    age_hours = (now - parsed.to_pydatetime()).total_seconds() / 3600
    return age_hours > float(max_age_hours)


def _currency_label(value: Any) -> str:
    return format_currency_label(value)


def _smartlab_section_label(value: Any) -> str:
    return format_smartlab_section_label(value)


def _sorted_values(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns:
        return []
    values = df[column].dropna().astype(str).unique().tolist()
    return sorted(values, key=lambda value: (len(value), value))


def _sorted_bcs_risk_levels(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns:
        return []
    values = [normalize_bcs_risk_class(value) for value in df[column].dropna().astype(str)]
    normalized_values = sorted(
        {value for value in values if value},
        key=lambda value: (
            BCS_RISK_CLASS_ORDER.index(value) if value in BCS_RISK_CLASS_ORDER else 10_000,
            value,
        ),
    )
    return normalized_values


def _sorted_ratings(df: pd.DataFrame) -> list[str]:
    if "rating" not in df.columns:
        return []
    available = set(df["rating"].dropna().astype(str))
    return [rating for rating in RATING_SCALE if rating in available]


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
