from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

import pandas as pd


TAX_REGIME_ORDINARY = "ordinary_broker"
TAX_REGIME_IIS_OLD = "iis_legacy_219_1"
TAX_REGIME_IIS_NEW = "iis_2024_219_2"
TAX_REGIME_OPTIONS = [TAX_REGIME_ORDINARY, TAX_REGIME_IIS_OLD, TAX_REGIME_IIS_NEW]
TAX_REGIME_LABELS = {
    TAX_REGIME_ORDINARY: "Обычный брокерский счет",
    TAX_REGIME_IIS_OLD: "ИИС до 01.01.2024 (ст. 219.1 НК РФ)",
    TAX_REGIME_IIS_NEW: "ИИС с 01.01.2024 (ст. 219.2 НК РФ)",
}
TAX_LEGAL_NOTES = [
    {
        "topic": "Старый ИИС и вычет на взносы",
        "effective_from": "до 01.01.2024",
        "summary": "ФНС указывает, что по ст. 219.1 инвестиционный вычет по взносам на ИИС предоставляется в сумме внесенных средств, но не более 400 000 RUB в год.",
        "source_url": "https://www.nalog.gov.ru/rn77/about_fts/about_nalog/13429887/",
    },
    {
        "topic": "Новый режим ИИС / ДСГ",
        "effective_from": "с 01.01.2024",
        "summary": "ФНС подтверждает, что для ИИС, открытых начиная с 01.01.2024, применяется ст. 219.2 о долгосрочных сбережениях; для ИИС, открытых в 2024 году, был special case выбора режима по заявлению до 30.04.2025.",
        "source_url": "https://www.nalog.gov.ru/rn77/about_fts/about_nalog/15791261/",
    },
    {
        "topic": "Ставки НДФЛ по ценным бумагам",
        "effective_from": "с 01.01.2025",
        "summary": "ФНС указывает для доходов по операциям с ценными бумагами специальную прогрессивную шкалу 13%/15% с порогом 2,4 млн RUB.",
        "source_url": "https://www.nalog.gov.ru/new2025/",
    },
    {
        "topic": "Перенос убытков по ценным бумагам",
        "effective_from": "действующий режим",
        "summary": "ФНС указывает, что убытки по операциям с ценными бумагами можно переносить на будущие налоговые периоды в пределах 10 лет.",
        "source_url": "https://www.nalog.gov.ru/rn77/taxation/taxes/ndfl/nalog_vichet/nv_ubit/",
    },
]


def infer_tax_regime_for_account(account_id: str) -> tuple[str, str]:
    account_text = str(account_id or "").strip()
    normalized = account_text.lower()
    if "иис" not in normalized:
        return TAX_REGIME_ORDINARY, "Система не видит маркер ИИС в номере счета и по умолчанию считает его обычным брокерским счетом."

    year_match = re.search(r"/(\d{2})", normalized)
    if year_match:
        opened_year = 2000 + int(year_match.group(1))
        if opened_year >= 2024:
            note = (
                f"В номере счета найден маркер ИИС и год `{opened_year}`. По умолчанию выбран режим ИИС с `01.01.2024` по ст. 219.2 НК РФ."
            )
            if opened_year == 2024:
                note += " Для ИИС, открытых в 2024 году, у ФНС был special case выбора legacy-режима по заявлению до `30.04.2025`."
            return TAX_REGIME_IIS_NEW, note
        return TAX_REGIME_IIS_OLD, (
            f"В номере счета найден маркер ИИС и год `{opened_year}`. По умолчанию выбран legacy-режим ИИС до `01.01.2024` по ст. 219.1 НК РФ."
        )

    return TAX_REGIME_IIS_OLD, (
        "Система видит маркер ИИС, но не смогла надежно извлечь год открытия из номера счета; "
        "по умолчанию выбран legacy-режим ИИС до `01.01.2024`."
    )


def build_closed_positions_tax_summary(closed_positions: pd.DataFrame, *, account_id: str) -> pd.DataFrame:
    columns = ["year", "closed_positions_count", "securities_fin_result_rub"]
    if closed_positions.empty:
        return pd.DataFrame(columns=columns)

    data = closed_positions.copy()
    if "account_id" in data.columns:
        data = data[data["account_id"].astype(str).eq(str(account_id))].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)

    data["close_date"] = pd.to_datetime(data.get("close_date"), errors="coerce")
    data = data.dropna(subset=["close_date"])
    if data.empty:
        return pd.DataFrame(columns=columns)

    if "currency" in data.columns:
        data = data[data["currency"].fillna("").astype(str).str.upper().eq("RUB")].copy()
    if data.empty:
        return pd.DataFrame(columns=columns)

    data["year"] = data["close_date"].dt.year.astype(int)
    data["total_result_report_currency"] = pd.to_numeric(data.get("total_result_report_currency"), errors="coerce").fillna(0.0)
    grouped = (
        data.groupby("year", as_index=False)
        .agg(
            closed_positions_count=("year", "size"),
            securities_fin_result_rub=("total_result_report_currency", "sum"),
        )
        .sort_values("year", ascending=False)
        .reset_index(drop=True)
    )
    return grouped[columns]


def apply_tax_regime_defaults(frame: pd.DataFrame, regime: str) -> pd.DataFrame:
    data = frame.copy()
    if data.empty:
        return data
    if regime == TAX_REGIME_ORDINARY and "contribution_deduction_base_rub" in data.columns:
        data["contribution_deduction_base_rub"] = 0.0
    return data


def resolve_tax_period_defaults(mode: str, today: date) -> tuple[date, date]:
    if str(mode).isdigit():
        year = int(str(mode))
        return date(year, 1, 1), date(year, 12, 31)
    if mode == "Календарный год":
        return date(today.year, 1, 1), date(today.year, 12, 31)
    if mode == "Последние 12 месяцев":
        return today - timedelta(days=365), today
    if mode == "Кастом":
        return date(today.year, 1, 1), today
    return date(today.year, 1, 1), today


def extract_available_tax_years(payments: pd.DataFrame, today: date) -> list[int]:
    years: list[int] = []
    if not payments.empty and "event_date" in payments.columns:
        event_dates = pd.to_datetime(payments["event_date"], errors="coerce")
        years = sorted({int(value.year) for value in event_dates.dropna()}, reverse=True)
    if today.year not in years:
        years.insert(0, today.year)
    return years


def filter_tax_payments_by_period(payments: pd.DataFrame, *, period_start: pd.Timestamp, period_end: pd.Timestamp) -> pd.DataFrame:
    if payments.empty:
        return payments.copy()
    data = payments.copy()
    data["event_date"] = pd.to_datetime(data["event_date"], errors="coerce").dt.normalize()
    data = data.dropna(subset=["event_date"])
    data = data[(data["event_date"] >= period_start) & (data["event_date"] <= period_end)]
    return data.sort_values(["event_date", "instrumentType", "SECID", "event_type"]).reset_index(drop=True)


def build_tax_law_input_frame(
    payments: pd.DataFrame,
    available_years: list[int],
    *,
    closed_positions: pd.DataFrame | None = None,
    account_id: str | None = None,
) -> pd.DataFrame:
    base_columns = [
        "year",
        "auto_dividends_rub",
        "auto_bond_coupons_rub",
        "auto_bond_principal_rub",
        "dividend_adjustment_rub",
        "coupon_adjustment_rub",
        "securities_fin_result_rub",
        "securities_base_reductions_rub",
        "loss_carryforward_used_rub",
        "withheld_dividend_tax_rub",
        "withheld_coupon_tax_rub",
        "withheld_securities_tax_rub",
        "contribution_deduction_base_rub",
    ]

    current_year = date.today().year
    rolling_years = set(range(current_year, current_year - 10, -1))
    years = sorted({int(value) for value in available_years if pd.notna(value)} | rolling_years, reverse=True)
    if not years:
        years = [current_year]

    closed_source = closed_positions if isinstance(closed_positions, pd.DataFrame) else pd.DataFrame()
    closed_summary = build_closed_positions_tax_summary(closed_source, account_id=str(account_id or ""))
    securities_results = (
        closed_summary.set_index("year")["securities_fin_result_rub"] if not closed_summary.empty else pd.Series(dtype="float64")
    )

    if payments.empty or "event_date" not in payments.columns:
        rows = [{column: 0.0 for column in base_columns if column != "year"} | {"year": year} for year in years]
        for row in rows:
            row["securities_fin_result_rub"] = float(securities_results.get(int(row["year"]), 0.0))
        return pd.DataFrame(rows, columns=base_columns)

    data = payments.copy()
    data["event_date"] = pd.to_datetime(data["event_date"], errors="coerce")
    data = data.dropna(subset=["event_date"])
    if data.empty:
        rows = [{column: 0.0 for column in base_columns if column != "year"} | {"year": year} for year in years]
        for row in rows:
            row["securities_fin_result_rub"] = float(securities_results.get(int(row["year"]), 0.0))
        return pd.DataFrame(rows, columns=base_columns)

    data["year"] = data["event_date"].dt.year.astype(int)
    data["cashflow_rub"] = pd.to_numeric(data.get("cashflow_rub"), errors="coerce").fillna(0.0)
    data["event_type"] = data.get("event_type", pd.Series(index=data.index, dtype="object")).fillna("").astype(str)
    data["tax_category"] = data.get("tax_category", pd.Series(index=data.index, dtype="object")).fillna("").astype(str)

    dividends = data[data["event_type"].eq("Дивиденд (реестр)")].groupby("year")["cashflow_rub"].sum()
    coupons = data[data["event_type"].eq("Купон")].groupby("year")["cashflow_rub"].sum()
    principal = data[data["tax_category"].eq("Возврат тела")].groupby("year")["cashflow_rub"].sum()

    rows: list[dict[str, float | int]] = []
    for year in years:
        rows.append(
            {
                "year": int(year),
                "auto_dividends_rub": float(dividends.get(year, 0.0)),
                "auto_bond_coupons_rub": float(coupons.get(year, 0.0)),
                "auto_bond_principal_rub": float(principal.get(year, 0.0)),
                "dividend_adjustment_rub": 0.0,
                "coupon_adjustment_rub": 0.0,
                "securities_fin_result_rub": float(securities_results.get(year, 0.0)),
                "securities_base_reductions_rub": 0.0,
                "loss_carryforward_used_rub": 0.0,
                "withheld_dividend_tax_rub": 0.0,
                "withheld_coupon_tax_rub": 0.0,
                "withheld_securities_tax_rub": 0.0,
                "contribution_deduction_base_rub": 0.0,
            }
        )
    return pd.DataFrame(rows, columns=base_columns)


def merge_tax_law_input_frames(state_df: pd.DataFrame, default_df: pd.DataFrame) -> pd.DataFrame:
    if default_df.empty:
        return default_df.copy()

    state = state_df.copy()
    aliases = {
        "iis_contribution_base_rub": "contribution_deduction_base_rub",
        "withheld_other_tax_rub": "withheld_securities_tax_rub",
    }
    for source, target in aliases.items():
        if source in state.columns and target not in state.columns:
            state[target] = state[source]

    editable_columns = [
        "dividend_adjustment_rub",
        "coupon_adjustment_rub",
        "securities_fin_result_rub",
        "securities_base_reductions_rub",
        "loss_carryforward_used_rub",
        "withheld_dividend_tax_rub",
        "withheld_coupon_tax_rub",
        "withheld_securities_tax_rub",
        "contribution_deduction_base_rub",
    ]
    auto_columns = [
        "auto_dividends_rub",
        "auto_bond_coupons_rub",
        "auto_bond_principal_rub",
    ]

    default = default_df.copy()
    default["year"] = pd.to_numeric(default.get("year"), errors="coerce")
    default = default.dropna(subset=["year"])
    default["year"] = default["year"].astype(int)

    state["year"] = pd.to_numeric(state.get("year"), errors="coerce")
    state = state.dropna(subset=["year"])
    if state.empty:
        return default.sort_values("year", ascending=False).reset_index(drop=True)
    state["year"] = state["year"].astype(int)

    years = sorted(set(default["year"].tolist()) | set(state["year"].tolist()), reverse=True)
    merged = pd.DataFrame({"year": years})
    merged = merged.merge(default, on="year", how="left")

    for column in auto_columns + editable_columns:
        if column not in merged.columns:
            merged[column] = 0.0
        merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(0.0)

    state = state.drop_duplicates(subset=["year"], keep="last").set_index("year")
    for column in editable_columns:
        if column not in state.columns:
            continue
        state_values = pd.to_numeric(state[column], errors="coerce")
        merged.loc[merged["year"].isin(state_values.index), column] = merged.loc[merged["year"].isin(state_values.index), "year"].map(state_values).fillna(
            merged.loc[merged["year"].isin(state_values.index), column]
        )

    return merged.sort_values("year", ascending=False).reset_index(drop=True)


def calc_russian_invest_tax(year: int, base_rub: float) -> float:
    taxable = max(float(base_rub), 0.0)
    if taxable <= 0:
        return 0.0
    if int(year) <= 2020:
        return taxable * 0.13

    threshold = 5_000_000.0 if int(year) <= 2024 else 2_400_000.0
    low_part = min(taxable, threshold)
    high_part = max(taxable - threshold, 0.0)
    return low_part * 0.13 + high_part * 0.15


def build_russian_tax_year_summary(input_frame: pd.DataFrame, *, deduction_refund_rate_pct: float) -> pd.DataFrame:
    if input_frame.empty:
        return pd.DataFrame(
            columns=[
                "Год",
                "Дивиденды, RUB",
                "Купоны, RUB",
                "Погашения/аморт., RUB",
                "Финрезультат ОРЦБ, RUB",
                "Убыток ОРЦБ к переносу, RUB",
                "База дивидендов, RUB",
                "База купонов, RUB",
                "База ОРЦБ, RUB",
                "Налог дивиденды, RUB",
                "Налог купоны, RUB",
                "Налог ОРЦБ, RUB",
                "Удержано всего, RUB",
                "К доплате после удержаний, RUB",
                "Потенц. вычет по взносам, RUB",
                "Итоговое сальдо, RUB",
            ]
        )

    data = input_frame.copy()
    numeric_columns = [column for column in data.columns if column != "year"]
    data["year"] = pd.to_numeric(data.get("year"), errors="coerce")
    data = data.dropna(subset=["year"])
    if data.empty:
        return pd.DataFrame()
    data["year"] = data["year"].astype(int)
    for column in numeric_columns:
        data[column] = pd.to_numeric(data.get(column), errors="coerce").fillna(0.0)

    rows: list[dict[str, Any]] = []
    deduction_rate = max(float(deduction_refund_rate_pct), 0.0) / 100.0

    for row in data.sort_values("year", ascending=False).itertuples(index=False):
        dividend_income_rub = max(float(row.auto_dividends_rub) + float(row.dividend_adjustment_rub), 0.0)
        coupon_income_rub = max(float(row.auto_bond_coupons_rub) + float(row.coupon_adjustment_rub), 0.0)
        principal_cashflow_rub = max(float(row.auto_bond_principal_rub), 0.0)

        securities_fin_result_rub = float(row.securities_fin_result_rub)
        securities_profit_rub = max(0.0, securities_fin_result_rub)
        securities_loss_rub = max(0.0, -securities_fin_result_rub)
        securities_reductions_rub = max(float(row.securities_base_reductions_rub), 0.0)
        loss_carryforward_used_rub = max(float(row.loss_carryforward_used_rub), 0.0)
        securities_tax_base_rub = max(securities_profit_rub - securities_reductions_rub - loss_carryforward_used_rub, 0.0)

        dividend_tax_rub = calc_russian_invest_tax(int(row.year), dividend_income_rub)

        if int(row.year) >= 2024:
            non_dividend_base_rub = coupon_income_rub + securities_tax_base_rub
            non_dividend_tax_rub = calc_russian_invest_tax(int(row.year), non_dividend_base_rub)
            if non_dividend_base_rub > 0:
                coupon_tax_rub = non_dividend_tax_rub * (coupon_income_rub / non_dividend_base_rub)
                securities_tax_rub = non_dividend_tax_rub * (securities_tax_base_rub / non_dividend_base_rub)
            else:
                coupon_tax_rub = 0.0
                securities_tax_rub = 0.0
        else:
            coupon_tax_rub = calc_russian_invest_tax(int(row.year), coupon_income_rub)
            securities_tax_rub = calc_russian_invest_tax(int(row.year), securities_tax_base_rub)

        total_tax_rub = dividend_tax_rub + coupon_tax_rub + securities_tax_rub
        withheld_total_rub = max(
            float(row.withheld_dividend_tax_rub) + float(row.withheld_coupon_tax_rub) + float(row.withheld_securities_tax_rub),
            0.0,
        )
        contribution_base_effective_rub = min(max(float(row.contribution_deduction_base_rub), 0.0), 400_000.0)
        contribution_deduction_rub = contribution_base_effective_rub * deduction_rate
        tax_due_after_withholding_rub = max(total_tax_rub - withheld_total_rub, 0.0)
        net_balance_rub = total_tax_rub - withheld_total_rub - contribution_deduction_rub

        rows.append(
            {
                "Год": int(row.year),
                "Дивиденды, RUB": dividend_income_rub,
                "Купоны, RUB": coupon_income_rub,
                "Погашения/аморт., RUB": principal_cashflow_rub,
                "Финрезультат ОРЦБ, RUB": securities_fin_result_rub,
                "Убыток ОРЦБ к переносу, RUB": securities_loss_rub,
                "База дивидендов, RUB": dividend_income_rub,
                "База купонов, RUB": coupon_income_rub,
                "База ОРЦБ, RUB": securities_tax_base_rub,
                "Налог дивиденды, RUB": dividend_tax_rub,
                "Налог купоны, RUB": coupon_tax_rub,
                "Налог ОРЦБ, RUB": securities_tax_rub,
                "Удержано всего, RUB": withheld_total_rub,
                "К доплате после удержаний, RUB": tax_due_after_withholding_rub,
                "Потенц. вычет по взносам, RUB": contribution_deduction_rub,
                "Итоговое сальдо, RUB": net_balance_rub,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    totals = {"Год": "Итого"}
    for column in result.columns:
        if column == "Год":
            continue
        totals[column] = float(pd.to_numeric(result[column], errors="coerce").fillna(0.0).sum())

    result = pd.concat([result, pd.DataFrame([totals])], ignore_index=True)
    return result
