from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import streamlit as st

from bond_analyzer.bcs_report_store import BcsReportStoreError


def render_pdf_reports_tab(
    imported_reports: dict[str, pd.DataFrame],
    *,
    load_imported_reports_cached: Callable[[], dict[str, pd.DataFrame]],
    import_report: Callable[..., dict[str, Any]],
    pdftotext_available_fn: Callable[[], bool],
    format_number: Callable[[Any], str],
    format_percent: Callable[[Any], str],
    format_days: Callable[[Any], str],
) -> None:
    st.subheader("PDF отчёты BCS")
    st.caption(
        "Загрузите один или несколько PDF-отчетов BCS. Отчет импортируется один раз, сохраняется в локальном кеше "
        "и автоматически подгружается при следующем запуске приложения."
    )

    uploader_col1, uploader_col2 = st.columns([2, 1])
    uploaded_files = uploader_col1.file_uploader(
        "Загрузить PDF-отчёты",
        type=["pdf"],
        accept_multiple_files=True,
        key="bcs_pdf_report_uploader",
    )
    pdftotext_ready = bool(pdftotext_available_fn())
    if not pdftotext_ready:
        st.warning("В системе не найден `pdftotext`, поэтому импорт PDF временно недоступен.")
    import_clicked = uploader_col2.button(
        "Импортировать PDF",
        disabled=not uploaded_files or not pdftotext_ready,
        key="bcs_pdf_report_import_button",
    )

    refreshed_imported_reports = imported_reports
    if import_clicked and uploaded_files:
        imported_count = 0
        duplicate_count = 0
        errors: list[str] = []
        for uploaded_file in uploaded_files:
            try:
                result = import_report(uploaded_file.getvalue(), source_name=uploaded_file.name)
            except BcsReportStoreError as err:
                errors.append(f"{uploaded_file.name}: {err}")
                continue
            if result.get("duplicate"):
                duplicate_count += 1
            elif result.get("imported"):
                imported_count += 1

        cache_clear = getattr(load_imported_reports_cached, "clear", None)
        if callable(cache_clear):
            cache_clear()
        refreshed_imported_reports = load_imported_reports_cached()
        if errors:
            for message in errors:
                st.error(message)
            st.caption("Подробности по этапам импорта и парсинга сохранены в логах ниже.")
        if imported_count or duplicate_count:
            flash = f"PDF импорт: новых отчетов {imported_count}, дублей пропущено {duplicate_count}."
            st.session_state["bcs_flash_message"] = flash
            st.rerun()

    metadata = refreshed_imported_reports.get("metadata", pd.DataFrame()).copy()
    account_summary = refreshed_imported_reports.get("account_summary", pd.DataFrame()).copy()
    open_positions = refreshed_imported_reports.get("open_positions", pd.DataFrame()).copy()
    closed_positions = refreshed_imported_reports.get("closed_positions", pd.DataFrame()).copy()
    warnings_df = refreshed_imported_reports.get("warnings", pd.DataFrame()).copy()
    logs_df = refreshed_imported_reports.get("logs", pd.DataFrame()).copy()

    render_pdf_logs_block(logs_df)

    if metadata.empty:
        if logs_df.empty:
            st.info("Импортированных PDF-отчетов пока нет.")
        else:
            st.warning("Импортированных PDF-отчетов пока нет, но в логах уже есть попытки импорта и ошибки.")
        return

    metric1, metric2, metric3, metric4, metric5 = st.columns(5)
    metric1.metric("Импортировано отчетов", f"{len(metadata):,}")
    metric2.metric("Счетов в кеше", f"{metadata.get('account_id', pd.Series(dtype='object')).dropna().astype(str).nunique():,}")
    metric3.metric("Открытых позиций", f"{len(open_positions):,}")
    metric4.metric("Закрытых сделок", f"{len(closed_positions):,}")
    metric5.metric("Ошибок в логах", f"{int(logs_df.get('level', pd.Series(dtype='object')).astype(str).str.upper().eq('ERROR').sum()):,}")

    account_options = sorted(metadata.get("account_id", pd.Series(dtype="object")).dropna().astype(str).unique().tolist())
    selected_account = st.selectbox(
        "Импортированный счёт",
        options=account_options,
        key="bcs_pdf_selected_account",
    )

    metadata_view = metadata[metadata.get("account_id", pd.Series(dtype="object")).astype(str).eq(selected_account)].copy()
    account_summary_view = account_summary[account_summary.get("account_id", pd.Series(dtype="object")).astype(str).eq(selected_account)].copy()
    open_view = open_positions[open_positions.get("account_id", pd.Series(dtype="object")).astype(str).eq(selected_account)].copy()
    closed_view = closed_positions[closed_positions.get("account_id", pd.Series(dtype="object")).astype(str).eq(selected_account)].copy()
    warnings_view = warnings_df[warnings_df.get("account_id", pd.Series(dtype="object")).astype(str).eq(selected_account)].copy()

    summary_tab, open_tab, history_tab, warnings_tab, imports_tab, logs_tab = st.tabs(
        ["Сводка", "Открытые позиции", "История", "Проблемы", "Импорты", "Логи"]
    )

    with summary_tab:
        latest_summary = account_summary_view.copy()
        if "assets_end" in latest_summary.columns:
            latest_summary = latest_summary.sort_values("assets_end", ascending=False)
        latest_row = latest_summary.iloc[0] if not latest_summary.empty else pd.Series(dtype="object")

        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
        summary_col1.metric("Активы на конец периода", format_number(pd.to_numeric(latest_row.get("assets_end"), errors="coerce")))
        summary_col2.metric("Пополнения", format_number(pd.to_numeric(latest_row.get("deposits"), errors="coerce")))
        summary_col3.metric("Выплаты", format_number(pd.to_numeric(latest_row.get("payouts"), errors="coerce")))
        summary_col4.metric("Финрезультат", format_number(pd.to_numeric(latest_row.get("financial_result"), errors="coerce")))

        hist_col1, hist_col2, hist_col3, hist_col4 = st.columns(4)
        realized_sum = pd.to_numeric(closed_view.get("total_result_report_currency"), errors="coerce").sum() if not closed_view.empty else 0.0
        wins = pd.to_numeric(closed_view.get("total_result_report_currency"), errors="coerce") > 0 if not closed_view.empty else pd.Series(dtype="bool")
        valid_trades = pd.to_numeric(closed_view.get("total_result_report_currency"), errors="coerce").notna() if not closed_view.empty else pd.Series(dtype="bool")
        win_rate = float(wins[valid_trades].mean() * 100.0) if not closed_view.empty and valid_trades.any() else None
        avg_holding_days = pd.to_numeric(closed_view.get("days_held"), errors="coerce").dropna().mean() if not closed_view.empty else None
        hist_col1.metric("Закрытых сделок", f"{len(closed_view):,}")
        hist_col2.metric("Реализованный итог", format_number(realized_sum))
        hist_col3.metric("Win rate", format_percent(win_rate))
        hist_col4.metric("Средний срок сделки", format_days(avg_holding_days))

        if not warnings_view.empty:
            for message in warnings_view["message"].dropna().astype(str).unique().tolist():
                st.warning(message)

        if not closed_view.empty:
            pnl_view = closed_view.copy()
            pnl_view["total_result_report_currency"] = pd.to_numeric(pnl_view.get("total_result_report_currency"), errors="coerce")
            top_history = pnl_view.sort_values("total_result_report_currency", ascending=False).head(10)[
                [column for column in ["instrument_name", "ticker", "asset_type", "open_date", "close_date", "days_held", "total_result_report_currency", "result_pct"] if column in pnl_view.columns]
            ]
            top_history = top_history.rename(
                columns={
                    "instrument_name": "Бумага",
                    "ticker": "Тикер",
                    "asset_type": "Тип",
                    "open_date": "Открыта",
                    "close_date": "Закрыта",
                    "days_held": "Дней в позиции",
                    "total_result_report_currency": "Финрезультат",
                    "result_pct": "Доходность, %",
                }
            )
            st.dataframe(top_history, use_container_width=True, hide_index=True)

    with open_tab:
        if open_view.empty:
            st.info("В импортированных отчетах нет открытых позиций по выбранному счету.")
        else:
            display = open_view[
                [
                    column
                    for column in [
                        "asset_type",
                        "instrument_name",
                        "ticker",
                        "parsed_ticker",
                        "ticker_resolution_status",
                        "suggested_ticker",
                        "suggested_name",
                        "open_date",
                        "quantity",
                        "buy_price_per_unit",
                        "current_price_per_unit",
                        "current_value_total",
                        "total_result_report_currency",
                        "result_pct",
                    ]
                    if column in open_view.columns
                ]
            ].rename(
                columns={
                    "asset_type": "Тип",
                    "instrument_name": "Бумага",
                    "ticker": "Тикер",
                    "parsed_ticker": "Тикер из PDF",
                    "ticker_resolution_status": "Статус тикера",
                    "suggested_ticker": "Вероятный тикер",
                    "suggested_name": "Вероятная бумага",
                    "open_date": "Открыта",
                    "quantity": "Количество",
                    "buy_price_per_unit": "Цена входа / шт",
                    "current_price_per_unit": "Текущая цена / шт",
                    "current_value_total": "Текущая стоимость",
                    "total_result_report_currency": "Финрезультат",
                    "result_pct": "Доходность, %",
                }
            )
            st.dataframe(display, use_container_width=True, hide_index=True)

    with history_tab:
        if closed_view.empty:
            st.info("Закрытых сделок в импортированных отчетах по выбранному счету нет.")
        else:
            display = closed_view[
                [
                    column
                    for column in [
                        "asset_type",
                        "instrument_name",
                        "ticker",
                        "parsed_ticker",
                        "ticker_resolution_status",
                        "suggested_ticker",
                        "suggested_name",
                        "open_date",
                        "close_date",
                        "days_held",
                        "quantity",
                        "buy_price_per_unit",
                        "sell_price_per_unit",
                        "total_result_report_currency",
                        "result_pct",
                    ]
                    if column in closed_view.columns
                ]
            ].rename(
                columns={
                    "asset_type": "Тип",
                    "instrument_name": "Бумага",
                    "ticker": "Тикер",
                    "parsed_ticker": "Тикер из PDF",
                    "ticker_resolution_status": "Статус тикера",
                    "suggested_ticker": "Вероятный тикер",
                    "suggested_name": "Вероятная бумага",
                    "open_date": "Открыта",
                    "close_date": "Закрыта",
                    "days_held": "Дней в позиции",
                    "quantity": "Количество",
                    "buy_price_per_unit": "Цена покупки / шт",
                    "sell_price_per_unit": "Цена продажи / шт",
                    "total_result_report_currency": "Финрезультат",
                    "result_pct": "Доходность, %",
                }
            )
            st.dataframe(display, use_container_width=True, hide_index=True)

    with warnings_tab:
        if warnings_view.empty:
            st.success("Критичных пропусков по выбранному счету не найдено.")
        else:
            st.dataframe(
                warnings_view.rename(
                    columns={
                        "position_scope": "Секция",
                        "asset_type": "Тип актива",
                        "ticker": "Тикер",
                        "parsed_ticker": "Тикер из PDF",
                        "instrument_name": "Бумага",
                        "suggested_ticker": "Вероятный тикер",
                        "suggested_name": "Вероятная бумага",
                        "ticker_resolution_status": "Статус тикера",
                        "ticker_resolution_confidence": "Уверенность",
                        "ticker_resolution_note": "Почему этот кандидат",
                        "message": "Что проверить / дозагрузить",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    with imports_tab:
        imports_view = metadata_view[
            [column for column in ["source_name", "period_start", "period_end", "open_positions_count", "closed_positions_count", "warnings_count", "has_open_positions_section", "has_closed_positions_section"] if column in metadata_view.columns]
        ].rename(
            columns={
                "source_name": "Файл",
                "period_start": "Период с",
                "period_end": "Период по",
                "open_positions_count": "Открытых позиций",
                "closed_positions_count": "Закрытых сделок",
                "warnings_count": "Warnings",
                "has_open_positions_section": "Есть секция открытых",
                "has_closed_positions_section": "Есть секция закрытых",
            }
        )
        st.dataframe(imports_view, use_container_width=True, hide_index=True)

    with logs_tab:
        render_pdf_logs_tab(logs_df=logs_df, selected_account=selected_account)


def render_pdf_logs_block(logs_df: pd.DataFrame) -> None:
    prepared = prepare_pdf_logs_frame(logs_df).head(30)
    if prepared.empty:
        return
    error_count = int(logs_df.get("level", pd.Series(dtype="object")).astype(str).str.upper().eq("ERROR").sum())
    warning_count = int(logs_df.get("level", pd.Series(dtype="object")).astype(str).str.upper().eq("WARNING").sum())
    with st.expander(
        f"Логи импорта PDF: ошибок {error_count}, warning {warning_count}, всего событий {len(logs_df)}",
        expanded=error_count > 0,
    ):
        st.dataframe(prepared, use_container_width=True, hide_index=True)


def render_pdf_logs_tab(*, logs_df: pd.DataFrame, selected_account: str) -> None:
    prepared = prepare_pdf_logs_frame(logs_df)
    if prepared.empty:
        st.info("Логи импорта по PDF пока не накоплены.")
        return

    file_options = ["Все файлы"] + sorted(prepared.get("Файл", pd.Series(dtype="object")).dropna().astype(str).unique().tolist())
    selected_file = st.selectbox("Файл", options=file_options, key="bcs_pdf_log_file")

    filtered = prepared.copy()
    if selected_account:
        account_series = filtered.get("Счет", pd.Series(index=filtered.index, dtype="object"))
        filtered = filtered[account_series.astype(str).eq(selected_account) | account_series.isna()].copy()
    if selected_file != "Все файлы":
        filtered = filtered[filtered.get("Файл", pd.Series(index=filtered.index, dtype="object")).astype(str).eq(selected_file)].copy()

    if filtered.empty:
        st.info("По выбранным фильтрам логов нет.")
        return

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    level_series = filtered.get("Уровень", pd.Series(dtype="object")).astype(str).str.upper()
    metric_col1.metric("Событий", f"{len(filtered):,}")
    metric_col2.metric("Ошибок", f"{int(level_series.eq('ERROR').sum()):,}")
    metric_col3.metric("Warning", f"{int(level_series.eq('WARNING').sum()):,}")
    st.dataframe(filtered, use_container_width=True, hide_index=True)


def prepare_pdf_logs_frame(logs_df: pd.DataFrame) -> pd.DataFrame:
    if logs_df is None or logs_df.empty:
        return pd.DataFrame(columns=["Время UTC", "Уровень", "Этап", "Файл", "Счет", "Сообщение", "Детали"])

    data = logs_df.copy()
    for column in ["created_at_utc", "level", "stage", "source_name", "account_id", "message", "details"]:
        if column not in data.columns:
            data[column] = pd.NA
    data["created_at_utc"] = pd.to_datetime(data["created_at_utc"], errors="coerce", utc=True)
    data = data.sort_values("created_at_utc", ascending=False, na_position="last")
    view = data.rename(
        columns={
            "created_at_utc": "Время UTC",
            "level": "Уровень",
            "stage": "Этап",
            "source_name": "Файл",
            "account_id": "Счет",
            "message": "Сообщение",
            "details": "Детали",
        }
    )
    columns = ["Время UTC", "Уровень", "Этап", "Файл", "Счет", "Сообщение", "Детали"]
    return view[[column for column in columns if column in view.columns]].copy()
