from __future__ import annotations

import pandas as pd

from bond_analyzer.workspace_pdf_reports import prepare_pdf_logs_frame


def test_prepare_pdf_logs_frame_normalizes_columns_and_sorts_desc() -> None:
    logs_df = pd.DataFrame(
        [
            {
                "created_at_utc": "2026-04-08T10:00:00Z",
                "level": "warning",
                "stage": "parse",
                "source_name": "older.pdf",
                "account_id": "ACC1",
                "message": "older",
            },
            {
                "created_at_utc": "2026-04-08T12:00:00Z",
                "level": "error",
                "stage": "store.write",
                "source_name": "newer.pdf",
                "account_id": "ACC2",
                "message": "newer",
                "details": "disk full",
            },
        ]
    )

    frame = prepare_pdf_logs_frame(logs_df)

    assert frame.columns.tolist() == ["Время UTC", "Уровень", "Этап", "Файл", "Счет", "Сообщение", "Детали"]
    assert frame.iloc[0]["Файл"] == "newer.pdf"
    assert frame.iloc[1]["Файл"] == "older.pdf"
    assert frame.iloc[0]["Детали"] == "disk full"


def test_prepare_pdf_logs_frame_returns_empty_schema_for_empty_logs() -> None:
    frame = prepare_pdf_logs_frame(pd.DataFrame())
    assert frame.empty
    assert frame.columns.tolist() == ["Время UTC", "Уровень", "Этап", "Файл", "Счет", "Сообщение", "Детали"]


if __name__ == "__main__":
    test_prepare_pdf_logs_frame_normalizes_columns_and_sorts_desc()
    test_prepare_pdf_logs_frame_returns_empty_schema_for_empty_logs()
    print("ok")
