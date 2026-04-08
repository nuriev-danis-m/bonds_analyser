from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_CURRENCIES = {"RUB", "USD", "EUR", "CNY", "CHF", "GBP", "KZT", "AED"}
RUS_MONTHS = {
    "янв.": 1,
    "фев.": 2,
    "мар.": 3,
    "апр.": 4,
    "мая": 5,
    "май": 5,
    "июн.": 6,
    "июл.": 7,
    "авг.": 8,
    "сен.": 9,
    "сент.": 9,
    "окт.": 10,
    "ноя.": 11,
    "дек.": 12,
}
AMOUNT_TOKEN_RE = re.compile(r"[-+]?\d{1,3}(?: \d{3})*,\d+|[-+]?\d+,\d+")
PERCENT_TOKEN_RE = re.compile(r"[-+]?\d{1,3}(?: \d{3})*(?:[.,]\d+)%|[-+]?\d+(?:[.,]\d+)%")
DATE_TOKEN_RE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
UNIT_PRICE_RE = re.compile(
    r"(?<![A-ZА-ЯЁ0-9])"
    r"(?P<price>-?\d{1,3}(?: \d{3})*,\d+|-?\d+,\d+)\s*[₽$€£¥₸]?\s*×\s*(?P<qty>\d[\d\s]*)\s*шт\.",
    flags=re.I,
)
ACCOUNT_PERIOD_RE = re.compile(
    r"(?P<start>\d{2}\s+[А-Яа-яёЁ]{3,5}\.?\s+\d{4})\s*-\s*(?P<end>\d{2}\s+[А-Яа-яёЁ]{3,5}\.?\s+\d{4})"
)


class BcsReportParseError(RuntimeError):
    pass


@dataclass
class ParsedBcsReport:
    metadata: dict[str, Any]
    account_summary: pd.DataFrame
    open_positions: pd.DataFrame
    closed_positions: pd.DataFrame
    warnings: pd.DataFrame
    logs: pd.DataFrame
    raw_text: str


def pdftotext_available() -> bool:
    return shutil.which("pdftotext") is not None


def parse_bcs_report_pdf(pdf_bytes: bytes, *, source_name: str) -> ParsedBcsReport:
    logs_rows: list[dict[str, Any]] = []
    _append_log(logs_rows, source_name=source_name, stage="parse.start", level="INFO", message="Начат разбор PDF-отчета.")

    if not pdf_bytes:
        raise BcsReportParseError("PDF пустой.")
    if not pdftotext_available():
        raise BcsReportParseError("В системе не найден `pdftotext`; импорт PDF недоступен.")

    report_hash = hashlib.sha256(pdf_bytes).hexdigest()
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        stage="hash.ready",
        level="INFO",
        message="Рассчитан hash PDF.",
        details=f"sha256={report_hash}",
    )
    raw_text = _extract_pdf_text(pdf_bytes)
    if not raw_text.strip():
        raise BcsReportParseError("`pdftotext` не вернул текст из PDF.")
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        stage="pdftotext.ok",
        level="INFO",
        message="Текст извлечен из PDF через pdftotext.",
        details=f"chars={len(raw_text)}",
    )

    account_id = _extract_account_id(raw_text)
    if not account_id:
        raise BcsReportParseError("Не удалось определить номер счета/соглашения из PDF.")
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="account.detected",
        level="INFO",
        message="Распознан номер счета/соглашения.",
        details=account_id,
    )

    period_start, period_end = _extract_report_period(raw_text)
    if period_start is None or period_end is None:
        _append_log(
            logs_rows,
            source_name=source_name,
            report_hash=report_hash,
            account_id=account_id,
            stage="period.missing",
            level="WARNING",
            message="Период отчета не распознан.",
        )
    else:
        _append_log(
            logs_rows,
            source_name=source_name,
            report_hash=report_hash,
            account_id=account_id,
            stage="period.detected",
            level="INFO",
            message="Распознан период отчета.",
            details=f"{period_start.isoformat()}..{period_end.isoformat()}",
        )
    account_summary = _parse_account_summary(raw_text, account_id=account_id, source_name=source_name)
    summary_ready = not account_summary.empty and account_summary.notna().any(axis=None)
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="summary.parsed",
        level="INFO" if summary_ready else "WARNING",
        message="Разобрана сводка по счету." if summary_ready else "Сводка по счету распознана неполно.",
        details=f"rows={len(account_summary)}",
    )
    open_positions, closed_positions, warnings_df, stats = _parse_positions(
        raw_text,
        account_id=account_id,
        source_name=source_name,
        report_hash=report_hash,
        period_start=period_start,
        period_end=period_end,
    )
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="positions.parsed",
        level="INFO",
        message="Разобраны секции позиций.",
        details=(
            f"pages={int(stats['pages_count'])}; "
            f"open_rows={len(open_positions)}; "
            f"closed_rows={len(closed_positions)}; "
            f"warnings={len(warnings_df)}; "
            f"has_open={bool(stats['has_open_positions_section'])}; "
            f"has_closed={bool(stats['has_closed_positions_section'])}"
        ),
    )
    if not warnings_df.empty:
        _append_log(
            logs_rows,
            source_name=source_name,
            report_hash=report_hash,
            account_id=account_id,
            stage="positions.warnings",
            level="WARNING",
            message="При разборе позиций получены предупреждения.",
            details=f"warnings={len(warnings_df)}",
        )

    metadata = {
        "report_hash": report_hash,
        "source_name": source_name,
        "account_id": account_id,
        "period_start": period_start.isoformat() if period_start is not None else None,
        "period_end": period_end.isoformat() if period_end is not None else None,
        "open_positions_count": int(len(open_positions)),
        "closed_positions_count": int(len(closed_positions)),
        "warnings_count": int(len(warnings_df)),
        "pages_count": int(stats["pages_count"]),
        "has_open_positions_section": bool(stats["has_open_positions_section"]),
        "has_closed_positions_section": bool(stats["has_closed_positions_section"]),
    }
    _append_log(
        logs_rows,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="parse.finish",
        level="INFO",
        message="Разбор PDF завершен.",
        details=(
            f"open_positions={len(open_positions)}; "
            f"closed_positions={len(closed_positions)}; "
            f"warnings={len(warnings_df)}"
        ),
    )
    return ParsedBcsReport(
        metadata=metadata,
        account_summary=account_summary,
        open_positions=open_positions,
        closed_positions=closed_positions,
        warnings=warnings_df,
        logs=_logs_to_frame(logs_rows),
        raw_text=raw_text,
    )


def _append_log(
    rows: list[dict[str, Any]],
    *,
    source_name: str,
    stage: str,
    level: str,
    message: str,
    report_hash: str | None = None,
    account_id: str | None = None,
    details: str | None = None,
) -> None:
    rows.append(
        {
            "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "source_name": str(source_name or "").strip(),
            "report_hash": str(report_hash or "").strip() or pd.NA,
            "account_id": str(account_id or "").strip() or pd.NA,
            "stage": str(stage or "").strip(),
            "level": str(level or "").strip().upper(),
            "message": str(message or "").strip(),
            "details": str(details or "").strip() or pd.NA,
        }
    )


def _logs_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = ["created_at_utc", "source_name", "report_hash", "account_id", "stage", "level", "message", "details"]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[columns].copy()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    with tempfile.TemporaryDirectory(prefix="bcs_report_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        pdf_path = tmp_path / "report.pdf"
        txt_path = tmp_path / "report.txt"
        pdf_path.write_bytes(pdf_bytes)
        try:
            subprocess.run(
                ["pdftotext", "-layout", str(pdf_path), str(txt_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as err:
            stderr = (err.stderr or "").strip()
            raise BcsReportParseError(f"`pdftotext` завершился с ошибкой: {stderr or err}") from err
        return txt_path.read_text(encoding="utf-8", errors="ignore")


def _extract_account_id(text: str) -> str | None:
    marker = "По соглашениям:"
    if marker not in text:
        return None
    tail = text.split(marker, 1)[1]
    for line in tail.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        if "Период:" in candidate:
            continue
        return candidate
    return None


def _extract_report_period(text: str) -> tuple[date | None, date | None]:
    match = ACCOUNT_PERIOD_RE.search(text)
    if not match:
        return None, None
    return _parse_russian_date(match.group("start")), _parse_russian_date(match.group("end"))


def _parse_russian_date(value: str) -> date | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    parts = text.split()
    if len(parts) != 3:
        return None
    day_text, month_text, year_text = parts
    try:
        day = int(day_text)
        month = RUS_MONTHS[month_text]
        year = int(year_text)
        return date(year, month, day)
    except Exception:
        return None


def _parse_account_summary(text: str, *, account_id: str, source_name: str) -> pd.DataFrame:
    lines = text.splitlines()
    summary_idx: int | None = None
    for idx, line in enumerate(lines):
        if account_id not in line:
            continue
        if len(AMOUNT_TOKEN_RE.findall(line)) >= 6:
            summary_idx = idx
    if summary_idx is None:
        return pd.DataFrame(
            columns=[
                "source_name",
                "account_id",
                "assets_start",
                "assets_end",
                "deposits",
                "withdrawals",
                "payouts",
                "fees",
                "financial_result",
                "financial_result_pct",
            ]
        )

    summary_line = lines[summary_idx]
    amounts = AMOUNT_TOKEN_RE.findall(summary_line)
    if len(amounts) < 6:
        return pd.DataFrame(
            [
                {
                    "source_name": source_name,
                    "account_id": account_id,
                    "assets_start": pd.NA,
                    "assets_end": pd.NA,
                    "deposits": pd.NA,
                    "withdrawals": pd.NA,
                    "payouts": pd.NA,
                    "fees": pd.NA,
                    "financial_result": pd.NA,
                    "financial_result_pct": pd.NA,
                }
            ]
        )

    context_lines = lines[max(0, summary_idx - 2) : min(len(lines), summary_idx + 5)]
    fin_result = pd.NA
    fin_result_pct = pd.NA
    for line in context_lines:
        if line == summary_line:
            continue
        if pd.isna(fin_result):
            money = AMOUNT_TOKEN_RE.findall(line)
            if len(money) == 1:
                fin_result = _to_float(money[0])
        if pd.isna(fin_result_pct):
            pct = PERCENT_TOKEN_RE.findall(line)
            if pct:
                fin_result_pct = _to_float(pct[0].rstrip("%"))

    return pd.DataFrame(
        [
            {
                "source_name": source_name,
                "account_id": account_id,
                "assets_start": _to_float(amounts[0]),
                "assets_end": _to_float(amounts[1]),
                "deposits": _to_float(amounts[2]),
                "withdrawals": _to_float(amounts[3]),
                "payouts": _to_float(amounts[4]),
                "fees": _to_float(amounts[5]),
                "financial_result": fin_result,
                "financial_result_pct": fin_result_pct,
            }
        ]
    )


def _parse_positions(
    text: str,
    *,
    account_id: str,
    source_name: str,
    report_hash: str,
    period_start: date | None,
    period_end: date | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pages = [page for page in text.split("\f") if page.strip()]
    open_rows: list[dict[str, Any]] = []
    closed_rows: list[dict[str, Any]] = []
    warnings_rows: list[dict[str, Any]] = []

    has_open_positions_section = False
    has_closed_positions_section = False

    for page_index, page_text in enumerate(pages, start=1):
        position_scope, asset_type = _detect_page_context(page_text)
        if position_scope is None or asset_type is None:
            continue
        if position_scope == "open":
            has_open_positions_section = True
        if position_scope == "closed":
            has_closed_positions_section = True

        for block in _extract_table_blocks(page_text):
            row = _parse_position_block(
                block,
                position_scope=position_scope,
                asset_type=asset_type,
                page_index=page_index,
            )
            if row is None:
                continue
            row.update(
                {
                    "report_hash": report_hash,
                    "source_name": source_name,
                    "account_id": account_id,
                    "report_period_start": period_start.isoformat() if period_start is not None else None,
                    "report_period_end": period_end.isoformat() if period_end is not None else None,
                }
            )
            row_warnings = _row_warnings(row)
            warnings_rows.extend(
                {
                    "report_hash": report_hash,
                    "source_name": source_name,
                    "account_id": account_id,
                    "page_index": page_index,
                    "position_scope": position_scope,
                    "asset_type": asset_type,
                    "ticker": row.get("ticker"),
                    "instrument_name": row.get("instrument_name"),
                    "message": message,
                }
                for message in row_warnings
            )
            if position_scope == "open":
                open_rows.append(row)
            else:
                closed_rows.append(row)

    if not has_open_positions_section:
        warnings_rows.append(
            {
                "report_hash": report_hash,
                "source_name": source_name,
                "account_id": account_id,
                "page_index": pd.NA,
                "position_scope": "open",
                "asset_type": pd.NA,
                "ticker": pd.NA,
                "instrument_name": pd.NA,
                "message": "В PDF не найдена секция `Открытые позиции`; нужно проверить файл или дозагрузить отчет.",
            }
        )
    if not has_closed_positions_section:
        warnings_rows.append(
            {
                "report_hash": report_hash,
                "source_name": source_name,
                "account_id": account_id,
                "page_index": pd.NA,
                "position_scope": "closed",
                "asset_type": pd.NA,
                "ticker": pd.NA,
                "instrument_name": pd.NA,
                "message": "В PDF отсутствует секция `Закрытые позиции`; аналитика истории торговли будет неполной, нужен отчет с историей закрытых сделок.",
            }
        )

    open_df = pd.DataFrame(open_rows)
    closed_df = pd.DataFrame(closed_rows)
    warnings_df = pd.DataFrame(warnings_rows)
    return open_df, closed_df, warnings_df, {
        "pages_count": len(pages),
        "has_open_positions_section": has_open_positions_section,
        "has_closed_positions_section": has_closed_positions_section,
    }


def _detect_page_context(page_text: str) -> tuple[str | None, str | None]:
    footer_match = re.search(r"(Открытые позиции|Закрытые позиции)\s*>\s*(.+)$", page_text, flags=re.MULTILINE)
    if footer_match is not None:
        scope = "open" if footer_match.group(1).startswith("Открытые") else "closed"
        return scope, _normalize_asset_type(footer_match.group(2))

    if "Открытые позиции" in page_text:
        scope = "open"
    elif "Закрытые позиции" in page_text:
        scope = "closed"
    else:
        scope = None

    asset_type = None
    for candidate in ["Облигации", "Акции", "ETF", "ПИФ на брокерском счете"]:
        if re.search(rf"^\s*{re.escape(candidate)}\s*$", page_text, flags=re.MULTILINE):
            asset_type = candidate
            break
    return scope, asset_type


def _normalize_asset_type(value: str | None) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    normalized = " ".join(text.split())
    if normalized.startswith("ПИФ"):
        return "ПИФ на брокерском счете"
    return normalized


def _extract_table_blocks(page_text: str) -> list[list[str]]:
    lines = page_text.splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    in_table = False
    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped.startswith("ПРОДУКТ"):
            in_table = True
            current = []
            continue
        if not in_table:
            continue
        if stripped.startswith("*Для покупки") or stripped.startswith("*Указана") or stripped.startswith("Для получения консультации"):
            if current:
                blocks.append(current)
            break
        if not stripped:
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)
    return [block for block in blocks if not _is_noise_block(block)]


def _is_noise_block(block: list[str]) -> bool:
    cleaned = " ".join(part.strip() for part in block if part.strip())
    if not cleaned:
        return True
    if cleaned in {"ОТЧЁТА ₽", "ОТЧЕТА ₽"}:
        return True
    if cleaned.startswith("Период:"):
        return True
    return False


def _parse_position_block(
    block: list[str],
    *,
    position_scope: str,
    asset_type: str,
    page_index: int,
) -> dict[str, Any] | None:
    joined = "\n".join(block)
    dates = DATE_TOKEN_RE.findall(joined)
    unit_matches = _extract_unit_matches(block)
    currency, ticker = _extract_currency_and_ticker(block)
    result_pct = _extract_last_percent(joined)
    total_result = _extract_total_result(block, position_scope=position_scope)
    open_date = _parse_day_month_year(dates[0]) if dates else None
    close_date = _parse_day_month_year(dates[1]) if len(dates) > 1 else None

    quantity = unit_matches[0]["qty"] if unit_matches else pd.NA
    buy_price_per_unit = unit_matches[0]["price"] if unit_matches else pd.NA
    terminal_price_per_unit = unit_matches[1]["price"] if len(unit_matches) > 1 else pd.NA
    buy_total = buy_price_per_unit * quantity if not pd.isna(buy_price_per_unit) and not pd.isna(quantity) else pd.NA
    terminal_total = terminal_price_per_unit * quantity if not pd.isna(terminal_price_per_unit) and not pd.isna(quantity) else pd.NA

    row: dict[str, Any] = {
        "page_index": page_index,
        "position_scope": position_scope,
        "asset_type": asset_type,
        "instrument_name": _extract_instrument_name(block),
        "ticker": ticker,
        "currency": currency,
        "open_date": open_date.isoformat() if open_date is not None else None,
        "close_date": close_date.isoformat() if close_date is not None else None,
        "quantity": quantity,
        "buy_price_per_unit": buy_price_per_unit,
        "buy_total": buy_total,
        "result_pct": result_pct,
        "total_result_report_currency": total_result,
        "raw_block": joined,
    }

    if position_scope == "open":
        row["current_price_per_unit"] = terminal_price_per_unit
        row["current_value_total"] = terminal_total
    else:
        row["sell_price_per_unit"] = terminal_price_per_unit
        row["sell_total"] = terminal_total
        row["days_held"] = (close_date - open_date).days if open_date is not None and close_date is not None else pd.NA

    return row


def _extract_unit_matches(block: list[str]) -> list[dict[str, float]]:
    matches: list[dict[str, float]] = []
    for line in block:
        for match in UNIT_PRICE_RE.finditer(line):
            price = _to_float(match.group("price"))
            qty = _to_float(match.group("qty"))
            if pd.isna(price) or pd.isna(qty):
                continue
            matches.append({"price": float(price), "qty": float(qty)})
    return matches


def _extract_currency_and_ticker(block: list[str]) -> tuple[str | None, str | None]:
    for line in block:
        upper = line.upper()
        for currency in SUPPORTED_CURRENCIES:
            marker = f" {currency} "
            if marker not in f" {upper} ":
                continue
            tail = upper.split(currency, 1)[1]
            unit_match = UNIT_PRICE_RE.search(tail)
            if unit_match is not None:
                tail = tail[: unit_match.start()]
            tail = re.sub(r"\s+", " ", tail).strip()
            code_match = re.search(r"([A-Z0-9 ]{6,})$", tail)
            if code_match is None:
                return currency, None
            ticker = re.sub(r"\s+", "", code_match.group(1))
            ticker = re.sub(r"[^A-Z0-9]", "", ticker)
            if not ticker:
                return currency, None
            return currency, ticker
    return None, None


def _extract_last_percent(text: str) -> float | Any:
    matches = PERCENT_TOKEN_RE.findall(text)
    if not matches:
        return pd.NA
    return _to_float(matches[-1].rstrip("%"))


def _extract_total_result(block: list[str], *, position_scope: str) -> float | Any:
    after_percent = False
    for line in block:
        if PERCENT_TOKEN_RE.search(line):
            after_percent = True
            continue
        if not after_percent:
            continue
        if UNIT_PRICE_RE.search(line):
            continue
        amounts = AMOUNT_TOKEN_RE.findall(line)
        if len(amounts) == 1:
            return _to_float(amounts[0])

    if position_scope == "open":
        for line in block:
            if "Вкл. НКД" not in line:
                continue
            amounts = AMOUNT_TOKEN_RE.findall(line)
            if amounts:
                return _to_float(amounts[-1])
    return pd.NA


def _extract_instrument_name(block: list[str]) -> str:
    fragments: list[str] = []
    for line in block:
        if UNIT_PRICE_RE.search(line):
            continue
        if any(currency in line.upper() for currency in SUPPORTED_CURRENCIES):
            continue
        if PERCENT_TOKEN_RE.search(line) and len(AMOUNT_TOKEN_RE.findall(line)) <= 1:
            continue

        candidate = line
        date_match = DATE_TOKEN_RE.search(candidate)
        amount_match = AMOUNT_TOKEN_RE.search(candidate)
        if date_match is not None:
            candidate = candidate[: date_match.start()]
        elif amount_match is not None:
            candidate = candidate[: amount_match.start()]
        candidate = " ".join(candidate.split()).strip()
        if not candidate:
            continue
        if re.fullmatch(r"[A-ZА-ЯЁ]{1,4}", candidate):
            continue
        if candidate not in fragments:
            fragments.append(candidate)
    return " ".join(fragments).strip()


def _row_warnings(row: dict[str, Any]) -> list[str]:
    messages: list[str] = []
    if not str(row.get("ticker") or "").strip():
        messages.append("Не удалось распознать тикер/ISIN бумаги; нужно проверить PDF или дозагрузить данные вручную.")
    if pd.isna(row.get("quantity")):
        messages.append("Не удалось распознать количество бумаг; нужно проверить формат строки в PDF.")
    if not str(row.get("instrument_name") or "").strip():
        messages.append("Не удалось распознать название бумаги; нужно проверить PDF.")
    if row.get("position_scope") == "closed" and not str(row.get("close_date") or "").strip():
        messages.append("Для закрытой позиции не распознана дата закрытия; аналитика истории может быть неполной.")
    return messages


def _parse_day_month_year(value: str) -> date | None:
    try:
        return datetime.strptime(value, "%d.%m.%Y").date()
    except Exception:
        return None


def _to_float(value: str | float | int | None) -> float | Any:
    text = str(value or "").strip()
    if not text:
        return pd.NA
    normalized = text.replace(" ", "").replace(",", ".")
    try:
        return float(normalized)
    except Exception:
        return pd.NA
