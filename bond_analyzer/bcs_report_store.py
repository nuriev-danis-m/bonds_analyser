from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from bond_analyzer.bcs_report_parser import BcsReportParseError, ParsedBcsReport, parse_bcs_report_pdf
from bond_analyzer.moex_client import MoexIssClient


CACHE_DIR = Path.home() / ".cache" / "moexbonds" / "bcs_reports"
REPORTS_DIR = CACHE_DIR / "reports"
ATTEMPTS_LOG_PATH = CACHE_DIR / "import_attempts.csv"
LOG_COLUMNS = [
    "created_at_utc",
    "attempt_id",
    "source_name",
    "report_hash",
    "account_id",
    "stage",
    "level",
    "message",
    "details",
]
RECONCILIATION_LOG_COLUMNS = [
    "created_at_utc",
    "account_id",
    "SECID",
    "POSITION_NAME",
    "quantity_live",
    "quantity_pdf",
    "reconciliation_status",
    "level",
    "message",
    "details",
]
RECONCILIATION_WARNING_COLUMNS = [
    "account_id",
    "SECID",
    "POSITION_NAME",
    "quantity_live",
    "quantity_pdf",
    "reconciliation_status",
    "message",
]


class BcsReportStoreError(RuntimeError):
    pass


@dataclass
class ImportedBcsReports:
    metadata: pd.DataFrame
    account_summary: pd.DataFrame
    open_positions: pd.DataFrame
    closed_positions: pd.DataFrame
    warnings: pd.DataFrame
    logs: pd.DataFrame


def reconcile_live_portfolio_with_imported_reports(
    live_positions: pd.DataFrame,
    imported_reports: ImportedBcsReports | dict[str, pd.DataFrame] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = live_positions.copy() if live_positions is not None else pd.DataFrame()
    if data.empty:
        return data, pd.DataFrame(columns=RECONCILIATION_WARNING_COLUMNS), pd.DataFrame(columns=RECONCILIATION_LOG_COLUMNS)

    for column in [
        "purchase_date",
        "purchase_date_source",
        "purchase_qty_pdf",
        "purchase_position_name_pdf",
        "purchase_report_hash",
        "purchase_report_period_end",
        "reconciliation_status",
        "reconciliation_note",
        "reconciliation_match_method",
        "reconciliation_match_score",
    ]:
        if column not in data.columns:
            data[column] = pd.NA

    latest_metadata, latest_open_positions = _select_latest_pdf_positions(imported_reports)
    imported_accounts = set(latest_metadata.get("account_key", pd.Series(dtype="object")).dropna().astype(str).tolist())

    logs_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []

    for idx, row in data.iterrows():
        account_id = _safe_str(row.get("account"))
        account_key = _normalize_account_key(account_id)
        position_name = _position_label_from_row(row)
        secid = _safe_str(row.get("SECID"))
        quantity_live = _safe_float(row.get("quantity"))

        if not account_key or account_key not in imported_accounts:
            _set_reconciliation_result(
                data,
                idx,
                status="account_not_imported",
                note="Для счета нет импортированного PDF-отчета BCS.",
            )
            _append_reconciliation_issue(
                warning_rows,
                logs_rows,
                account_id=account_id,
                secid=secid,
                position_name=position_name,
                quantity_live=quantity_live,
                quantity_pdf=None,
                status="account_not_imported",
                level="WARNING",
                message="Для текущего счета нет импортированного PDF-отчета; дата покупки не подтверждена.",
                details="Нужно импортировать свежий PDF по этому счету.",
            )
            continue

        account_positions = latest_open_positions[latest_open_positions["account_key"].astype(str).eq(account_key)].copy()
        if account_positions.empty:
            _set_reconciliation_result(
                data,
                idx,
                status="position_missing_in_pdf",
                note="В последнем PDF по счету не найдено открытых позиций для сверки.",
            )
            _append_reconciliation_issue(
                warning_rows,
                logs_rows,
                account_id=account_id,
                secid=secid,
                position_name=position_name,
                quantity_live=quantity_live,
                quantity_pdf=None,
                status="position_missing_in_pdf",
                level="WARNING",
                message="В последнем PDF по счету не найдено открытых позиций для сверки.",
                details="Счет импортирован, но набор открытых позиций в PDF пустой или не совпал с текущим live snapshot.",
            )
            continue

        match = _pick_pdf_candidate_for_live_row(row, account_positions)
        if match is None:
            _set_reconciliation_result(
                data,
                idx,
                status="position_missing_in_pdf",
                note="Позиция не сопоставлена с открытой позицией из PDF.",
            )
            _append_reconciliation_issue(
                warning_rows,
                logs_rows,
                account_id=account_id,
                secid=secid,
                position_name=position_name,
                quantity_live=quantity_live,
                quantity_pdf=None,
                status="position_missing_in_pdf",
                level="WARNING",
                message="Позиция не сопоставлена с открытой позицией из PDF.",
                details="Не найден кандидат по тикеру/ISIN/названию в последнем PDF по счету.",
            )
            continue

        if match["ambiguous"]:
            _set_reconciliation_result(
                data,
                idx,
                status="multiple_matches",
                note=match["details"],
                match_method=match["match_method"],
                match_score=match["score"],
            )
            _append_reconciliation_issue(
                warning_rows,
                logs_rows,
                account_id=account_id,
                secid=secid,
                position_name=position_name,
                quantity_live=quantity_live,
                quantity_pdf=_safe_float(match["row"].get("quantity")),
                status="multiple_matches",
                level="WARNING",
                message="Для позиции найдено несколько равносильных кандидатов в PDF; нужна ручная проверка.",
                details=match["details"],
            )
            continue

        matched_row = match["row"]
        quantity_pdf = _safe_float(matched_row.get("quantity"))
        open_date = _safe_str(matched_row.get("open_date")) or None
        data.at[idx, "purchase_qty_pdf"] = quantity_pdf if quantity_pdf is not None else pd.NA
        data.at[idx, "purchase_position_name_pdf"] = _safe_str(matched_row.get("instrument_name")) or pd.NA
        data.at[idx, "purchase_report_hash"] = _safe_str(matched_row.get("report_hash")) or pd.NA
        data.at[idx, "purchase_report_period_end"] = _safe_str(matched_row.get("report_period_end")) or pd.NA
        data.at[idx, "reconciliation_match_method"] = match["match_method"]
        data.at[idx, "reconciliation_match_score"] = float(match["score"])

        if open_date:
            data.at[idx, "purchase_date"] = open_date
            data.at[idx, "purchase_date_source"] = "BCS PDF"

        if not open_date:
            _set_reconciliation_result(
                data,
                idx,
                status="date_missing",
                note="Позиция сопоставлена с PDF, но в блоке позиции не удалось извлечь дату покупки.",
                match_method=match["match_method"],
                match_score=match["score"],
            )
            _append_reconciliation_issue(
                warning_rows,
                logs_rows,
                account_id=account_id,
                secid=secid,
                position_name=position_name,
                quantity_live=quantity_live,
                quantity_pdf=quantity_pdf,
                status="date_missing",
                level="WARNING",
                message="Позиция сопоставлена с PDF, но дата покупки не извлечена.",
                details=match["details"],
            )
            continue

        if match["qty_match"]:
            status = "resolved" if match["match_method"] == "ticker" else "resolved_name_match"
            _set_reconciliation_result(
                data,
                idx,
                status=status,
                note=match["details"],
                match_method=match["match_method"],
                match_score=match["score"],
            )
            continue

        _set_reconciliation_result(
            data,
            idx,
            status="qty_mismatch",
            note=match["details"],
            match_method=match["match_method"],
            match_score=match["score"],
        )
        _append_reconciliation_issue(
            warning_rows,
            logs_rows,
            account_id=account_id,
            secid=secid,
            position_name=position_name,
            quantity_live=quantity_live,
            quantity_pdf=quantity_pdf,
            status="qty_mismatch",
            level="WARNING",
            message="Количество бумаги в live BCS и PDF не совпадает.",
            details=match["details"],
        )

    warnings_df = _reconciliation_warnings_to_frame(warning_rows)
    logs_df = _reconciliation_logs_to_frame(logs_rows)
    return data, warnings_df, logs_df


def import_bcs_report(pdf_bytes: bytes, *, source_name: str) -> dict[str, Any]:
    attempt_id = uuid4().hex
    attempt_logs: list[dict[str, Any]] = []
    _append_log(
        attempt_logs,
        attempt_id=attempt_id,
        source_name=source_name,
        stage="import.start",
        level="INFO",
        message="Начат импорт PDF-отчета.",
    )
    try:
        parsed = parse_bcs_report_pdf(pdf_bytes, source_name=source_name)
    except BcsReportParseError as exc:
        _append_log(
            attempt_logs,
            attempt_id=attempt_id,
            source_name=source_name,
            stage="import.error",
            level="ERROR",
            message="Импорт PDF завершился ошибкой.",
            details=str(exc),
        )
        _append_attempt_logs(_logs_to_frame(attempt_logs))
        raise BcsReportStoreError(str(exc)) from exc

    parsed = _apply_bond_ticker_suggestions(parsed)
    report_hash = str(parsed.metadata["report_hash"])
    account_id = parsed.metadata.get("account_id")
    report_dir = REPORTS_DIR / report_hash
    existed = report_dir.exists()
    report_logs = _ensure_logs_frame(parsed.logs)
    report_logs["attempt_id"] = attempt_id
    parsed.logs = report_logs
    if existed:
        _append_log(
            attempt_logs,
            attempt_id=attempt_id,
            source_name=source_name,
            report_hash=report_hash,
            account_id=account_id,
            stage="import.duplicate",
            level="WARNING",
            message="Файл уже был импортирован ранее; повторная запись пропущена.",
        )
        _append_attempt_logs(_logs_to_frame(attempt_logs))
        return {
            "imported": False,
            "duplicate": True,
            "report_hash": report_hash,
            "account_id": account_id,
            "source_name": parsed.metadata.get("source_name"),
            "attempt_id": attempt_id,
        }

    _append_log(
        attempt_logs,
        attempt_id=attempt_id,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="store.write",
        level="INFO",
        message="Разобранный отчет сохраняется в локальный кеш.",
        details=str(report_dir),
    )
    _write_parsed_report(report_dir, parsed, extra_logs=_logs_to_frame(attempt_logs))
    _append_log(
        attempt_logs,
        attempt_id=attempt_id,
        source_name=source_name,
        report_hash=report_hash,
        account_id=account_id,
        stage="import.finish",
        level="INFO",
        message="Импорт PDF успешно завершен.",
    )
    _append_attempt_logs(_logs_to_frame(attempt_logs))
    return {
        "imported": True,
        "duplicate": False,
        "report_hash": report_hash,
        "account_id": account_id,
        "source_name": parsed.metadata.get("source_name"),
        "attempt_id": attempt_id,
    }


def load_imported_bcs_reports() -> ImportedBcsReports:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict[str, Any]] = []
    account_frames: list[pd.DataFrame] = []
    open_frames: list[pd.DataFrame] = []
    closed_frames: list[pd.DataFrame] = []
    warning_frames: list[pd.DataFrame] = []
    log_frames: list[pd.DataFrame] = [_read_logs_csv(ATTEMPTS_LOG_PATH)]

    for report_dir in sorted(REPORTS_DIR.iterdir()):
        if not report_dir.is_dir():
            continue
        metadata_path = report_dir / "metadata.json"
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        metadata_rows.append(metadata)
        account_frames.append(_read_csv(report_dir / "account_summary.csv"))
        open_frames.append(_read_csv(report_dir / "open_positions.csv"))
        closed_frames.append(_read_csv(report_dir / "closed_positions.csv"))
        warning_frames.append(_read_csv(report_dir / "warnings.csv"))
        log_frames.append(_read_logs_csv(report_dir / "logs.csv"))

    metadata_df = pd.DataFrame(metadata_rows).sort_values(["account_id", "period_end", "source_name"], ascending=[True, True, True]) if metadata_rows else pd.DataFrame()
    return ImportedBcsReports(
        metadata=metadata_df.reset_index(drop=True) if not metadata_df.empty else metadata_df,
        account_summary=_concat_frames(account_frames),
        open_positions=_concat_frames(open_frames),
        closed_positions=_concat_frames(closed_frames),
        warnings=_concat_frames(warning_frames),
        logs=_concat_logs(log_frames),
    )


def _write_parsed_report(report_dir: Path, parsed: ParsedBcsReport, *, extra_logs: pd.DataFrame | None = None) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metadata.json").write_text(
        json.dumps(parsed.metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(report_dir / "account_summary.csv", parsed.account_summary)
    _write_csv(report_dir / "open_positions.csv", parsed.open_positions)
    _write_csv(report_dir / "closed_positions.csv", parsed.closed_positions)
    _write_csv(report_dir / "warnings.csv", parsed.warnings)
    logs = _concat_logs([parsed.logs, extra_logs if extra_logs is not None else pd.DataFrame()])
    _write_csv(report_dir / "logs.csv", logs)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    frame = df.copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    valid = [frame for frame in frames if frame is not None and not frame.empty]
    if not valid:
        return pd.DataFrame()
    return pd.concat(valid, ignore_index=True, sort=False)


def _append_log(
    rows: list[dict[str, Any]],
    *,
    attempt_id: str,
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
            "attempt_id": attempt_id,
            "source_name": _safe_str(source_name),
            "report_hash": _safe_str(report_hash) or pd.NA,
            "account_id": _safe_str(account_id) or pd.NA,
            "stage": _safe_str(stage),
            "level": _safe_str(level).upper(),
            "message": _safe_str(message),
            "details": _safe_str(details) or pd.NA,
        }
    )


def _logs_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=LOG_COLUMNS)
    frame = pd.DataFrame(rows)
    return _ensure_logs_frame(frame)


def _ensure_logs_frame(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=LOG_COLUMNS)
    frame = df.copy()
    for column in LOG_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[LOG_COLUMNS].copy()


def _append_attempt_logs(df: pd.DataFrame) -> None:
    frame = _ensure_logs_frame(df)
    if frame.empty:
        return
    ATTEMPTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_logs_csv(ATTEMPTS_LOG_PATH)
    combined = _concat_logs([existing, frame])
    combined.to_csv(ATTEMPTS_LOG_PATH, index=False, encoding="utf-8")


def _bundle_frame(
    imported_reports: ImportedBcsReports | dict[str, pd.DataFrame] | None,
    field_name: str,
) -> pd.DataFrame:
    if imported_reports is None:
        return pd.DataFrame()
    if isinstance(imported_reports, ImportedBcsReports):
        value = getattr(imported_reports, field_name, pd.DataFrame())
    elif isinstance(imported_reports, dict):
        value = imported_reports.get(field_name, pd.DataFrame())
    else:
        return pd.DataFrame()
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _select_latest_pdf_positions(
    imported_reports: ImportedBcsReports | dict[str, pd.DataFrame] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = _bundle_frame(imported_reports, "metadata")
    open_positions = _bundle_frame(imported_reports, "open_positions")
    if metadata.empty:
        return pd.DataFrame(), pd.DataFrame()

    meta = metadata.copy()
    meta["account_key"] = meta.get("account_id", pd.Series(index=meta.index, dtype="object")).apply(_normalize_account_key)
    meta["period_end_dt"] = pd.to_datetime(meta.get("period_end"), errors="coerce")
    latest_period_end = meta.groupby("account_key")["period_end_dt"].transform("max")
    if latest_period_end.notna().any():
        meta = meta[latest_period_end.isna() | meta["period_end_dt"].eq(latest_period_end)].copy()
    latest_hashes = set(meta.get("report_hash", pd.Series(dtype="object")).dropna().astype(str).tolist())

    positions = open_positions.copy()
    if not positions.empty:
        positions["account_key"] = positions.get("account_id", pd.Series(index=positions.index, dtype="object")).apply(_normalize_account_key)
        if latest_hashes and "report_hash" in positions.columns:
            positions = positions[positions["report_hash"].astype(str).isin(latest_hashes)].copy()
        elif "report_period_end" in positions.columns:
            positions["report_period_end_dt"] = pd.to_datetime(positions.get("report_period_end"), errors="coerce")
            latest_pos_period_end = positions.groupby("account_key")["report_period_end_dt"].transform("max")
            if latest_pos_period_end.notna().any():
                positions = positions[latest_pos_period_end.isna() | positions["report_period_end_dt"].eq(latest_pos_period_end)].copy()
    return meta.reset_index(drop=True), positions.reset_index(drop=True)


def _pick_pdf_candidate_for_live_row(row: pd.Series, account_positions: pd.DataFrame) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for _, candidate_row in account_positions.iterrows():
        score, match_method, qty_match, details = _score_pdf_candidate(row, candidate_row)
        if score <= 0:
            continue
        candidates.append(
            {
                "row": candidate_row,
                "score": float(score),
                "match_method": match_method,
                "qty_match": bool(qty_match),
                "details": details,
            }
        )

    if not candidates:
        return None

    candidates = sorted(
        candidates,
        key=lambda item: (
            -item["score"],
            0 if item["match_method"] == "ticker" else 1,
            _safe_str(item["row"].get("ticker")),
            _safe_str(item["row"].get("instrument_name")),
        ),
    )
    best = candidates[0]
    if best["score"] < 60.0:
        return None

    if len(candidates) > 1 and abs(best["score"] - candidates[1]["score"]) < 1e-9:
        return {
            "row": best["row"],
            "score": best["score"],
            "match_method": best["match_method"],
            "qty_match": best["qty_match"],
            "details": best["details"],
            "ambiguous": True,
        }

    return {
        "row": best["row"],
        "score": best["score"],
        "match_method": best["match_method"],
        "qty_match": best["qty_match"],
        "details": best["details"],
        "ambiguous": False,
    }


def _score_pdf_candidate(live_row: pd.Series, pdf_row: pd.Series) -> tuple[float, str, bool, str]:
    live_secid = _normalize_code(live_row.get("SECID"))
    live_isin = _normalize_code(live_row.get("ISIN"))
    live_name = _normalize_text(_position_label_from_row(live_row))
    live_qty = _safe_float(live_row.get("quantity"))

    pdf_ticker = _normalize_code(pdf_row.get("ticker"))
    pdf_name = _normalize_text(pdf_row.get("instrument_name"))
    pdf_qty = _safe_float(pdf_row.get("quantity"))

    score = 0.0
    reasons: list[str] = []
    match_method = ""

    if pdf_ticker and live_secid and pdf_ticker == live_secid:
        score += 100.0
        reasons.append("совпал тикер/SECID")
        match_method = "ticker"
    elif pdf_ticker and live_isin and pdf_ticker == live_isin:
        score += 90.0
        reasons.append("тикер из PDF совпал с ISIN live-позиции")
        match_method = "ticker"

    if live_name and pdf_name:
        if live_name == pdf_name:
            score += 60.0
            reasons.append("совпало название бумаги")
            if not match_method:
                match_method = "name"
        elif live_name in pdf_name or pdf_name in live_name:
            score += 40.0
            reasons.append("название бумаги частично совпало")
            if not match_method:
                match_method = "name"
        else:
            ratio = SequenceMatcher(a=live_name, b=pdf_name).ratio()
            if ratio >= 0.92:
                score += 50.0
                reasons.append(f"название бумаги похоже ({ratio:.2f})")
                if not match_method:
                    match_method = "name"
            elif ratio >= 0.85:
                score += 35.0
                reasons.append(f"название бумаги близко ({ratio:.2f})")
                if not match_method:
                    match_method = "name"

    qty_match = False
    if live_qty is not None and pdf_qty is not None:
        qty_match = abs(live_qty - pdf_qty) < 1e-9
        if qty_match:
            score += 20.0
            reasons.append("совпало количество")
        else:
            reasons.append(f"количество live={live_qty:g}, pdf={pdf_qty:g}")

    return score, match_method or "name", qty_match, "; ".join(reasons)


def _set_reconciliation_result(
    data: pd.DataFrame,
    index: Any,
    *,
    status: str,
    note: str,
    match_method: str | None = None,
    match_score: float | None = None,
) -> None:
    data.at[index, "reconciliation_status"] = status
    data.at[index, "reconciliation_note"] = note
    if match_method:
        data.at[index, "reconciliation_match_method"] = match_method
    if match_score is not None:
        data.at[index, "reconciliation_match_score"] = float(match_score)


def _append_reconciliation_issue(
    warning_rows: list[dict[str, Any]],
    logs_rows: list[dict[str, Any]],
    *,
    account_id: str,
    secid: str,
    position_name: str,
    quantity_live: float | None,
    quantity_pdf: float | None,
    status: str,
    level: str,
    message: str,
    details: str,
) -> None:
    warning_rows.append(
        {
            "account_id": account_id or pd.NA,
            "SECID": secid or pd.NA,
            "POSITION_NAME": position_name or pd.NA,
            "quantity_live": quantity_live if quantity_live is not None else pd.NA,
            "quantity_pdf": quantity_pdf if quantity_pdf is not None else pd.NA,
            "reconciliation_status": status,
            "message": message,
        }
    )
    logs_rows.append(
        {
            "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "account_id": account_id or pd.NA,
            "SECID": secid or pd.NA,
            "POSITION_NAME": position_name or pd.NA,
            "quantity_live": quantity_live if quantity_live is not None else pd.NA,
            "quantity_pdf": quantity_pdf if quantity_pdf is not None else pd.NA,
            "reconciliation_status": status,
            "level": str(level).upper(),
            "message": message,
            "details": details or pd.NA,
        }
    )


def _reconciliation_warnings_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=RECONCILIATION_WARNING_COLUMNS)
    frame = pd.DataFrame(rows)
    for column in RECONCILIATION_WARNING_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[RECONCILIATION_WARNING_COLUMNS].copy()
    return frame.drop_duplicates(
        subset=["account_id", "SECID", "POSITION_NAME", "quantity_live", "quantity_pdf", "reconciliation_status", "message"],
        keep="last",
    ).reset_index(drop=True)


def _reconciliation_logs_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=RECONCILIATION_LOG_COLUMNS)
    frame = pd.DataFrame(rows)
    for column in RECONCILIATION_LOG_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[RECONCILIATION_LOG_COLUMNS].copy()
    if "created_at_utc" in frame.columns:
        frame = frame.sort_values("created_at_utc", ascending=False, na_position="last")
    return frame.drop_duplicates(
        subset=["created_at_utc", "account_id", "SECID", "POSITION_NAME", "reconciliation_status", "level", "message", "details"],
        keep="last",
    ).reset_index(drop=True)


def _position_label_from_row(row: pd.Series) -> str:
    for key in ("POSITION_NAME", "displayName", "SECNAME", "instrument_name", "ticker", "SECID"):
        text = _safe_str(row.get(key))
        if text:
            return text
    return "n/a"


def _normalize_account_key(value: Any) -> str:
    return _normalize_text(value).replace(" ", "")


def _safe_float(value: Any) -> float | None:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return None
    return float(numeric)


def _read_logs_csv(path: Path) -> pd.DataFrame:
    frame = _read_csv(path)
    return _ensure_logs_frame(frame)


def _concat_logs(frames: list[pd.DataFrame]) -> pd.DataFrame:
    valid = [_ensure_logs_frame(frame) for frame in frames if frame is not None and not frame.empty]
    if not valid:
        return pd.DataFrame(columns=LOG_COLUMNS)
    combined = pd.concat(valid, ignore_index=True, sort=False)
    combined = combined.drop_duplicates(
        subset=["created_at_utc", "attempt_id", "source_name", "report_hash", "account_id", "stage", "level", "message", "details"],
        keep="last",
    )
    if "created_at_utc" in combined.columns:
        combined = combined.sort_values("created_at_utc", ascending=False, na_position="last")
    return combined.reset_index(drop=True)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


@lru_cache(maxsize=1)
def _load_bond_resolution_universe() -> pd.DataFrame:
    snapshot = MoexIssClient().fetch_bonds_snapshot()
    if snapshot is None or snapshot.empty:
        return pd.DataFrame(columns=["SECID", "ISIN", "SHORTNAME", "SECNAME", "secid_norm", "isin_norm", "name_norm", "short_norm", "series_tokens"])

    data = snapshot.copy()
    for column in ["SECID", "ISIN", "SHORTNAME", "SECNAME"]:
        if column not in data.columns:
            data[column] = pd.NA
    data["secid_norm"] = data["SECID"].apply(_normalize_code)
    data["isin_norm"] = data["ISIN"].apply(_normalize_code)
    data["name_norm"] = data["SECNAME"].apply(_normalize_text)
    data["short_norm"] = data["SHORTNAME"].apply(_normalize_text)
    data["series_tokens"] = (
        data["SECNAME"].fillna("").astype(str) + " " + data["SHORTNAME"].fillna("").astype(str)
    ).apply(_extract_series_tokens)
    data = data[data["secid_norm"].astype(str).ne("")]
    data = data.sort_values(["SECID"]).drop_duplicates(subset=["secid_norm"], keep="first")
    return data[["SECID", "ISIN", "SHORTNAME", "SECNAME", "secid_norm", "isin_norm", "name_norm", "short_norm", "series_tokens"]].reset_index(drop=True)


def _apply_bond_ticker_suggestions(parsed: ParsedBcsReport) -> ParsedBcsReport:
    logs = _ensure_logs_frame(parsed.logs)
    try:
        universe = _load_bond_resolution_universe()
    except Exception as exc:  # noqa: BLE001
        logs = _concat_logs(
            [
                logs,
                _logs_to_frame(
                    [
                        {
                            "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                            "attempt_id": pd.NA,
                            "source_name": parsed.metadata.get("source_name"),
                            "report_hash": parsed.metadata.get("report_hash"),
                            "account_id": parsed.metadata.get("account_id"),
                            "stage": "ticker.suggestion.error",
                            "level": "WARNING",
                            "message": "Не удалось загрузить MOEX bond universe для восстановления тикеров.",
                            "details": str(exc),
                        }
                    ]
                ),
            ]
        )
        parsed.logs = logs
        return parsed

    open_positions, open_logs, open_updates = _suggest_tickers_for_frame(parsed.open_positions, universe)
    closed_positions, closed_logs, closed_updates = _suggest_tickers_for_frame(parsed.closed_positions, universe)
    warnings_df = _apply_ticker_suggestions_to_warnings(parsed.warnings, open_updates + closed_updates)

    parsed.open_positions = open_positions
    parsed.closed_positions = closed_positions
    parsed.warnings = warnings_df
    parsed.logs = _concat_logs([logs, open_logs, closed_logs])
    return parsed


def _suggest_tickers_for_frame(
    frame: pd.DataFrame,
    universe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else pd.DataFrame(), pd.DataFrame(columns=LOG_COLUMNS), []

    data = frame.copy()
    updates: list[dict[str, Any]] = []
    logs_rows: list[dict[str, Any]] = []

    for extra_column in ["parsed_ticker", "suggested_ticker", "suggested_name", "ticker_resolution_status", "ticker_resolution_confidence", "ticker_resolution_note"]:
        if extra_column not in data.columns:
            data[extra_column] = pd.NA

    for idx, row in data.iterrows():
        asset_type = _safe_str(row.get("asset_type")).lower()
        if "облига" not in asset_type:
            continue

        current_ticker = _normalize_code(row.get("ticker"))
        partial_code = current_ticker or _extract_partial_code(_safe_str(row.get("raw_block")))
        is_known = _ticker_known_in_universe(current_ticker, universe)
        if current_ticker and is_known:
            data.at[idx, "parsed_ticker"] = current_ticker
            data.at[idx, "ticker_resolution_status"] = "Из PDF"
            continue

        suggestion = _suggest_bond_ticker(row, universe)
        if suggestion is None:
            continue

        original_ticker = partial_code or pd.NA
        data.at[idx, "parsed_ticker"] = original_ticker
        data.at[idx, "suggested_ticker"] = suggestion["SECID"]
        data.at[idx, "suggested_name"] = suggestion["SECNAME"]
        data.at[idx, "ticker_resolution_confidence"] = float(suggestion["score"])
        data.at[idx, "ticker_resolution_note"] = suggestion["reason"]

        if suggestion["resolution_status"] == "resolved":
            data.at[idx, "ticker"] = suggestion["SECID"]
            data.at[idx, "ticker_resolution_status"] = "Восстановлен"
            message = (
                f"Тикер из PDF восстановлен эвристически: вероятно `{suggestion['SECID']}` "
                f"({suggestion['SECNAME']}). Проверьте соответствие."
            )
            stage = "ticker.suggestion.resolved"
            level = "INFO"
        else:
            data.at[idx, "ticker_resolution_status"] = "Нужна проверка"
            message = (
                f"Не удалось уверенно распознать тикер из PDF; вероятный кандидат: `{suggestion['SECID']}` "
                f"({suggestion['SECNAME']}). Проверьте вручную."
            )
            stage = "ticker.suggestion.review"
            level = "WARNING"

        update = {
            "page_index": row.get("page_index"),
            "position_scope": row.get("position_scope"),
            "asset_type": row.get("asset_type"),
            "instrument_name": row.get("instrument_name"),
            "source_name": row.get("source_name"),
            "account_id": row.get("account_id"),
            "parsed_ticker": original_ticker,
            "ticker": data.at[idx, "ticker"],
            "suggested_ticker": suggestion["SECID"],
            "suggested_name": suggestion["SECNAME"],
            "ticker_resolution_status": data.at[idx, "ticker_resolution_status"],
            "ticker_resolution_confidence": float(suggestion["score"]),
            "ticker_resolution_note": suggestion["reason"],
            "message": message,
        }
        updates.append(update)
        logs_rows.append(
            {
                "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "attempt_id": pd.NA,
                "source_name": row.get("source_name"),
                "report_hash": row.get("report_hash"),
                "account_id": row.get("account_id"),
                "stage": stage,
                "level": level,
                "message": message,
                "details": suggestion["reason"],
            }
        )

    return data, _logs_to_frame(logs_rows), updates


def _apply_ticker_suggestions_to_warnings(warnings_df: pd.DataFrame, updates: list[dict[str, Any]]) -> pd.DataFrame:
    data = warnings_df.copy() if warnings_df is not None else pd.DataFrame()
    if data.empty:
        data = pd.DataFrame(columns=["report_hash", "source_name", "account_id", "page_index", "position_scope", "asset_type", "ticker", "instrument_name", "message"])

    for column in ["suggested_ticker", "suggested_name", "ticker_resolution_status", "ticker_resolution_confidence", "ticker_resolution_note"]:
        if column not in data.columns:
            data[column] = pd.NA
    if "parsed_ticker" not in data.columns:
        data["parsed_ticker"] = pd.NA

    for update in updates:
        mask = (
            data.get("page_index", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(update.get("page_index")))
            & data.get("position_scope", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(update.get("position_scope")))
            & data.get("instrument_name", pd.Series(index=data.index, dtype="object")).astype(str).eq(str(update.get("instrument_name")))
            & data.get("message", pd.Series(index=data.index, dtype="object")).astype(str).str.contains("Не удалось распознать тикер/ISIN", na=False)
        )

        if mask.any():
            data.loc[mask, "ticker"] = update.get("ticker")
            data.loc[mask, "parsed_ticker"] = update.get("parsed_ticker")
            data.loc[mask, "message"] = update.get("message")
            data.loc[mask, "suggested_ticker"] = update.get("suggested_ticker")
            data.loc[mask, "suggested_name"] = update.get("suggested_name")
            data.loc[mask, "ticker_resolution_status"] = update.get("ticker_resolution_status")
            data.loc[mask, "ticker_resolution_confidence"] = update.get("ticker_resolution_confidence")
            data.loc[mask, "ticker_resolution_note"] = update.get("ticker_resolution_note")
            continue

        extra_row = {
            "report_hash": pd.NA,
            "source_name": update.get("source_name"),
            "account_id": update.get("account_id"),
            "page_index": update.get("page_index"),
            "position_scope": update.get("position_scope"),
            "asset_type": update.get("asset_type"),
            "ticker": update.get("ticker"),
            "parsed_ticker": update.get("parsed_ticker"),
            "instrument_name": update.get("instrument_name"),
            "message": update.get("message"),
            "suggested_ticker": update.get("suggested_ticker"),
            "suggested_name": update.get("suggested_name"),
            "ticker_resolution_status": update.get("ticker_resolution_status"),
            "ticker_resolution_confidence": update.get("ticker_resolution_confidence"),
            "ticker_resolution_note": update.get("ticker_resolution_note"),
        }
        data = pd.concat([data, pd.DataFrame([extra_row])], ignore_index=True, sort=False)

    return data.reset_index(drop=True)


def _suggest_bond_ticker(row: pd.Series, universe: pd.DataFrame) -> dict[str, Any] | None:
    name = _safe_str(row.get("instrument_name"))
    raw_block = _safe_str(row.get("raw_block"))
    current_ticker = _normalize_code(row.get("ticker"))
    partial_code = current_ticker or _extract_partial_code(raw_block)
    series_tokens = _extract_series_tokens(name)

    candidates: list[dict[str, Any]] = []
    for candidate in universe.itertuples(index=False):
        code_score, code_reason = _score_code_match(
            partial_code,
            _safe_str(getattr(candidate, "SECID", "")),
            _safe_str(getattr(candidate, "ISIN", "")),
        )
        name_score, name_reason = _score_name_match(
            name,
            _safe_str(getattr(candidate, "SECNAME", "")),
            _safe_str(getattr(candidate, "SHORTNAME", "")),
        )
        series_score = _score_series_match(series_tokens, getattr(candidate, "series_tokens", set()))
        total_score = code_score + name_score + series_score
        if total_score <= 0:
            continue
        reasons = [reason for reason in [code_reason, name_reason, _series_reason(series_tokens, getattr(candidate, "series_tokens", set()), series_score)] if reason]
        candidates.append(
            {
                "SECID": _safe_str(getattr(candidate, "ISIN", "")) or _safe_str(getattr(candidate, "SECID", "")),
                "SECNAME": _safe_str(getattr(candidate, "SECNAME", "")) or _safe_str(getattr(candidate, "SHORTNAME", "")),
                "score": float(total_score),
                "reason": "; ".join(reasons),
            }
        )

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda item: (-item["score"], item["SECID"]))
    best = candidates[0]
    second_score = candidates[1]["score"] if len(candidates) > 1 else -1.0
    high_confidence = best["score"] >= 75 and (best["score"] - second_score) >= 10
    review_confidence = best["score"] >= 50
    if not high_confidence and not review_confidence:
        return None

    best["resolution_status"] = "resolved" if high_confidence else "review"
    return best


def _normalize_code(value: Any) -> str:
    text = _safe_str(value).upper()
    if not text or text == "NAN":
        return ""
    return re.sub(r"[^A-Z0-9]", "", text)


def _extract_partial_code(text: str) -> str:
    upper = _safe_str(text).upper()
    matches = re.findall(r"RU000[\sA-Z0-9]{4,16}", upper)
    if not matches:
        return ""
    normalized = [_normalize_code(match) for match in matches]
    normalized = [value for value in normalized if value.startswith("RU000")]
    if not normalized:
        return ""
    return max(normalized, key=len)


def _normalize_text(value: Any) -> str:
    text = _safe_str(value).lower().replace("ё", "е")
    text = re.sub(r"[^a-zа-я0-9]+", " ", text)
    return " ".join(text.split())


def _extract_series_tokens(value: Any) -> set[str]:
    text = _safe_str(value).lower()
    raw_tokens = re.findall(r"\d+", text)
    result: set[str] = set()
    for token in raw_tokens:
        stripped = token.lstrip("0") or "0"
        result.add(stripped)
        if len(stripped) >= 2:
            result.add(stripped[-2:])
    return result


def _ticker_known_in_universe(ticker: str, universe: pd.DataFrame) -> bool:
    if not ticker or universe.empty:
        return False
    secids = set(universe.get("secid_norm", pd.Series(dtype="object")).dropna().astype(str).tolist())
    isins = set(universe.get("isin_norm", pd.Series(dtype="object")).dropna().astype(str).tolist())
    return ticker in secids or ticker in isins


def _score_code_match(partial_code: str, secid: str, isin: str) -> tuple[float, str]:
    partial = _normalize_code(partial_code)
    secid_norm = _normalize_code(secid)
    isin_norm = _normalize_code(isin)
    candidates = [code for code in [secid_norm, isin_norm] if code]
    if not partial or not candidates:
        return 0.0, ""

    best_score = 0.0
    best_reason = ""
    for candidate in candidates:
        if partial == candidate:
            return 100.0, f"код из PDF совпал с {candidate}"
        if _single_insertion_match(partial, candidate):
            score = 70.0
            reason = f"код из PDF похож на {candidate} с одной пропущенной буквой/цифрой"
        elif partial in candidate or candidate.endswith(partial[-6:]):
            score = 45.0
            reason = f"код из PDF частично совпал с {candidate}"
        else:
            ratio = SequenceMatcher(a=partial, b=candidate).ratio()
            score = ratio * 30.0 if ratio >= 0.7 else 0.0
            reason = f"код из PDF похож на {candidate} (ratio={ratio:.2f})" if score > 0 else ""
        if score > best_score:
            best_score = score
            best_reason = reason
    return best_score, best_reason


def _single_insertion_match(shorter: str, longer: str) -> bool:
    if not shorter or not longer or len(longer) != len(shorter) + 1:
        return False
    i = 0
    j = 0
    skipped = False
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
            continue
        if skipped:
            return False
        skipped = True
        j += 1
    return True


def _score_name_match(instrument_name: str, secname: str, shortname: str) -> tuple[float, str]:
    left = _normalize_text(instrument_name)
    if not left:
        return 0.0, ""
    right_sec = _normalize_text(secname)
    right_short = _normalize_text(shortname)
    ratios = [SequenceMatcher(a=left, b=value).ratio() for value in [right_sec, right_short] if value]
    best_ratio = max(ratios) if ratios else 0.0
    score = best_ratio * 25.0 if best_ratio >= 0.45 else 0.0

    left_tokens = {token for token in re.findall(r"[a-zа-я0-9]+", left) if len(token) >= 3}
    candidate_tokens = {
        token for token in re.findall(r"[a-zа-я0-9]+", f"{right_sec} {right_short}") if len(token) >= 3
    }
    common = left_tokens & candidate_tokens
    if common:
        score += min(30.0, 12.0 * len(common))

    if score <= 0:
        return 0.0, ""
    return score, f"название бумаги совпало по тексту ({best_ratio:.2f}) и общим токенам {', '.join(sorted(common)) if common else 'n/a'}"


def _score_series_match(left_tokens: set[str], right_tokens: set[str]) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    common = left_tokens & right_tokens
    if not common:
        return 0.0
    return 15.0


def _series_reason(left_tokens: set[str], right_tokens: set[str], score: float) -> str:
    if score <= 0:
        return ""
    common = sorted(left_tokens & right_tokens)
    return f"совпал номер серии {', '.join(common)}"
