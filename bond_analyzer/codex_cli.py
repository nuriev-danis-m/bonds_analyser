from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


RUNS_DIRNAME = ".codex_runs"


class CodexCliError(RuntimeError):
    """Raised when Codex CLI cannot be executed or returns an error."""


@dataclass
class CodexCliStatus:
    available: bool
    authenticated: bool
    binary_path: str | None = None
    version: str | None = None
    auth_mode: str | None = None
    status_text: str = ""


@dataclass
class CodexAnalysisResult:
    analysis_text: str
    csv_path: Path
    analysis_path: Path
    run_dir: Path
    duration_sec: float
    stdout: str = ""
    stderr: str = ""


def resolve_codex_binary() -> str | None:
    return shutil.which("codex")


def get_codex_cli_status(timeout_sec: int = 10) -> CodexCliStatus:
    binary = resolve_codex_binary()
    if not binary:
        return CodexCliStatus(available=False, authenticated=False, status_text="Codex CLI не найден в PATH.")

    version = _run([binary, "--version"], timeout_sec=timeout_sec, check=False)
    login_status = _run([binary, "login", "status"], timeout_sec=timeout_sec, check=False)

    status_text = (login_status.stdout or login_status.stderr or "").strip()
    authenticated = login_status.returncode == 0 and status_text.lower().startswith("logged in")
    auth_mode = None
    lower_text = status_text.lower()
    if "using " in lower_text:
        auth_mode = status_text.split("using", 1)[-1].strip()
    elif authenticated:
        auth_mode = status_text

    return CodexCliStatus(
        available=True,
        authenticated=authenticated,
        binary_path=binary,
        version=(version.stdout or version.stderr).strip() or None,
        auth_mode=auth_mode,
        status_text=status_text or "Не удалось определить статус авторизации.",
    )


def login_codex_with_api_key(api_key: str, timeout_sec: int = 30) -> CodexCliStatus:
    token = str(api_key).strip()
    if not token:
        raise CodexCliError("API key пустой.")

    binary = resolve_codex_binary()
    if not binary:
        raise CodexCliError("Codex CLI не найден в PATH.")

    result = _run(
        [binary, "login", "--with-api-key"],
        input_text=f"{token}\n",
        timeout_sec=timeout_sec,
        check=False,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "").strip() or "Не удалось выполнить codex login."
        raise CodexCliError(message)
    return get_codex_cli_status(timeout_sec=timeout_sec)


def run_codex_financial_analysis(
    *,
    csv_text: str,
    workdir: str | Path,
    account_ref: str,
    extra_instructions: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_sec: int = 300,
) -> CodexAnalysisResult:
    status = get_codex_cli_status(timeout_sec=20)
    if not status.available:
        raise CodexCliError(status.status_text)

    run_api_key = str(api_key or "").strip()
    if not status.authenticated and not run_api_key:
        raise CodexCliError(
            "Codex CLI не авторизован. Выполните `codex login --device-auth` "
            "или передайте API key для текущего запуска."
        )

    root = Path(workdir).resolve()
    run_dir = root / RUNS_DIRNAME / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)

    csv_path = run_dir / "portfolio_agent.csv"
    analysis_path = run_dir / "analysis.md"
    csv_path.write_text(csv_text, encoding="utf-8")

    prompt = _build_finance_prompt(
        csv_path=csv_path,
        account_ref=account_ref,
        extra_instructions=extra_instructions,
    )

    command = [
        status.binary_path or "codex",
        "exec",
        "-C",
        str(root),
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-o",
        str(analysis_path),
        prompt,
    ]
    if model and str(model).strip():
        command[2:2] = ["--model", str(model).strip()]

    exec_env = None
    if run_api_key:
        # Per official docs: non-interactive runs can use CODEX_API_KEY.
        exec_env = dict(os.environ)
        exec_env["CODEX_API_KEY"] = run_api_key

    started = time.monotonic()
    result = _run(command, timeout_sec=timeout_sec, check=False, env=exec_env)
    duration_sec = time.monotonic() - started

    if result.returncode != 0:
        message = (result.stderr or result.stdout or "").strip() or "Codex CLI завершился с ошибкой."
        raise CodexCliError(message)

    analysis_text = analysis_path.read_text(encoding="utf-8").strip() if analysis_path.exists() else ""
    if not analysis_text:
        analysis_text = (result.stdout or "").strip()
    if not analysis_text:
        raise CodexCliError("Codex CLI не вернул текст анализа.")

    return CodexAnalysisResult(
        analysis_text=analysis_text,
        csv_path=csv_path,
        analysis_path=analysis_path,
        run_dir=run_dir,
        duration_sec=duration_sec,
        stdout=result.stdout,
        stderr=result.stderr,
    )


def _build_finance_prompt(*, csv_path: Path, account_ref: str, extra_instructions: str | None) -> str:
    base_prompt = f"""
Ты анализируешь портфель инвестора на основе CSV-отчета, подготовленного приложением.

Файл CSV: {csv_path}
Счет: {account_ref or "n/a"}

Требования:
1. Прочитай CSV полностью и используй секции summary, positions, payments, cash, asset_mix, diagnostics, dcf_meta, dictionary.
2. Дай содержательный анализ портфеля, а не пересказ строк CSV.
3. Отдельно оцени:
   - общую структуру портфеля
   - концентрацию и основные риски
   - облигационную часть: доходности, рейтинги, fair/mispricing, DCF, ближайшие выплаты
   - акционную часть: секторную концентрацию и ключевые позиции
   - денежную позицию и ближайшие cash events
4. Выдели бумаги и группы бумаг, которые требуют внимания в первую очередь.
5. Если каких-то данных нет в CSV, явно напиши об этом, не придумывай.

Формат ответа:
- Резюме
- Сильные стороны
- Риски
- Ключевые бумаги
- Ближайшие выплаты
- Что проверить дальше

Пиши по-русски.
""".strip()

    extra = str(extra_instructions or "").strip()
    if not extra:
        return base_prompt
    return f"{base_prompt}\n\nДополнительные инструкции пользователя:\n{extra}"


def _run(
    command: list[str],
    *,
    input_text: str | None = None,
    timeout_sec: int,
    check: bool,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=check,
            env=env,
        )
    except FileNotFoundError as exc:
        raise CodexCliError(f"Команда не найдена: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CodexCliError(f"Codex CLI превысил таймаут {timeout_sec} сек.") from exc
