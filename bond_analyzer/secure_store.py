from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Literal


SERVICE_NAME = "moexbonds"
BCS_CREDENTIALS_KEY = "bcs_credentials_v1"
BCS_ACCESS_ENV = "BCS_API_ACCESS_TOKEN"
BCS_REFRESH_ENV = "BCS_API_REFRESH_TOKEN"

TokenKind = Literal["access", "refresh"]


class CredentialStoreError(RuntimeError):
    """Raised when secure credential storage fails."""


@dataclass
class BcsCredentials:
    token: str
    kind: TokenKind = "refresh"
    client_id: str = "trade-api-read"

    def to_json(self) -> str:
        return json.dumps(
            {
                "kind": self.kind,
                "token": self.token,
                "client_id": self.client_id,
            },
            ensure_ascii=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> "BcsCredentials":
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise CredentialStoreError("Некорректный формат BCS credentials в keyring.") from exc

        token = str(data.get("token", "")).strip()
        kind = str(data.get("kind", "refresh")).strip().lower()
        client_id = str(data.get("client_id", "trade-api-read")).strip() or "trade-api-read"
        if not token:
            raise CredentialStoreError("Пустой BCS token в keyring.")
        if kind not in {"access", "refresh"}:
            raise CredentialStoreError("BCS token kind должен быть 'access' или 'refresh'.")
        return cls(token=token, kind=kind, client_id=client_id)


def keyring_available() -> bool:
    try:
        import keyring  # noqa: PLC0415
        from keyring.errors import NoKeyringError  # noqa: PLC0415
    except Exception:
        return False

    try:
        backend = keyring.get_keyring()
        backend.priority  # type: ignore[attr-defined]
        return True
    except NoKeyringError:
        return False
    except Exception:
        return False


def save_bcs_credentials(credentials: BcsCredentials) -> None:
    if not credentials.token.strip():
        raise CredentialStoreError("BCS token пустой.")
    if credentials.kind not in {"access", "refresh"}:
        raise CredentialStoreError("BCS token kind должен быть 'access' или 'refresh'.")

    try:
        import keyring  # noqa: PLC0415
    except Exception as exc:
        raise CredentialStoreError("Модуль keyring не установлен.") from exc

    if not keyring_available():
        raise CredentialStoreError(
            "Не найден доступный системный keyring backend. Установите/настройте keyring (SecretService, Keychain, Credential Manager)."
        )

    try:
        keyring.set_password(SERVICE_NAME, BCS_CREDENTIALS_KEY, credentials.to_json())
    except Exception as exc:
        raise CredentialStoreError(f"Не удалось сохранить BCS token в keyring: {exc}") from exc


def load_bcs_credentials() -> BcsCredentials | None:
    env_access = os.environ.get(BCS_ACCESS_ENV, "").strip()
    if env_access:
        return BcsCredentials(token=env_access, kind="access", client_id="trade-api-read")

    env_refresh = os.environ.get(BCS_REFRESH_ENV, "").strip()
    if env_refresh:
        return BcsCredentials(token=env_refresh, kind="refresh", client_id="trade-api-read")

    if not keyring_available():
        return None

    try:
        import keyring  # noqa: PLC0415
    except Exception:
        return None

    try:
        payload = keyring.get_password(SERVICE_NAME, BCS_CREDENTIALS_KEY)
    except Exception:
        return None

    if not payload:
        return None
    return BcsCredentials.from_json(payload)


def clear_bcs_credentials() -> None:
    if not keyring_available():
        return

    try:
        import keyring  # noqa: PLC0415
    except Exception:
        return

    try:
        keyring.delete_password(SERVICE_NAME, BCS_CREDENTIALS_KEY)
    except Exception:
        return

