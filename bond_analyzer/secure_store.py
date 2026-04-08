from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal


SERVICE_NAME = "moexbonds"
BCS_CREDENTIALS_KEY = "bcs_credentials_v2"
BCS_CREDENTIALS_LEGACY_KEY = "bcs_credentials_v1"
BCS_ACCESS_ENV = "BCS_API_ACCESS_TOKEN"
BCS_REFRESH_ENV = "BCS_API_REFRESH_TOKEN"
ENV_ACCESS_PROFILE_ID = "__env_access__"
ENV_REFRESH_PROFILE_ID = "__env_refresh__"

TokenKind = Literal["access", "refresh"]
CredentialSource = Literal["keyring", "env"]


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
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: Any) -> "BcsCredentials":
        if not isinstance(data, dict):
            raise CredentialStoreError("Некорректный формат BCS credentials в keyring.")

        token = str(data.get("token", "")).strip()
        kind = str(data.get("kind", "refresh")).strip().lower()
        client_id = str(data.get("client_id", "trade-api-read")).strip() or "trade-api-read"
        if not token:
            raise CredentialStoreError("Пустой BCS token в keyring.")
        if kind not in {"access", "refresh"}:
            raise CredentialStoreError("BCS token kind должен быть 'access' или 'refresh'.")
        return cls(token=token, kind=kind, client_id=client_id)


@dataclass
class BcsCredentialProfile:
    profile_id: str
    name: str
    credentials: BcsCredentials
    is_default: bool = False
    source: CredentialSource = "keyring"

    @property
    def masked_token(self) -> str:
        return _mask_secret(self.credentials.token)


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


def list_bcs_credentials(*, include_env: bool = True) -> list[BcsCredentialProfile]:
    profiles: list[BcsCredentialProfile] = []

    if include_env:
        env_profile = _load_env_profile()
        if env_profile is not None:
            profiles.append(env_profile)

    registry = _load_registry()
    default_profile_id = str(registry.get("default_profile_id") or "").strip()
    items = registry.get("profiles", [])
    if not isinstance(items, list):
        items = []

    keyring_profiles: list[BcsCredentialProfile] = []
    for item in items:
        try:
            profile = _profile_from_mapping(item, default_profile_id=default_profile_id)
        except CredentialStoreError:
            continue
        keyring_profiles.append(profile)

    if keyring_profiles and not any(profile.is_default for profile in keyring_profiles):
        keyring_profiles[0].is_default = True

    keyring_profiles.sort(key=lambda profile: (not profile.is_default, profile.name.lower(), profile.profile_id))
    profiles.extend(keyring_profiles)
    return profiles


def load_bcs_credential_profile(
    profile_id: str | None = None,
    *,
    prefer_env: bool = True,
) -> BcsCredentialProfile | None:
    env_profile = _load_env_profile()
    requested = str(profile_id or "").strip()

    if requested:
        if env_profile is not None and requested == env_profile.profile_id:
            return env_profile
        for profile in list_bcs_credentials(include_env=False):
            if profile.profile_id == requested:
                return profile
        return None

    if prefer_env and env_profile is not None:
        return env_profile

    profiles = list_bcs_credentials(include_env=False)
    if not profiles:
        return None

    default_profile = next((profile for profile in profiles if profile.is_default), None)
    return default_profile or profiles[0]


def load_bcs_credentials(
    profile_id: str | None = None,
    *,
    prefer_env: bool = True,
) -> BcsCredentials | None:
    profile = load_bcs_credential_profile(profile_id=profile_id, prefer_env=prefer_env)
    if profile is None:
        return None
    return profile.credentials


def save_bcs_credentials(
    credentials: BcsCredentials,
    *,
    profile_id: str | None = None,
    profile_name: str | None = None,
    set_default: bool | None = None,
) -> str:
    if not credentials.token.strip():
        raise CredentialStoreError("BCS token пустой.")
    if credentials.kind not in {"access", "refresh"}:
        raise CredentialStoreError("BCS token kind должен быть 'access' или 'refresh'.")

    if not keyring_available():
        raise CredentialStoreError(
            "Не найден доступный системный keyring backend. Установите/настройте keyring (SecretService, Keychain, Credential Manager)."
        )

    registry = _load_registry()
    items = registry.get("profiles", [])
    if not isinstance(items, list):
        items = []

    requested_id = _normalize_profile_id(profile_id or profile_name or "")
    existing_by_id = {
        str(item.get("profile_id", "")).strip(): item
        for item in items
        if isinstance(item, dict) and str(item.get("profile_id", "")).strip()
    }

    target_id = requested_id or "bcs-account"
    if target_id in {ENV_ACCESS_PROFILE_ID, ENV_REFRESH_PROFILE_ID}:
        raise CredentialStoreError("Профиль с таким идентификатором зарезервирован.")

    if target_id not in existing_by_id:
        target_id = _next_available_profile_id(existing_by_id.keys(), target_id)

    current = existing_by_id.get(target_id, {})
    target_name = str(profile_name or current.get("name") or target_id).strip() or target_id
    entry = {
        "profile_id": target_id,
        "name": target_name,
        "kind": credentials.kind,
        "token": credentials.token,
        "client_id": credentials.client_id,
    }

    updated_items = [item for item in items if str(item.get("profile_id", "")).strip() != target_id]
    updated_items.append(entry)

    if set_default is None:
        default_profile_id = str(registry.get("default_profile_id") or "").strip()
        if not default_profile_id:
            default_profile_id = target_id
    else:
        default_profile_id = target_id if set_default else str(registry.get("default_profile_id") or "").strip()
        if not default_profile_id:
            default_profile_id = target_id

    new_registry = {
        "version": 2,
        "default_profile_id": default_profile_id,
        "profiles": sorted(updated_items, key=lambda item: str(item.get("name", "")).lower()),
    }
    _save_registry(new_registry)
    return target_id


def set_default_bcs_credentials(profile_id: str) -> None:
    target_id = str(profile_id or "").strip()
    if not target_id:
        raise CredentialStoreError("Не указан профиль BCS.")
    if target_id in {ENV_ACCESS_PROFILE_ID, ENV_REFRESH_PROFILE_ID}:
        raise CredentialStoreError("Профиль из переменных окружения нельзя сделать default в keyring.")

    registry = _load_registry()
    items = registry.get("profiles", [])
    if not isinstance(items, list):
        items = []

    if not any(str(item.get("profile_id", "")).strip() == target_id for item in items if isinstance(item, dict)):
        raise CredentialStoreError("Профиль BCS не найден.")

    registry["default_profile_id"] = target_id
    registry["profiles"] = items
    _save_registry(registry)


def clear_bcs_credentials(profile_id: str | None = None) -> None:
    if not keyring_available():
        return

    try:
        import keyring  # noqa: PLC0415
    except Exception:
        return

    target_id = str(profile_id or "").strip()
    if not target_id:
        for key in [BCS_CREDENTIALS_KEY, BCS_CREDENTIALS_LEGACY_KEY]:
            try:
                keyring.delete_password(SERVICE_NAME, key)
            except Exception:
                continue
        return

    if target_id in {ENV_ACCESS_PROFILE_ID, ENV_REFRESH_PROFILE_ID}:
        return

    registry = _load_registry()
    items = registry.get("profiles", [])
    if not isinstance(items, list):
        items = []

    filtered = [item for item in items if str(item.get("profile_id", "")).strip() != target_id]
    if len(filtered) == len(items):
        return

    if not filtered:
        clear_bcs_credentials()
        return

    default_profile_id = str(registry.get("default_profile_id") or "").strip()
    if default_profile_id == target_id:
        default_profile_id = str(filtered[0].get("profile_id", "")).strip()

    _save_registry(
        {
            "version": 2,
            "default_profile_id": default_profile_id,
            "profiles": filtered,
        }
    )


def _mask_secret(secret: str) -> str:
    value = str(secret or "")
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def _normalize_profile_id(value: str) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "-", text)
    normalized = normalized.strip("-")
    return normalized or "bcs-account"


def _next_available_profile_id(existing_ids: Any, base_id: str) -> str:
    current_ids = {str(value).strip() for value in existing_ids if str(value).strip()}
    if base_id not in current_ids:
        return base_id

    index = 2
    while True:
        candidate = f"{base_id}-{index}"
        if candidate not in current_ids:
            return candidate
        index += 1


def _load_env_profile() -> BcsCredentialProfile | None:
    env_access = os.environ.get(BCS_ACCESS_ENV, "").strip()
    if env_access:
        return BcsCredentialProfile(
            profile_id=ENV_ACCESS_PROFILE_ID,
            name="ENV access token",
            credentials=BcsCredentials(token=env_access, kind="access", client_id="trade-api-read"),
            is_default=True,
            source="env",
        )

    env_refresh = os.environ.get(BCS_REFRESH_ENV, "").strip()
    if env_refresh:
        return BcsCredentialProfile(
            profile_id=ENV_REFRESH_PROFILE_ID,
            name="ENV refresh token",
            credentials=BcsCredentials(token=env_refresh, kind="refresh", client_id="trade-api-read"),
            is_default=True,
            source="env",
        )

    return None


def _profile_from_mapping(item: Any, *, default_profile_id: str) -> BcsCredentialProfile:
    if not isinstance(item, dict):
        raise CredentialStoreError("Некорректный формат списка BCS credentials в keyring.")

    profile_id = str(item.get("profile_id", "")).strip()
    if not profile_id:
        raise CredentialStoreError("У профиля BCS отсутствует profile_id.")

    name = str(item.get("name", profile_id)).strip() or profile_id
    credentials = BcsCredentials.from_mapping(item)
    return BcsCredentialProfile(
        profile_id=profile_id,
        name=name,
        credentials=credentials,
        is_default=profile_id == default_profile_id,
        source="keyring",
    )


def _empty_registry() -> dict[str, Any]:
    return {"version": 2, "default_profile_id": "", "profiles": []}


def _load_registry() -> dict[str, Any]:
    if not keyring_available():
        return _empty_registry()

    try:
        import keyring  # noqa: PLC0415
    except Exception:
        return _empty_registry()

    try:
        payload = keyring.get_password(SERVICE_NAME, BCS_CREDENTIALS_KEY)
    except Exception:
        payload = None

    if payload:
        try:
            return _parse_registry_payload(payload)
        except CredentialStoreError:
            return _empty_registry()

    try:
        legacy_payload = keyring.get_password(SERVICE_NAME, BCS_CREDENTIALS_LEGACY_KEY)
    except Exception:
        legacy_payload = None

    if not legacy_payload:
        return _empty_registry()

    try:
        credentials = BcsCredentials.from_json(legacy_payload)
    except CredentialStoreError:
        return _empty_registry()

    return {
        "version": 2,
        "default_profile_id": "default",
        "profiles": [
            {
                "profile_id": "default",
                "name": "Основной BCS",
                "kind": credentials.kind,
                "token": credentials.token,
                "client_id": credentials.client_id,
            }
        ],
    }


def _parse_registry_payload(payload: str) -> dict[str, Any]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise CredentialStoreError("Некорректный формат BCS credentials registry в keyring.") from exc

    if not isinstance(data, dict):
        raise CredentialStoreError("Некорректный формат BCS credentials registry в keyring.")

    items = data.get("profiles", [])
    if not isinstance(items, list):
        raise CredentialStoreError("Некорректный формат списка профилей BCS в keyring.")

    default_profile_id = str(data.get("default_profile_id", "")).strip()
    return {
        "version": 2,
        "default_profile_id": default_profile_id,
        "profiles": items,
    }


def _save_registry(registry: dict[str, Any]) -> None:
    try:
        import keyring  # noqa: PLC0415
    except Exception as exc:
        raise CredentialStoreError("Модуль keyring не установлен.") from exc

    if not keyring_available():
        raise CredentialStoreError(
            "Не найден доступный системный keyring backend. Установите/настройте keyring (SecretService, Keychain, Credential Manager)."
        )

    payload = json.dumps(
        {
            "version": 2,
            "default_profile_id": str(registry.get("default_profile_id", "")).strip(),
            "profiles": registry.get("profiles", []),
        },
        ensure_ascii=True,
    )

    try:
        keyring.set_password(SERVICE_NAME, BCS_CREDENTIALS_KEY, payload)
        try:
            keyring.delete_password(SERVICE_NAME, BCS_CREDENTIALS_LEGACY_KEY)
        except Exception:
            pass
    except Exception as exc:
        raise CredentialStoreError(f"Не удалось сохранить BCS token в keyring: {exc}") from exc
