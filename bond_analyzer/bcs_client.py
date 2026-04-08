from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from bond_analyzer.analytics import normalize_rating
from bond_analyzer.secure_store import (
    BcsCredentialProfile,
    BcsCredentials,
    CredentialStoreError,
    load_bcs_credential_profile,
    save_bcs_credentials,
)

BCS_RISK_CLASS_ORDER = ["min", "low", "middle", "high", "max", "default"]
PORTFOLIO_TERM_PRIORITY = {"T365": 0, "T2": 1, "T1": 2, "T0": 3}
BCS_RISK_CLASS_LABELS = {
    "min": "min (лучший класс BCS)",
    "low": "low",
    "middle": "middle",
    "high": "high",
    "max": "max",
    "default": "default (дефолт/критический риск)",
}
BCS_TO_INTERNAL_RATING = {
    "min": "AA",
    "low": "A",
    "middle": "BBB",
    "high": "BB",
    "max": "B",
    "default": "D",
}


class BcsApiError(RuntimeError):
    """Raised when BCS API returns unexpected response."""


@dataclass
class AccessToken:
    token: str
    token_type: str
    expires_in: int | None
    refresh_token: str | None


class BcsTradeApiClient:
    def __init__(
        self,
        credentials: BcsCredentials,
        *,
        profile_id: str | None = None,
        profile_name: str | None = None,
        credential_source: str = "keyring",
        base_url: str = "https://be.broker.ru",
        timeout: int = 30,
    ) -> None:
        self.credentials = credentials
        self.profile_id = str(profile_id or "").strip() or None
        self.profile_name = str(profile_name or "").strip() or None
        self.credential_source = str(credential_source or "keyring")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json", "User-Agent": "moex-bond-analyzer/1.0"})
        self._cached_access_token: str | None = None

    @classmethod
    def from_secure_store(cls, profile_id: str | None = None) -> "BcsTradeApiClient":
        profile = load_bcs_credential_profile(profile_id=profile_id)
        if profile is None:
            raise BcsApiError(
                "BCS token не найден в secure storage. Сохраните токен через scripts/bcs_credentials.py "
                "или задайте переменную BCS_API_ACCESS_TOKEN/BCS_API_REFRESH_TOKEN."
            )
        return cls.from_profile(profile)

    @classmethod
    def from_profile(cls, profile: BcsCredentialProfile) -> "BcsTradeApiClient":
        return cls(
            credentials=profile.credentials,
            profile_id=profile.profile_id,
            profile_name=profile.name,
            credential_source=profile.source,
        )

    def fetch_ratings_by_tickers(self, tickers: list[str], batch_size: int = 30) -> pd.DataFrame:
        frame = self.fetch_instrument_metadata_by_tickers(tickers, batch_size=batch_size)
        if frame.empty:
            return pd.DataFrame()

        keep_cols = [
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
            "BCS_CREDIT_RATING_RAW",
            "BCS_LIQUIDITY_RATING_RAW",
        ]
        for column in keep_cols:
            if column not in frame.columns:
                frame[column] = pd.NA
        return frame[keep_cols].drop_duplicates(subset=["SECID"], keep="first")

    def fetch_instrument_metadata_by_tickers(self, tickers: list[str], batch_size: int = 30) -> pd.DataFrame:
        if not tickers:
            return pd.DataFrame()

        instruments: list[dict[str, Any]] = []
        uniq = [value for value in dict.fromkeys(str(ticker).strip() for ticker in tickers) if value]
        for i in range(0, len(uniq), max(1, batch_size)):
            batch = uniq[i : i + batch_size]
            instruments.extend(self._fetch_instruments_by_tickers(batch))

        if not instruments:
            return pd.DataFrame()

        frame = pd.DataFrame(instruments)
        if frame.empty or "ticker" not in frame.columns:
            return pd.DataFrame()

        frame["ticker"] = frame["ticker"].astype(str)
        frame["SECID"] = frame["ticker"]
        frame["ISIN"] = frame.get("isin")
        frame["BCS_DISPLAY_NAME"] = frame.get("displayName")
        frame["BCS_ISSUER_NAME"] = frame.get("issuerName")
        frame["BCS_BUSINESS_SECTOR"] = frame.get("businessSector")
        frame["BCS_BUSINESS_SECTOR_ID"] = pd.to_numeric(frame.get("businessSectorId"), errors="coerce")
        frame["BCS_DIVIDEND_YIELD"] = pd.to_numeric(frame.get("dividendYield"), errors="coerce")
        frame["BCS_MKTCAP"] = pd.to_numeric(frame.get("mktcap"), errors="coerce")
        frame["BCS_TYPE"] = frame.get("type")
        frame["BCS_INSTRUMENT_TYPE"] = frame.get("instrumentType")
        frame["BCS_EXCHANGE"] = frame.get("exchange")
        frame["BCS_BOARD"] = frame.get("board")
        frame["BCS_CURRENCY"] = frame.get("currency")
        frame["BCS_CREDIT_RATING_RAW"] = frame.get("creditRating")
        frame["BCS_LIQUIDITY_RATING_RAW"] = frame.get("liquidityRating")
        frame["BCS_CREDIT_RATING"] = frame["BCS_CREDIT_RATING_RAW"].apply(normalize_bcs_risk_class)
        frame["BCS_LIQUIDITY_RATING"] = frame["BCS_LIQUIDITY_RATING_RAW"].apply(normalize_bcs_risk_class)
        frame["BCS_CREDIT_RATING_LABEL"] = frame["BCS_CREDIT_RATING"].apply(bcs_risk_class_label)
        frame["BCS_LIQUIDITY_RATING_LABEL"] = frame["BCS_LIQUIDITY_RATING"].apply(bcs_risk_class_label)
        frame["BCS_SCORE"] = pd.to_numeric(frame.get("bcsScore"), errors="coerce")
        frame["BCS_SCORE_COLOR"] = frame.get("bcsScoreColor")

        frame["RATING"] = frame.apply(
            lambda row: _map_bcs_to_internal_rating(
                credit_rating=row.get("BCS_CREDIT_RATING"),
                liquidity_rating=row.get("BCS_LIQUIDITY_RATING"),
                score_color=row.get("BCS_SCORE_COLOR"),
                bcs_score=row.get("BCS_SCORE"),
            ),
            axis=1,
        )
        frame["RATING_SOURCE"] = "BCS_API_HEURISTIC"
        frame["BCS_RATING"] = frame["RATING"]
        frame["BCS_RATING_SOURCE"] = frame["RATING_SOURCE"]

        keep_cols = [
            "SECID",
            "ISIN",
            "BCS_DISPLAY_NAME",
            "BCS_ISSUER_NAME",
            "BCS_BUSINESS_SECTOR",
            "BCS_BUSINESS_SECTOR_ID",
            "BCS_DIVIDEND_YIELD",
            "BCS_MKTCAP",
            "BCS_TYPE",
            "BCS_INSTRUMENT_TYPE",
            "BCS_EXCHANGE",
            "BCS_BOARD",
            "BCS_CURRENCY",
            "RATING",
            "RATING_SOURCE",
            "BCS_RATING",
            "BCS_RATING_SOURCE",
            "BCS_CREDIT_RATING",
            "BCS_LIQUIDITY_RATING",
            "BCS_CREDIT_RATING_LABEL",
            "BCS_LIQUIDITY_RATING_LABEL",
            "BCS_SCORE",
            "BCS_SCORE_COLOR",
            "BCS_CREDIT_RATING_RAW",
            "BCS_LIQUIDITY_RATING_RAW",
        ]
        for column in keep_cols:
            if column not in frame.columns:
                frame[column] = pd.NA

        return frame[keep_cols].drop_duplicates(subset=["SECID"], keep="first")

    def fetch_portfolio_snapshot(self) -> pd.DataFrame:
        payload = self._get_authorized_json("/trade-api-bff-portfolio/api/v1/portfolio")
        items = self._extract_portfolio_items(payload)
        if not items:
            return pd.DataFrame()

        frame = pd.DataFrame(items)
        if frame.empty:
            return frame

        numeric_columns = [
            "quantity",
            "locked",
            "balancePrice",
            "currentPrice",
            "balanceValue",
            "balanceValueRub",
            "balanceValueUsd",
            "balanceValueEur",
            "currentValue",
            "currentValueRub",
            "currentValueUsd",
            "currentValueEur",
            "unrealizedPL",
            "unrealizedPercentPL",
            "dailyPL",
            "dailyPercentPL",
            "portfolioShare",
            "faceValue",
            "accruedIncome",
            "lockedForFutures",
            "ratioQuantity",
            "minimumStep",
            "scale",
        ]
        for column in numeric_columns:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

        for column in ["ticker", "displayName", "account", "currency", "instrumentType", "board", "type", "exchange"]:
            if column not in frame.columns:
                frame[column] = pd.NA

        frame["SECID"] = frame["ticker"].astype(str)
        return self._deduplicate_portfolio_terms(frame)

    def fetch_stock_metadata_by_tickers(self, tickers: list[str], batch_size: int = 30) -> pd.DataFrame:
        frame = self.fetch_instrument_metadata_by_tickers(tickers, batch_size=batch_size)
        if frame.empty:
            return pd.DataFrame()
        keep_cols = [
            "SECID",
            "BCS_BUSINESS_SECTOR",
            "BCS_BUSINESS_SECTOR_ID",
            "BCS_ISSUER_NAME",
            "BCS_TYPE",
            "BCS_INSTRUMENT_TYPE",
            "BCS_MKTCAP",
            "BCS_DIVIDEND_YIELD",
        ]
        for column in keep_cols:
            if column not in frame.columns:
                frame[column] = pd.NA
        return frame[keep_cols].rename(
            columns={
                "BCS_BUSINESS_SECTOR": "businessSector",
                "BCS_BUSINESS_SECTOR_ID": "businessSectorId",
                "BCS_ISSUER_NAME": "issuerName",
                "BCS_TYPE": "type",
                "BCS_INSTRUMENT_TYPE": "instrumentType",
                "BCS_MKTCAP": "mktcap",
                "BCS_DIVIDEND_YIELD": "dividendYield",
            }
        ).drop_duplicates(subset=["SECID"], keep="first")

    def _fetch_instruments_by_tickers(self, tickers: list[str]) -> list[dict[str, Any]]:
        if not tickers:
            return []
        payload = self._post_authorized_json(
            "/trade-api-information-service/api/v1/instruments/by-tickers",
            payload={"tickers": tickers},
        )
        return self._extract_instruments(payload)

    def _get_authorized_json(self, path: str) -> Any:
        token = self._get_access_token()
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

        try:
            response = self.session.get(url, headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BcsApiError(f"Ошибка запроса к BCS API: {exc}") from exc

        return self._parse_json_response(response)

    def _post_authorized_json(self, path: str, payload: dict[str, Any]) -> Any:
        token = self._get_access_token()
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/json"}

        try:
            response = self.session.post(url, json=payload, headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BcsApiError(f"Ошибка запроса к BCS API: {exc}") from exc

        return self._parse_json_response(response)

    @staticmethod
    def _parse_json_response(response: requests.Response) -> Any:
        if response.status_code in {401, 403}:
            text = response.text[:500]
            raise BcsApiError(f"BCS API отказал в доступе ({response.status_code}): {text}")

        if response.status_code >= 400:
            text = response.text[:800]
            raise BcsApiError(f"BCS API вернул ошибку {response.status_code}: {text}")

        try:
            return response.json()
        except ValueError as exc:
            raise BcsApiError("BCS API вернул некорректный JSON.") from exc

    def _get_access_token(self) -> str:
        if self.credentials.kind == "access":
            return self.credentials.token
        if self._cached_access_token:
            return self._cached_access_token

        token_data = self._refresh_access_token(self.credentials)
        self._cached_access_token = token_data.token
        if (
            token_data.refresh_token
            and token_data.refresh_token != self.credentials.token
            and self.credential_source == "keyring"
            and self.profile_id
        ):
            try:
                save_bcs_credentials(
                    BcsCredentials(
                        token=token_data.refresh_token,
                        kind="refresh",
                        client_id=self.credentials.client_id,
                    ),
                    profile_id=self.profile_id,
                    profile_name=self.profile_name,
                )
            except CredentialStoreError:
                pass
        return token_data.token

    def _refresh_access_token(self, credentials: BcsCredentials) -> AccessToken:
        url = f"{self.base_url}/trade-api-keycloak/realms/tradeapi/protocol/openid-connect/token"
        payload = {
            "client_id": credentials.client_id,
            "refresh_token": credentials.token,
            "grant_type": "refresh_token",
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        try:
            response = self.session.post(url, data=payload, headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BcsApiError(f"Ошибка авторизации в BCS API: {exc}") from exc

        if response.status_code >= 400:
            text = response.text[:800]
            raise BcsApiError(
                f"Не удалось получить access token в BCS API ({response.status_code}). "
                f"Проверьте refresh token/client_id. Ответ: {text}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise BcsApiError("BCS auth endpoint вернул некорректный JSON.") from exc

        access = str(data.get("access_token", "")).strip()
        if not access:
            raise BcsApiError("BCS auth endpoint не вернул access_token.")
        return AccessToken(
            token=access,
            token_type=str(data.get("token_type", "bearer")),
            expires_in=_to_int(data.get("expires_in")),
            refresh_token=str(data.get("refresh_token", "")).strip() or None,
        )

    @staticmethod
    def _extract_instruments(payload: Any) -> list[dict[str, Any]]:
        if payload is None:
            return []

        if isinstance(payload, list):
            return _extract_instruments_from_list(payload)

        if isinstance(payload, dict):
            direct = payload.get("instruments")
            if isinstance(direct, list):
                return [item for item in direct if isinstance(item, dict)]

            for key in ["data", "items", "result", "results"]:
                maybe_list = payload.get(key)
                if isinstance(maybe_list, list):
                    extracted = _extract_instruments_from_list(maybe_list)
                    if extracted:
                        return extracted

            maybe_one = payload.get("instrument")
            if isinstance(maybe_one, dict):
                return [maybe_one]

            return []

        return []

    @staticmethod
    def _extract_portfolio_items(payload: Any) -> list[dict[str, Any]]:
        if payload is None:
            return []
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ["items", "data", "result", "results", "portfolio"]:
                value = payload.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            return []
        return []

    @staticmethod
    def _deduplicate_portfolio_terms(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame

        data = frame.copy()
        data["term"] = data.get("term", pd.Series(index=data.index, dtype="string")).fillna("").astype(str)
        data["term_priority"] = data["term"].map(PORTFOLIO_TERM_PRIORITY).fillna(99).astype(int)

        key_columns = [column for column in ["account", "type", "ticker", "instrumentType", "currency"] if column in data.columns]
        if not key_columns:
            return data.drop(columns=["term_priority"], errors="ignore")

        data = data.sort_values(key_columns + ["term_priority"], ascending=True, na_position="last")
        data = data.drop_duplicates(subset=key_columns, keep="first")
        return data.drop(columns=["term_priority"], errors="ignore").reset_index(drop=True)


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_instruments_from_list(values: list[Any]) -> list[dict[str, Any]]:
    if not values:
        return []

    direct = [item for item in values if isinstance(item, dict) and "ticker" in item]
    if direct:
        return direct

    result: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        nested = item.get("instruments")
        if isinstance(nested, list):
            result.extend([entry for entry in nested if isinstance(entry, dict)])
            continue
        maybe_one = item.get("instrument")
        if isinstance(maybe_one, dict):
            result.append(maybe_one)
    return result


def _map_bcs_to_internal_rating(credit_rating: Any, liquidity_rating: Any, score_color: Any, bcs_score: Any) -> str:
    normalized = normalize_rating(credit_rating)
    if normalized is not None:
        return normalized

    credit_bucket = normalize_bcs_risk_class(credit_rating)
    if credit_bucket is not None:
        return BCS_TO_INTERNAL_RATING.get(credit_bucket, "NR")

    liquidity_bucket = normalize_bcs_risk_class(liquidity_rating)
    if liquidity_bucket is not None:
        return BCS_TO_INTERNAL_RATING.get(liquidity_bucket, "NR")

    score = pd.to_numeric(bcs_score, errors="coerce")
    if pd.notna(score):
        value = float(score)
        if value >= 90:
            return "AA"
        if value >= 80:
            return "A"
        if value >= 70:
            return "BBB"
        if value >= 60:
            return "BB"
        return "B"

    color = str(score_color or "").strip().lower()
    if "green" in color or "зел" in color:
        return "A"
    if "yellow" in color or "желт" in color:
        return "BBB"
    if "orange" in color or "оранж" in color:
        return "BB"
    if "red" in color or "крас" in color:
        return "B"

    text = str(credit_rating or liquidity_rating or "").strip().lower()
    if "низк" in text and "риск" in text:
        return "A"
    if "средн" in text and "риск" in text:
        return "BBB"
    if "высок" in text and "риск" in text:
        return "B"

    return "NR"


def normalize_bcs_risk_class(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None

    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    if cleaned in BCS_RISK_CLASS_LABELS:
        return cleaned
    return None


def bcs_risk_class_label(value: Any) -> str | None:
    normalized = normalize_bcs_risk_class(value)
    if normalized is None:
        return None
    return BCS_RISK_CLASS_LABELS.get(normalized, normalized)
