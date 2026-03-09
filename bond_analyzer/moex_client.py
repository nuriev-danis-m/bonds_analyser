from __future__ import annotations

import json
from typing import Any

import pandas as pd
import requests


class IssApiError(RuntimeError):
    """Raised when ISS API returns an unexpected response."""


class MoexIssClient:
    def __init__(self, base_url: str = "https://iss.moex.com", timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "moex-bond-analyzer/1.0",
            }
        )

    def fetch_bonds_snapshot(self) -> pd.DataFrame:
        return self._fetch_market_snapshot(
            path="/iss/engines/stock/markets/bonds/securities.json",
            empty_message="ISS вернул пустой набор облигаций.",
        )

    def fetch_shares_snapshot(self) -> pd.DataFrame:
        return self._fetch_market_snapshot(
            path="/iss/engines/stock/markets/shares/securities.json",
            empty_message="ISS вернул пустой набор акций.",
        )

    def fetch_cci_agg_ratings(self, source_id: int | None = None, max_pages: int = 200) -> pd.DataFrame:
        pages: list[pd.DataFrame] = []
        start = 0

        for _ in range(max_pages):
            params: dict[str, Any] = {"iss.meta": "off", "start": start}
            if source_id is not None:
                params["source_id"] = source_id

            payload = self._get_json("/iss/cci/rating/agg/securities.json", params=params)
            block_key = self._find_first_data_block(payload)
            if block_key is None:
                break

            page = self._block_to_df(payload, block_key)
            if page.empty:
                break

            pages.append(page)
            next_start = self._next_start_from_cursor(payload)
            if next_start is None:
                if len(page) == 0:
                    break
                start += len(page)
            else:
                if next_start <= start:
                    break
                start = next_start

        if not pages:
            return pd.DataFrame()

        return pd.concat(pages, ignore_index=True)

    def fetch_zcyc_securities(self, date: str | None = None) -> pd.DataFrame:
        params: dict[str, Any] = {"iss.meta": "off"}
        if date:
            params["date"] = date
        payload = self._get_json("/iss/engines/stock/zcyc/securities.json", params=params)
        securities = self._block_to_df(payload, "securities")
        if securities.empty:
            raise IssApiError("ISS вернул пустую выборку ZCYC.")
        return securities

    def fetch_bondization(self, secid: str) -> dict[str, pd.DataFrame]:
        payload = self._get_json(f"/iss/securities/{secid}/bondization.json", params={"iss.meta": "off"})
        return {
            "coupons": self._block_to_df(payload, "coupons"),
            "amortizations": self._block_to_df(payload, "amortizations"),
            "offers": self._block_to_df(payload, "offers"),
        }

    def fetch_security_dividends(self, secid: str) -> pd.DataFrame:
        payload = self._get_json(f"/iss/securities/{secid}/dividends.json", params={"iss.meta": "off"})
        return self._block_to_df(payload, "dividends")

    def fetch_security_indices(self, secid: str) -> pd.DataFrame:
        payload = self._get_json(f"/iss/securities/{secid}/indices.json", params={"iss.meta": "off"})
        return self._block_to_df(payload, "indices")

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise IssApiError(f"Ошибка запроса к ISS: {exc}") from exc

        try:
            return response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            text = response.text
            text_lower = text.lower()
            if "информация доступна только" in text_lower or "подписчикам" in text_lower:
                raise IssApiError(
                    "Данные CCI доступны только подписчикам MOEX (платный доступ)."
                ) from exc
            if "<html" in text_lower:
                raise IssApiError("ISS вернул HTML вместо JSON. Проверьте права доступа.") from exc
            raise IssApiError("ISS вернул некорректный JSON.") from exc

    def _fetch_market_snapshot(self, path: str, empty_message: str) -> pd.DataFrame:
        payload = self._get_json(path, params={"iss.meta": "off"})

        securities = self._block_to_df(payload, "securities")
        marketdata = self._block_to_df(payload, "marketdata")

        if securities.empty:
            raise IssApiError(empty_message)

        if marketdata.empty:
            return securities

        overlap = [
            col
            for col in marketdata.columns
            if col in securities.columns and col not in {"SECID", "BOARDID"}
        ]
        if overlap:
            marketdata = marketdata.rename(columns={col: f"{col}_MD" for col in overlap})

        join_keys = [key for key in ("SECID", "BOARDID") if key in marketdata.columns]
        if not join_keys:
            join_keys = ["SECID"]

        return securities.merge(marketdata, on=join_keys, how="left")

    @staticmethod
    def _block_to_df(payload: dict[str, Any], key: str) -> pd.DataFrame:
        block = payload.get(key)
        if not isinstance(block, dict):
            return pd.DataFrame()

        columns = block.get("columns")
        data = block.get("data")
        if not isinstance(columns, list) or not isinstance(data, list):
            return pd.DataFrame()

        return pd.DataFrame(data, columns=columns)

    @staticmethod
    def _find_first_data_block(payload: dict[str, Any]) -> str | None:
        for key, value in payload.items():
            if "cursor" in key.lower():
                continue
            if isinstance(value, dict) and isinstance(value.get("columns"), list) and isinstance(
                value.get("data"), list
            ):
                return key
        return None

    @staticmethod
    def _next_start_from_cursor(payload: dict[str, Any]) -> int | None:
        cursor_keys = [key for key in payload if "cursor" in key.lower()]
        if not cursor_keys:
            return None

        for key in cursor_keys:
            cursor = payload.get(key)
            if not isinstance(cursor, dict):
                continue
            columns = cursor.get("columns")
            data = cursor.get("data")
            if not columns or not data:
                continue

            frame = pd.DataFrame(data, columns=columns)
            if frame.empty:
                continue

            columns_upper = {col.upper(): col for col in frame.columns}
            if {"INDEX", "PAGESIZE", "TOTAL"} - set(columns_upper):
                continue

            index_val = int(frame.loc[0, columns_upper["INDEX"]])
            page_size = int(frame.loc[0, columns_upper["PAGESIZE"]])
            total = int(frame.loc[0, columns_upper["TOTAL"]])
            next_start = index_val + page_size
            if next_start >= total:
                return None
            return next_start

        return None
