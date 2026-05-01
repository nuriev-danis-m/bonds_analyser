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

    def search_securities(self, query: str) -> pd.DataFrame:
        text = str(query or "").strip()
        if not text:
            return pd.DataFrame()
        payload = self._get_json("/iss/securities.json", params={"iss.meta": "off", "q": text})
        return self._block_to_df(payload, "securities")

    def resolve_security_reference(self, identifier: str) -> dict[str, Any]:
        lookup = _normalize_lookup_identifier(identifier)
        if not lookup:
            return {}

        search_frame = self.search_securities(lookup)
        if search_frame.empty:
            return {}

        match = _best_security_match(search_frame, lookup)
        if match is None:
            return {}

        result = match.to_dict()
        result["LOOKUP_IDENTIFIER"] = lookup
        result["SECID"] = _text_or_none(match.get("secid"))
        result["ISIN"] = _text_or_none(match.get("isin"))
        result["EMITENT_ID"] = pd.to_numeric(match.get("emitent_id"), errors="coerce")
        result["EMITENT_TITLE"] = _text_or_none(match.get("emitent_title"))
        result["PRIMARY_BOARDID"] = _text_or_none(match.get("primary_boardid"))
        result["GROUP"] = _text_or_none(match.get("group"))
        result["TYPE"] = _text_or_none(match.get("type"))
        return result

    def fetch_public_credit_ratings(self, identifiers: list[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for identifier in identifiers:
            lookup = _normalize_lookup_identifier(identifier)
            if not lookup:
                continue
            try:
                row = self.fetch_public_credit_ratings_for_identifier(lookup)
            except IssApiError:
                raise
            except Exception:
                continue
            if row:
                rows.append(row)
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def fetch_public_credit_ratings_for_identifier(self, identifier: str) -> dict[str, Any]:
        lookup = _normalize_lookup_identifier(identifier)
        if not lookup:
            return {}

        reference = self.resolve_security_reference(lookup)
        if not reference:
            return {
                "LOOKUP_IDENTIFIER": lookup,
                "SECID": pd.NA,
                "ISIN": pd.NA,
                "EMITENT_ID": pd.NA,
                "EMITENT_TITLE": pd.NA,
                "MOEX_CCI_RATING": pd.NA,
                "MOEX_CCI_RATING_SOURCE": pd.NA,
                "MOEX_CCI_RATING_SCOPE": pd.NA,
                "MOEX_ISSUE_RATING": pd.NA,
                "MOEX_ISSUE_RATING_SOURCE": pd.NA,
                "MOEX_ISSUE_RATING_COUNT": 0,
                "MOEX_ISSUE_RATING_AGENCIES": pd.NA,
                "MOEX_ISSUE_RATING_ROWS_JSON": "[]",
                "MOEX_ISSUER_RATING": pd.NA,
                "MOEX_ISSUER_RATING_SOURCE": pd.NA,
                "MOEX_ISSUER_RATING_COUNT": 0,
                "MOEX_ISSUER_RATING_AGENCIES": pd.NA,
                "MOEX_ISSUER_RATING_ROWS_JSON": "[]",
            }

        emitent_id = pd.to_numeric(reference.get("EMITENT_ID"), errors="coerce")
        isin = _text_or_none(reference.get("ISIN"))

        issuer_rows = pd.DataFrame()
        if pd.notna(emitent_id):
            issuer_payload = self._get_json(
                f"/iss/cci/rating/companies/ecbd_{int(emitent_id)}.json",
                params={"iss.meta": "off"},
            )
            issuer_rows = self._block_to_df(issuer_payload, "cci_rating_companies")

        issue_rows = pd.DataFrame()
        if pd.notna(emitent_id) and isin:
            issue_payload = self._get_json(
                f"/iss/cci/rating/companies/ecbd_{int(emitent_id)}/securities/isin_{isin}.json",
                params={"iss.meta": "off"},
            )
            issue_rows = self._block_to_df(issue_payload, "cci_rating_securities")

        issuer_summary = _summarize_public_rating_rows(issuer_rows, scope="issuer")
        issue_summary = _summarize_public_rating_rows(issue_rows, scope="issue")

        primary_rating = issue_summary["rating"] if _text_or_none(issue_summary["rating"]) else issuer_summary["rating"]
        primary_source = issue_summary["source"] if _text_or_none(issue_summary["rating"]) else issuer_summary["source"]
        primary_scope = "issue" if _text_or_none(issue_summary["rating"]) else "issuer" if _text_or_none(issuer_summary["rating"]) else pd.NA

        return {
            "LOOKUP_IDENTIFIER": lookup,
            "SECID": reference.get("SECID") or pd.NA,
            "ISIN": isin or pd.NA,
            "EMITENT_ID": int(emitent_id) if pd.notna(emitent_id) else pd.NA,
            "EMITENT_TITLE": reference.get("EMITENT_TITLE") or pd.NA,
            "MOEX_CCI_RATING": primary_rating,
            "MOEX_CCI_RATING_SOURCE": primary_source,
            "MOEX_CCI_RATING_SCOPE": primary_scope,
            "MOEX_ISSUE_RATING": issue_summary["rating"],
            "MOEX_ISSUE_RATING_SOURCE": issue_summary["source"],
            "MOEX_ISSUE_RATING_COUNT": issue_summary["count"],
            "MOEX_ISSUE_RATING_AGENCIES": issue_summary["agencies"],
            "MOEX_ISSUE_RATING_ROWS_JSON": issue_summary["rows_json"],
            "MOEX_ISSUER_RATING": issuer_summary["rating"],
            "MOEX_ISSUER_RATING_SOURCE": issuer_summary["source"],
            "MOEX_ISSUER_RATING_COUNT": issuer_summary["count"],
            "MOEX_ISSUER_RATING_AGENCIES": issuer_summary["agencies"],
            "MOEX_ISSUER_RATING_ROWS_JSON": issuer_summary["rows_json"],
        }

    def fetch_security_price_history(
        self,
        secid: str,
        *,
        market: str,
        date_from: str,
        date_to: str,
        max_pages: int = 200,
    ) -> pd.DataFrame:
        pages: list[pd.DataFrame] = []
        start = 0
        market_name = str(market or "").strip().lower()
        if market_name not in {"shares", "bonds"}:
            raise IssApiError(f"Неподдерживаемый market для history: {market}")

        for _ in range(max_pages):
            payload = self._get_json(
                f"/iss/history/engines/stock/markets/{market_name}/securities/{secid}.json",
                params={"iss.meta": "off", "from": date_from, "till": date_to, "start": start},
            )
            page = self._block_to_df(payload, "history")
            if page.empty:
                break
            pages.append(page)
            next_start = self._next_start_from_cursor(payload)
            if next_start is None or next_start <= start:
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

    def fetch_security_archive_info(self, secid: str) -> dict[str, Any]:
        identifier = str(secid or "").strip()
        if not identifier:
            return {
                "LOOKUP_IDENTIFIER": pd.NA,
                "MOEX_SECID": pd.NA,
                "MOEX_ISIN": pd.NA,
                "MOEX_ISSUENAME": pd.NA,
                "MOEX_GROUP": pd.NA,
                "MOEX_GROUPNAME": pd.NA,
                "MOEX_MATDATE": pd.NA,
                "MOEX_HAS_DESCRIPTION": False,
                "MOEX_LISTING_ROWS": 0,
                "MOEX_HAS_ACTIVE_BOARD": False,
                "MOEX_HAS_CURRENT_LISTING": False,
            }

        description_payload = self._get_json(f"/iss/securities/{identifier}.json", params={"iss.meta": "off"})
        listing_payload = self._get_json(f"/iss/securities/{identifier}/listing.json", params={"iss.meta": "off"})

        description = self._description_to_dict(description_payload)
        boards = self._block_to_df(listing_payload, "boards")
        boards = boards.copy()
        if not boards.empty:
            boards["is_traded"] = pd.to_numeric(boards.get("is_traded"), errors="coerce").fillna(0).astype(int)
            boards["listed_till_dt"] = pd.to_datetime(boards.get("listed_till"), errors="coerce")
        today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
        has_active_board = bool(boards.get("is_traded", pd.Series(dtype="int64")).gt(0).any()) if not boards.empty else False
        has_current_listing = bool(
            (boards.get("listed_till_dt", pd.Series(dtype="datetime64[ns]")).isna() | boards.get("listed_till_dt", pd.Series(dtype="datetime64[ns]")).ge(today)).any()
        ) if not boards.empty else False

        return {
            "LOOKUP_IDENTIFIER": identifier.upper().replace(" ", ""),
            "MOEX_SECID": description.get("SECID") or pd.NA,
            "MOEX_ISIN": description.get("ISIN") or pd.NA,
            "MOEX_ISSUENAME": description.get("ISSUENAME") or pd.NA,
            "MOEX_GROUP": description.get("GROUP") or pd.NA,
            "MOEX_GROUPNAME": description.get("GROUPNAME") or pd.NA,
            "MOEX_MATDATE": description.get("MATDATE") or pd.NA,
            "MOEX_HAS_DESCRIPTION": bool(description),
            "MOEX_LISTING_ROWS": int(len(boards)),
            "MOEX_HAS_ACTIVE_BOARD": has_active_board,
            "MOEX_HAS_CURRENT_LISTING": has_current_listing,
        }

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

    @staticmethod
    def _description_to_dict(payload: dict[str, Any]) -> dict[str, Any]:
        description = payload.get("description")
        if not isinstance(description, dict):
            return {}
        columns = description.get("columns")
        data = description.get("data")
        if not isinstance(columns, list) or not isinstance(data, list):
            return {}
        if "name" not in columns or "value" not in columns:
            return {}
        name_idx = columns.index("name")
        value_idx = columns.index("value")
        result: dict[str, Any] = {}
        for row in data:
            if not isinstance(row, list) or len(row) <= max(name_idx, value_idx):
                continue
            key = row[name_idx]
            if key is None:
                continue
            result[str(key)] = row[value_idx]
        return result


def _summarize_public_rating_rows(frame: pd.DataFrame, *, scope: str) -> dict[str, Any]:
    prepared = _prepare_public_rating_rows(frame, scope=scope)
    if prepared.empty:
        return {
            "rating": pd.NA,
            "source": pd.NA,
            "count": 0,
            "agencies": pd.NA,
            "rows_json": "[]",
        }

    primary_candidates = prepared[prepared["rating_kind"].astype(str).eq("credit_rating")].copy()
    if primary_candidates.empty:
        primary_candidates = prepared.copy()
    primary_candidates = primary_candidates.sort_values(
        ["rating_date", "rating_publicate_date", "agency_name_short_ru"],
        ascending=[False, False, True],
        na_position="last",
    )
    primary = primary_candidates.iloc[0]

    agencies = ", ".join(dict.fromkeys(prepared["agency_name_short_ru"].dropna().astype(str).tolist()))
    source = f"MOEX {scope} ratings"
    primary_agency = _text_or_none(primary.get("agency_name_short_ru"))
    if primary_agency:
        source = f"{source} ({primary_agency})"

    json_frame = prepared[
        [
            "agency_name_short_ru",
            "rating_level_name_short_ru",
            "normalized_rating",
            "rating_kind",
            "rating_date",
            "rating_publicate_date",
        ]
    ].copy()
    for column in ["rating_date", "rating_publicate_date"]:
        json_frame[column] = pd.to_datetime(json_frame[column], errors="coerce").dt.strftime("%Y-%m-%d")
        json_frame[column] = json_frame[column].where(json_frame[column].notna(), None)
    rows_json = json.dumps(json_frame.to_dict(orient="records"), ensure_ascii=False)

    return {
        "rating": primary.get("normalized_rating", pd.NA),
        "source": source,
        "count": int(len(prepared)),
        "agencies": agencies or pd.NA,
        "rows_json": rows_json,
    }


def _prepare_public_rating_rows(frame: pd.DataFrame, *, scope: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()

    data = frame.copy()
    data.columns = [str(column).lower() for column in data.columns]
    required = {"agency_name_short_ru", "rating_level_name_short_ru"}
    if required - set(data.columns):
        return pd.DataFrame()

    data["agency_name_short_ru"] = data["agency_name_short_ru"].apply(_text_or_none)
    data["rating_level_name_short_ru"] = data["rating_level_name_short_ru"].apply(_text_or_none)
    data["normalized_rating"] = data["rating_level_name_short_ru"].apply(_normalize_rating_safe)
    data["rating_date"] = pd.to_datetime(data.get("rating_date"), errors="coerce")
    data["rating_publicate_date"] = pd.to_datetime(data.get("rating_publicate_date"), errors="coerce")
    data["agency_id"] = pd.to_numeric(data.get("agency_id"), errors="coerce")
    data["rating_book_id"] = pd.to_numeric(data.get("rating_book_id"), errors="coerce")
    data["rating_kind"] = data.apply(lambda row: _classify_rating_kind(row, scope=scope), axis=1)
    data = data[data["normalized_rating"].notna()].copy()
    if data.empty:
        return pd.DataFrame()
    return data.reset_index(drop=True)


def _classify_rating_kind(row: pd.Series, *, scope: str) -> str:
    agency_id = int(pd.to_numeric(row.get("agency_id"), errors="coerce")) if pd.notna(pd.to_numeric(row.get("agency_id"), errors="coerce")) else None
    rating_book_id = int(pd.to_numeric(row.get("rating_book_id"), errors="coerce")) if pd.notna(pd.to_numeric(row.get("rating_book_id"), errors="coerce")) else None
    if scope == "issuer" and (agency_id, rating_book_id) in {(3, 11), (5, 43)}:
        return "self_assessment"
    return "credit_rating"


def _best_security_match(frame: pd.DataFrame, lookup: str) -> pd.Series | None:
    if frame.empty:
        return None
    data = frame.copy()
    data.columns = [str(column).lower() for column in data.columns]
    for column in ["secid", "isin", "primary_boardid", "type", "group"]:
        if column not in data.columns:
            data[column] = pd.NA

    data["match_score"] = 0
    data["secid_norm"] = data["secid"].apply(_normalize_lookup_identifier)
    data["isin_norm"] = data["isin"].apply(_normalize_lookup_identifier)
    data["match_score"] += (data["isin_norm"].eq(lookup)).astype(int) * 80
    data["match_score"] += (data["secid_norm"].eq(lookup)).astype(int) * 70
    data["match_score"] += pd.to_numeric(data.get("is_traded"), errors="coerce").fillna(0).astype(int) * 10
    data["primary_boardid_norm"] = data["primary_boardid"].apply(_text_or_none)
    data["match_score"] += data["primary_boardid_norm"].notna().astype(int) * 5
    data = data.sort_values(["match_score", "is_traded"], ascending=[False, False], na_position="last")
    if data.empty or int(data.iloc[0]["match_score"]) <= 0:
        return None
    return data.iloc[0]


def _normalize_lookup_identifier(value: Any) -> str | None:
    text = _text_or_none(value)
    if text is None:
        return None
    normalized = text.replace(" ", "").upper()
    return normalized or None


def _normalize_rating_safe(value: Any) -> str | Any:
    from bond_analyzer.analytics import normalize_rating

    rating = normalize_rating(value)
    return rating if rating is not None else pd.NA


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text
