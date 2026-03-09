from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests


SMARTLAB_RATING_URLS = [
    "https://smart-lab.ru/q/ofz/",
    "https://smart-lab.ru/q/bonds/",
    "https://smart-lab.ru/q/cur_bonds/",
    "https://smart-lab.ru/q/subfed/",
    "https://smart-lab.ru/q/other_bonds/",
]
SMARTLAB_TREASURY_SECTIONS = {"ofz", "subfed"}


class SmartlabFetchError(RuntimeError):
    """Raised when Smart-Lab pages cannot be fetched or parsed."""


@dataclass
class ParsedTable:
    url: str
    section: str
    rows: list[dict[str, Any]]


class SmartlabRatingsClient:
    def __init__(self, timeout: int = 25) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
                ),
                "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
            }
        )

    def fetch_ratings(self, urls: list[str] | None = None) -> pd.DataFrame:
        target_urls = urls or SMARTLAB_RATING_URLS
        parsed_tables: list[ParsedTable] = []
        for root_url in target_urls:
            root_html = self._download(root_url)
            page_urls = self._build_page_urls(root_url, root_html)
            section = _section_from_url(root_url)
            for page_url in page_urls:
                page_html = root_html if page_url == root_url else self._download(page_url)
                parsed_tables.append(self._parse_table(page_html, page_url, section=section))

        rows: list[dict[str, Any]] = []
        for table in parsed_tables:
            rows.extend(table.rows)

        if not rows:
            return pd.DataFrame(columns=["SECID", "RATING", "RATING_SOURCE", "SMARTLAB_SECTION", "SMARTLAB_URL"])

        frame = pd.DataFrame(rows)
        frame["SECID"] = frame["SECID"].astype(str).str.strip()
        frame["RATING"] = frame["RATING"].astype(str).str.strip()
        section = frame["SMARTLAB_SECTION"].astype(str).str.lower()
        treasury_mask = section.isin(SMARTLAB_TREASURY_SECTIONS)
        frame.loc[treasury_mask & frame["RATING"].isin(["", "-"]), "RATING"] = "AAA"
        frame["has_rating"] = frame["RATING"].ne("") & frame["RATING"].ne("-")
        frame = frame.sort_values(["has_rating"], ascending=False)
        frame = frame.drop_duplicates(subset=["SECID"], keep="first")
        frame = frame[frame["has_rating"]].copy()
        frame = frame.drop(columns=["has_rating"], errors="ignore")
        frame["RATING_SOURCE"] = "SMARTLAB_SCRAPE"
        frame["SMARTLAB_FETCHED_AT_UTC"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        return frame[["SECID", "RATING", "RATING_SOURCE", "SMARTLAB_SECTION", "SMARTLAB_URL", "SMARTLAB_FETCHED_AT_UTC"]]

    def _download(self, url: str) -> str:
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.RequestException as exc:
            raise SmartlabFetchError(f"Ошибка запроса к Smart-Lab: {exc}") from exc

        if response.status_code >= 400:
            raise SmartlabFetchError(f"Smart-Lab вернул HTTP {response.status_code} для {url}")
        return response.text

    def _build_page_urls(self, root_url: str, root_html: str) -> list[str]:
        links = re.findall(r'href="([^"]*?/page\d+/)"', root_html, flags=re.I)
        absolute_links: list[str] = []
        for link in links:
            absolute_links.append(_to_absolute_url(root_url, link))

        page_numbers: list[int] = []
        for link in absolute_links:
            match = re.search(r"/page(\d+)/?$", link)
            if match:
                page_numbers.append(int(match.group(1)))

        if not page_numbers:
            return [root_url]

        max_page = max(page_numbers)
        template_link = max(absolute_links, key=lambda value: int(re.search(r"/page(\d+)/?$", value).group(1)))
        template = re.sub(r"/page\d+/?$", "/page{page}/", template_link)
        generated = [template.format(page=idx) for idx in range(1, max_page + 1)]
        return generated

    def _parse_table(self, html_text: str, page_url: str, *, section: str) -> ParsedTable:
        table_match = re.search(r"<table[^>]*>(.*?)</table>", html_text, flags=re.S | re.I)
        if not table_match:
            raise SmartlabFetchError(f"Не найдена таблица на странице {page_url}")

        table_html = table_match.group(1)
        header_match = re.search(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.S | re.I)
        if not header_match:
            raise SmartlabFetchError(f"Не найдена строка заголовка таблицы на странице {page_url}")

        headers = [
            _clean_cell_text(cell)
            for cell in re.findall(r"<th[^>]*>(.*?)</th>", header_match.group(1), flags=re.S | re.I)
        ]
        rating_index = next((idx for idx, value in enumerate(headers) if "Рейтинг" in value), None)

        rows: list[dict[str, Any]] = []
        row_html_list = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.S | re.I)
        for row_html in row_html_list[1:]:
            secid_match = re.search(r'href="/q/[^/]+/([^/?"\']+)', row_html)
            if not secid_match:
                continue
            secid = secid_match.group(1).strip()
            if not secid:
                continue

            cells = re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.S | re.I)
            rating = ""
            if rating_index is not None and rating_index < len(cells):
                rating = _clean_cell_text(cells[rating_index])

            rows.append(
                {
                    "SECID": secid,
                    "RATING": rating,
                    "SMARTLAB_SECTION": section,
                    "SMARTLAB_URL": page_url,
                }
            )

        return ParsedTable(url=page_url, section=section, rows=rows)


def _clean_cell_text(value: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", value, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    return " ".join(text.split()).strip()


def _section_from_url(url: str) -> str:
    match = re.search(r"/q/([^/]+)/", url)
    if match:
        return match.group(1).strip() or "unknown"
    tail = url.strip().rstrip("/").split("/")[-1]
    return tail or "unknown"


def _to_absolute_url(base_url: str, maybe_relative: str) -> str:
    if maybe_relative.startswith("http://") or maybe_relative.startswith("https://"):
        return maybe_relative
    if maybe_relative.startswith("/"):
        return f"https://smart-lab.ru{maybe_relative}"
    return base_url.rstrip("/") + "/" + maybe_relative.lstrip("/")
