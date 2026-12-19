from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from app.engine.sentiment import classify_news_category, classify_text_sentiment
from app.models import EarningsBrief, NewsItem, RawFinancialMetrics

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}
CNYES_TW_NEWS_URL = "https://api.cnyes.com/media/api/v1/newslist/category/tw_stock?limit=40"
CNYES_TW_MACRO_URL = "https://api.cnyes.com/media/api/v1/newslist/category/tw_macro?limit=25"
CNYES_ESS_SEARCH_URL = "https://ess.api.cnyes.com/ess/api/v1/news/keyword"
YAHOO_TW_STOCK_RSS_URL = "https://tw.stock.yahoo.com/rss"
TWSE_MOPS_NEWS_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap04_L"

CENTRAL_BANK_KEYWORDS = (
    "央行",
    "理監事",
    "升息",
    "重貼現率",
    "楊金龍",
    "信用管制",
    "聯準會",
    "Fed",
    "FOMC",
    "利率決議",
    "美債",
    "殖利率",
    "通膨",
    "CPI",
    "鮑爾",
    "四巫日",
)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(raw, "lxml").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _parse_iso_time(raw: str | int | float | None) -> datetime:
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = date_parser.parse(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    return datetime.now(timezone.utc)


def _parse_roc_datetime(roc_date: Any, roc_time: Any = None) -> datetime:
    digits = re.sub(r"[^0-9]", "", str(roc_date or "").strip())
    if len(digits) == 7:
        year = int(digits[:3]) + 1911
        month = int(digits[3:5])
        day = int(digits[5:7])
        t_digits = re.sub(r"[^0-9]", "", str(roc_time or "").strip())
        hr = int(t_digits[:2]) if len(t_digits) >= 2 else 8
        mn = int(t_digits[2:4]) if len(t_digits) >= 4 else 0
        try:
            # Convert Taipei UTC+8 to UTC
            dt_tw = datetime(year, month, day, min(hr, 23), min(mn, 59), tzinfo=timezone.utc)
            return datetime.fromtimestamp(dt_tw.timestamp() - 8 * 3600, tz=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _make_news_id(symbol: str, title: str, url: str) -> str:
    digest = hashlib.sha1(f"{symbol}:{title}:{url}".encode("utf-8")).hexdigest()[:12]
    return f"{symbol}-{digest}"


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _is_relevant_to_symbol(
    symbol: str,
    query_name: str,
    is_etf: bool,
    title: str,
    summary: str,
    is_macro_item: bool = False,
) -> bool:
    """Reject cross-stock Google/keyword false positives that do not mention the target company."""
    if is_macro_item:
        return True
    combined = f"{title} {summary}".upper()
    if symbol.upper() in combined:
        return True
    clean_name = query_name.strip().upper()
    if clean_name and clean_name != symbol.upper():
        if clean_name in combined:
            return True
        # Handle short aliases like '台灣50', '富邦', '日月光', '中華電信'
        for suffix in ("投控", "金控", "電信", "電腦", "科技", "電子", "企業"):
            short_n = clean_name.replace(suffix, "").strip()
            if len(short_n) >= 2 and short_n in combined:
                return True
    if is_etf and any(k in combined for k in ("ETF", "台灣50", "正2", "大盤", "台股")):
        return True
    return False


class NewsProvider:
    def __init__(self) -> None:
        self._gnews_sem = asyncio.Semaphore(2)
        self._gnews_429_until: float = 0.0
        self._gnews_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._mops_cache: list[dict[str, Any]] = []
        self._mops_ts: float = 0.0
        self._mops_fail_ts: float = 0.0
        self._macro_cache: list[dict[str, Any]] = []
        self._macro_ts: float = 0.0
        self._macro_fail_ts: float = 0.0

    async def fetch_news_and_earnings(
        self,
        symbol: str,
        name: str,
        is_etf: bool = False,
        sector: str = "",
        raw_metrics: RawFinancialMetrics | None = None,
    ) -> tuple[list[NewsItem], EarningsBrief]:
        """Step 1: Fetch 24h financial news, central bank macro views, analyst research & earnings call / MOPS filings."""
        query_name = name.strip() if name and name.strip() != symbol else symbol
        # Avoid appending raw English corporate names (e.g. "GLOBALWAFERS CO LTD") to zh-TW queries
        search_target = f"{symbol} {query_name}" if _has_cjk(query_name) else f"{symbol} 台股"

        # 1. Past 24 hours financial news & analyst views
        q_24h = f"{search_target} when:1d"
        # 2. Latest earnings call / quarterly report / outlook (or ETF performance/constituents)
        if is_etf:
            q_earnings = f"{search_target} (成分股 OR 殖利率 OR 除息 OR 規模 OR 展望) when:30d"
        else:
            q_earnings = f"{search_target} (法說會 OR 季報 OR 毛利率 OR EPS OR 財測 OR 目標價) when:30d"

        gnews_24h, gnews_earnings, cnyes_items, yahoo_items, mops_items = await asyncio.gather(
            self._fetch_google_news_rss(q_24h, max_items=10),
            self._fetch_google_news_rss(q_earnings, max_items=8),
            self._fetch_cnyes_filtered(symbol, query_name, is_etf=is_etf, sector=sector),
            self._fetch_yahoo_stock_rss(symbol, max_items=10),
            self._fetch_mops_announcements(symbol),
        )

        # Fallback to 7-day news if past-24h returned nothing (e.g. quiet weekend/holiday)
        if not gnews_24h and not cnyes_items and not yahoo_items:
            gnews_24h = await self._fetch_google_news_rss(
                f"{search_target} when:7d", max_items=10
            )

        seen_titles: set[str] = set()
        news_items: list[NewsItem] = []

        def add_entries(
            entries: list[dict[str, Any]],
            forced_category: str | None = None,
            check_relevance: bool = True,
        ) -> None:
            for e in entries:
                title = e.get("title", "").strip()
                if not title:
                    continue
                summary = e.get("summary", "").strip()
                if check_relevance and not _is_relevant_to_symbol(
                    symbol,
                    query_name,
                    is_etf,
                    title,
                    summary,
                    is_macro_item=bool(e.get("is_macro")),
                ):
                    continue
                norm = re.sub(r"\W+", "", title).lower()[:40]
                if norm in seen_titles:
                    continue
                pub_dt = e["published_dt"]
                seen_titles.add(norm)
                sent = classify_text_sentiment(title, summary, sector=sector)
                cat = forced_category or e.get("category") or classify_news_category(title, summary)
                news_items.append(
                    NewsItem(
                        id=_make_news_id(symbol, title, e.get("url", "")),
                        symbol=symbol,
                        title=title,
                        summary=summary[:260],
                        source=e.get("source", "財經媒體"),
                        url=e.get("url", ""),
                        published_at=pub_dt.isoformat(),
                        category=cat,  # type: ignore[arg-type]
                        sentiment=sent.label,
                        sentiment_score=sent.score,
                        matched_keywords=sent.matched_keywords,
                    )
                )

        # Prioritize direct stock feeds & official MOPS filings before noisy search results
        add_entries(mops_items, forced_category="法說會與季報", check_relevance=False)
        add_entries(yahoo_items, check_relevance=False)
        add_entries(cnyes_items, check_relevance=True)
        add_entries(gnews_24h, check_relevance=True)
        add_entries(gnews_earnings, forced_category="法說會與季報", check_relevance=True)

        # If strict relevance filtered out everything on an obscure name, accept top unfiltered entries
        if not news_items and (gnews_24h or gnews_earnings):
            add_entries(gnews_24h, check_relevance=False)
            add_entries(gnews_earnings, forced_category="法說會與季報", check_relevance=False)

        # Sort newest first
        news_items.sort(key=lambda x: x.published_at, reverse=True)
        news_items = news_items[:18]

        # Build EarningsBrief from official MOPS monthly revenue + 法說會與季報 entries
        highlights: list[str] = []
        sources: list[str] = []
        if (
            not is_etf
            and raw_metrics is not None
            and raw_metrics.monthly_revenue_ym
            and (
                raw_metrics.monthly_revenue_yoy is not None
                or raw_metrics.cumulative_revenue_yoy is not None
            )
        ):
            parts_rev: list[str] = []
            if raw_metrics.monthly_revenue_yoy is not None:
                parts_rev.append(f"單月年增 {raw_metrics.monthly_revenue_yoy:+.2f}%")
            if raw_metrics.monthly_revenue_mom is not None:
                parts_rev.append(f"月增 {raw_metrics.monthly_revenue_mom:+.2f}%")
            if raw_metrics.cumulative_revenue_yoy is not None:
                parts_rev.append(f"累計年增 {raw_metrics.cumulative_revenue_yoy:+.2f}%")
            note_clause = f"；說明：{raw_metrics.monthly_revenue_note}" if raw_metrics.monthly_revenue_note else ""
            rev_tag = (
                "利多"
                if (raw_metrics.monthly_revenue_yoy or 0.0) >= 15.0
                else ("利空" if (raw_metrics.monthly_revenue_yoy or 0.0) < -5.0 else "中立")
            )
            highlights.append(
                f"[{rev_tag}] 官方 {raw_metrics.monthly_revenue_ym} 營收公告：{'、'.join(parts_rev)}{note_clause}（公開資訊觀測站 MOPS）"
            )
            sources.append("公開資訊觀測站 MOPS")

        earnings_items = [n for n in news_items if n.category == "法說會與季報"]
        for item in earnings_items[:4]:
            if len(highlights) >= 5:
                break
            highlights.append(f"[{item.sentiment}] {item.title}（{item.source}）")
            if item.source not in sources:
                sources.append(item.source)

        if highlights:
            headline = (
                f"已彙整 {symbol} {query_name} 最新 {len(highlights)} 則"
                + (" ETF 追蹤與市場展望動態" if is_etf else "官方營收、法說會、季報與財測資訊")
            )
        else:
            highlights = [
                f"近 30 日未檢索到 {symbol} {query_name} 獨立法說會新聞，已依據即時財報數據與 24 小時新聞流進行綜合研判。"
            ]
            sources = ["TWSE OpenAPI", "Yahoo Finance"]
            headline = f"{symbol} {query_name} 財報與市場焦點摘要"

        earnings_brief = EarningsBrief(
            headline=headline,
            highlights=highlights,
            sources=sources,
        )
        return news_items, earnings_brief

    async def _fetch_google_news_rss(
        self, query: str, max_items: int = 10
    ) -> list[dict[str, Any]]:
        now = time.monotonic()
        cached = self._gnews_cache.get(query)
        if cached and (now - cached[0]) < 300.0:
            return cached[1][:max_items]
        if self._gnews_429_until > now:
            return []

        url = (
            f"https://news.google.com/rss/search?q={quote_plus(query)}"
            "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        )
        try:
            async with self._gnews_sem:
                if self._gnews_429_until > time.monotonic():
                    return []
                async with httpx.AsyncClient(
                    timeout=8.0, headers=HTTP_HEADERS, follow_redirects=True
                ) as client:
                    resp = await client.get(url)
                    if resp.status_code == 429:
                        self._gnews_429_until = time.monotonic() + 45.0
                        logger.debug("Google News RSS rate-limited (429), entering 45s cooldown")
                        return []
                    resp.raise_for_status()
                    xml_text = resp.text
        except Exception as exc:
            logger.warning("Google News RSS fetch failed (%s): %s", query, exc)
            return []

        parsed = feedparser.parse(xml_text)
        out: list[dict[str, Any]] = []
        for entry in parsed.entries[:max_items]:
            raw_title = str(entry.get("title", "")).strip()
            source = ""
            if hasattr(entry, "source") and isinstance(entry.source, dict):
                source = str(entry.source.get("title", "")).strip()
            if " - " in raw_title and not source:
                parts = raw_title.rsplit(" - ", 1)
                raw_title, source = parts[0].strip(), parts[1].strip()
            elif " - " in raw_title and source and raw_title.endswith(f" - {source}"):
                raw_title = raw_title[: -(len(source) + 3)].strip()

            summary = _strip_html(str(entry.get("summary", "")))
            if summary == raw_title or summary.startswith(raw_title):
                summary = ""

            pub_dt = _parse_iso_time(entry.get("published") or entry.get("updated"))
            out.append(
                {
                    "title": raw_title,
                    "summary": summary,
                    "source": source or "Google 財經新聞",
                    "url": str(entry.get("link", "")),
                    "published_dt": pub_dt,
                }
            )
        self._gnews_cache[query] = (time.monotonic(), out)
        return out

    async def _fetch_yahoo_stock_rss(
        self, symbol: str, max_items: int = 10
    ) -> list[dict[str, Any]]:
        """Fetch stock-specific Taiwan financial news & institutional analyst reports from Yahoo奇摩股市 RSS."""
        url = f"{YAHOO_TW_STOCK_RSS_URL}?s={quote_plus(symbol + '.TW')}"
        try:
            async with httpx.AsyncClient(
                timeout=7.0, headers=HTTP_HEADERS, follow_redirects=True
            ) as client:
                resp = await client.get(url)
                if resp.status_code != 200 or "<rss" not in resp.text[:400].lower():
                    return []
                xml_text = resp.text
        except Exception as exc:
            logger.debug("Yahoo TW Stock RSS fetch failed (%s): %s", symbol, exc)
            return []

        parsed = feedparser.parse(xml_text)
        out: list[dict[str, Any]] = []
        for entry in parsed.entries[:max_items]:
            raw_title = str(entry.get("title", "")).strip()
            if not raw_title:
                continue
            summary = _strip_html(str(entry.get("summary") or entry.get("description") or ""))
            if summary == raw_title or summary.startswith(raw_title):
                summary = ""
            pub_dt = _parse_iso_time(entry.get("published") or entry.get("updated"))
            out.append(
                {
                    "title": raw_title,
                    "summary": summary,
                    "source": "Yahoo奇摩股市",
                    "url": str(entry.get("link", "")),
                    "published_dt": pub_dt,
                }
            )
        return out

    async def _fetch_mops_announcements(self, symbol: str) -> list[dict[str, Any]]:
        """Fetch official TWSE MOPS material corporate announcements & earnings call notices (t187ap04_L)."""
        now = time.monotonic()
        if self._mops_fail_ts > 0 and (now - self._mops_fail_ts) < 30.0:
            return []
        if not self._mops_cache or (now - self._mops_ts) > 600.0:
            try:
                async with httpx.AsyncClient(timeout=8.0, headers=HTTP_HEADERS) as client:
                    resp = await client.get(TWSE_MOPS_NEWS_URL)
                    resp.raise_for_status()
                    payload = resp.json()
                    if isinstance(payload, list):
                        self._mops_cache = [r for r in payload if isinstance(r, dict)]
                        self._mops_ts = time.monotonic()
                        self._mops_fail_ts = 0.0
                    else:
                        self._mops_fail_ts = time.monotonic()
                        return []
            except Exception as exc:
                self._mops_fail_ts = time.monotonic()
                logger.debug("TWSE MOPS t187ap04_L fetch failed: %s", exc)
                return []

        out: list[dict[str, Any]] = []
        for row in self._mops_cache:
            code = str(row.get("公司代號", "")).strip().upper()
            if code != symbol.upper():
                continue
            subj = re.sub(r"\s+", " ", str(row.get("主旨 ") or row.get("主旨") or "")).strip()
            if not subj:
                continue
            desc = re.sub(r"\s+", " ", str(row.get("說明") or "")).strip()
            pub_dt = _parse_roc_datetime(row.get("發言日期"), row.get("發言時間"))
            out.append(
                {
                    "title": f"【重大訊息】{subj}",
                    "summary": desc[:240],
                    "source": "公開資訊觀測站 MOPS",
                    "url": "https://mops.twse.com.tw/",
                    "published_dt": pub_dt,
                    "category": "法說會與季報",
                }
            )
        return out[:4]

    async def _fetch_cnyes_filtered(
        self,
        symbol: str,
        name: str,
        is_etf: bool = False,
        sector: str = "",
    ) -> list[dict[str, Any]]:
        """Fetch cnyes stock news, per-symbol ESS keyword search, and central-bank macro policy news."""
        keywords = [symbol]
        if name and name != symbol:
            keywords.append(name)
        q_kw = f"{symbol} {name}" if (name and name != symbol and _has_cjk(name)) else symbol

        out: list[dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=8.0, headers=HTTP_HEADERS) as client:
                # 1. Stock category feed + 2. Keyword ESS search in parallel
                req_cat = client.get(CNYES_TW_NEWS_URL)
                req_ess = client.get(
                    CNYES_ESS_SEARCH_URL,
                    params={"q": q_kw, "limit": 8, "page": 1},
                )
                need_macro = (
                    not self._macro_cache
                    or (time.monotonic() - self._macro_ts) > 600.0
                ) and not (
                    self._macro_fail_ts > 0
                    and (time.monotonic() - self._macro_fail_ts) < 30.0
                )
                tasks: list[Any] = [req_cat, req_ess]
                if need_macro:
                    tasks.append(client.get(CNYES_TW_MACRO_URL))

                results = await asyncio.gather(*tasks, return_exceptions=True)

                resp_cat = results[0]
                if not isinstance(resp_cat, Exception) and resp_cat.status_code == 200:
                    payload = resp_cat.json()
                    items = payload.get("items", {}).get("data", []) if isinstance(payload, dict) else []
                    for row in items:
                        title = str(row.get("title", "")).strip()
                        summary = _strip_html(str(row.get("summary", "")))
                        market_codes = [
                            str(m.get("code", "")).upper()
                            for m in (row.get("market") or [])
                            if isinstance(m, dict)
                        ]
                        combined = f"{title} {summary}"
                        if symbol in market_codes or any(k in combined for k in keywords):
                            news_id = row.get("newsId", "")
                            out.append(
                                {
                                    "title": title,
                                    "summary": summary,
                                    "source": "鉅亨網 cnyes",
                                    "url": f"https://news.cnyes.com/news/id/{news_id}" if news_id else "",
                                    "published_dt": _parse_iso_time(row.get("publishAt")),
                                }
                            )

                resp_ess = results[1]
                if not isinstance(resp_ess, Exception) and resp_ess.status_code == 200:
                    ess_payload = resp_ess.json()
                    ess_items = (
                        ess_payload.get("data", {}).get("items", [])
                        if isinstance(ess_payload, dict)
                        else []
                    )
                    for row in ess_items:
                        if not isinstance(row, dict):
                            continue
                        title = _strip_html(str(row.get("title", "")))
                        summary = _strip_html(str(row.get("summary") or row.get("content") or ""))
                        news_id = row.get("newsId", "")
                        if title:
                            out.append(
                                {
                                    "title": title,
                                    "summary": summary,
                                    "source": "鉅亨網 cnyes",
                                    "url": f"https://news.cnyes.com/news/id/{news_id}" if news_id else "",
                                    "published_dt": _parse_iso_time(row.get("publishAt")),
                                }
                            )

                if need_macro and len(results) > 2:
                    resp_mac = results[2]
                    if not isinstance(resp_mac, Exception) and resp_mac.status_code == 200:
                        mac_payload = resp_mac.json()
                        mac_rows = (
                            mac_payload.get("items", {}).get("data", [])
                            if isinstance(mac_payload, dict)
                            else []
                        )
                        if isinstance(mac_rows, list):
                            self._macro_cache = [r for r in mac_rows if isinstance(r, dict)]
                            self._macro_ts = time.monotonic()
                            self._macro_fail_ts = 0.0
                    else:
                        self._macro_fail_ts = time.monotonic()
        except Exception as exc:
            logger.debug("cnyes news fetch failed: %s", exc)

        # Include major central-bank / monetary policy headlines (especially relevant for financials, ETFs & mega-caps)
        is_rate_sensitive = (
            is_etf
            or symbol in {"2330", "2454", "2317"}
            or any(k in (sector or "") for k in ("金融", "金控", "銀行", "保險"))
        )
        if is_rate_sensitive and self._macro_cache:
            added_macro = 0
            for row in self._macro_cache:
                title = str(row.get("title", "")).strip()
                summary = _strip_html(str(row.get("summary", "")))
                combined = f"{title} {summary}"
                if any(cb in combined for cb in CENTRAL_BANK_KEYWORDS):
                    news_id = row.get("newsId", "")
                    out.append(
                        {
                            "title": title,
                            "summary": summary,
                            "source": "鉅亨網總經",
                            "url": f"https://news.cnyes.com/news/id/{news_id}" if news_id else "",
                            "published_dt": _parse_iso_time(row.get("publishAt")),
                            "category": "專家觀點",
                            "is_macro": True,
                        }
                    )
                    added_macro += 1
                    if added_macro >= 2:
                        break

        return out[:10]
