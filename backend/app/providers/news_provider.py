from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from app.engine.sentiment import classify_news_category, classify_text_sentiment
from app.models import EarningsBrief, NewsItem

logger = logging.getLogger(__name__)

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}
CNYES_TW_NEWS_URL = "https://api.cnyes.com/media/api/v1/newslist/category/tw_stock?limit=40"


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


def _make_news_id(symbol: str, title: str, url: str) -> str:
    digest = hashlib.sha1(f"{symbol}:{title}:{url}".encode("utf-8")).hexdigest()[:12]
    return f"{symbol}-{digest}"


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


class NewsProvider:
    async def fetch_news_and_earnings(
        self, symbol: str, name: str, is_etf: bool = False
    ) -> tuple[list[NewsItem], EarningsBrief]:
        """Step 1: Fetch 24h financial news + latest earnings call / quarterly report summaries."""
        query_name = name.strip() if name and name.strip() != symbol else symbol
        # Avoid appending raw English corporate names (e.g. "GLOBALWAFERS CO LTD") to zh-TW queries
        search_target = f"{symbol} {query_name}" if _has_cjk(query_name) else f"{symbol} 台股"

        # 1. Past 24 hours financial news & analyst views
        q_24h = f"{search_target} when:1d"
        # 2. Latest earnings call / quarterly report / outlook (or ETF performance/constituents)
        if is_etf:
            q_earnings = f"{search_target} (成分股 OR 殖利率 OR 除息 OR 規模 OR 展望) when:30d"
        else:
            q_earnings = f"{search_target} (法說會 OR 季報 OR 毛利率 OR EPS OR 財測) when:30d"

        gnews_24h, gnews_earnings, cnyes_items = await asyncio.gather(
            self._fetch_google_news_rss(q_24h, max_items=12),
            self._fetch_google_news_rss(q_earnings, max_items=8),
            self._fetch_cnyes_filtered(symbol, query_name),
        )

        # Fallback to 7-day news if past-24h returned nothing (e.g. quiet weekend/holiday)
        if not gnews_24h and not cnyes_items:
            gnews_24h = await self._fetch_google_news_rss(
                f"{search_target} when:7d", max_items=10
            )

        seen_titles: set[str] = set()
        news_items: list[NewsItem] = []

        def add_entries(
            entries: list[dict[str, Any]],
            forced_category: str | None = None,
        ) -> None:
            for e in entries:
                title = e.get("title", "").strip()
                if not title:
                    continue
                norm = re.sub(r"\W+", "", title).lower()[:40]
                if norm in seen_titles:
                    continue
                pub_dt = e["published_dt"]
                seen_titles.add(norm)
                summary = e.get("summary", "").strip()
                sent = classify_text_sentiment(title, summary)
                cat = forced_category or classify_news_category(title, summary)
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

        add_entries(cnyes_items)
        add_entries(gnews_24h)
        add_entries(gnews_earnings, forced_category="法說會與季報")

        # Sort newest first
        news_items.sort(key=lambda x: x.published_at, reverse=True)
        news_items = news_items[:18]

        # Build EarningsBrief from 法說會與季報 entries
        earnings_items = [n for n in news_items if n.category == "法說會與季報"]
        if earnings_items:
            highlights = [
                f"[{item.sentiment}] {item.title}（{item.source}）"
                for item in earnings_items[:4]
            ]
            sources = list(dict.fromkeys(item.source for item in earnings_items[:4]))
            headline = (
                f"已彙整 {symbol} {query_name} 最新 {len(earnings_items)} 則"
                + (" ETF 追蹤與市場展望動態" if is_etf else "法說會、季報與財測相關資訊")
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
        url = (
            f"https://news.google.com/rss/search?q={quote_plus(query)}"
            "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        )
        try:
            async with httpx.AsyncClient(
                timeout=8.0, headers=HTTP_HEADERS, follow_redirects=True
            ) as client:
                resp = await client.get(url)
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
        return out

    async def _fetch_cnyes_filtered(
        self, symbol: str, name: str
    ) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=8.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(CNYES_TW_NEWS_URL)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            logger.debug("cnyes news fetch failed: %s", exc)
            return []

        items = payload.get("items", {}).get("data", []) if isinstance(payload, dict) else []
        out: list[dict[str, Any]] = []
        keywords = [symbol]
        if name and name != symbol:
            keywords.append(name)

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
                pub_dt = _parse_iso_time(row.get("publishAt"))
                out.append(
                    {
                        "title": title,
                        "summary": summary,
                        "source": "鉅亨網 cnyes",
                        "url": f"https://news.cnyes.com/news/id/{news_id}" if news_id else "",
                        "published_dt": pub_dt,
                    }
                )
        return out[:8]
