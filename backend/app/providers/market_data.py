from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

import httpx
import yfinance as yf

from app.config import (
    CBC_LAST_DECISION_DATE,
    CBC_LAST_RATE_CHANGE_BP,
    CBC_POLICY_RATE_PCT,
    KNOWN_TICKERS,
    classify_market_cap_tier,
    compute_decayed_cbc_change_bp,
    get_fallback_market_cap,
    is_etf_symbol,
)
from app.models import (
    InstitutionalFlowSnapshot,
    OvernightMacroSnapshot,
    QuoteSnapshot,
    RawFinancialMetrics,
)

logger = logging.getLogger(__name__)

TW_SYMBOL_PATTERN = re.compile(r"^[0-9]{4,6}[A-Z]?$")

TWSE_BWIBBU_URL = "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL"
TWSE_STOCK_DAY_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TWSE_MONTHLY_REV_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"
TWSE_MI_INDEX_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
TWSE_T86_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_QUOTES_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"
TPEX_PERATIO_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis"
TPEX_MONTHLY_REV_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def validate_tw_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper().replace(".TW", "").replace(".TWO", "")
    if not TW_SYMBOL_PATTERN.match(cleaned):
        raise ValueError(
            f"無效的台股代號格式：'{symbol}'。請輸入 4~6 碼台股代號（例如 2330、0050、00631L）。"
        )
    return cleaned


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in {"-", "--", "N/A", "NaN", "None"}:
        return None
    try:
        f = float(s)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except ValueError:
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(f) if f is not None else None


def _parse_roc_date(val: Any) -> str | None:
    """Parse Taiwan ROC date (e.g. '1151209' or '115/12/09') or ISO date into 'YYYY-MM-DD'."""
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    digits = re.sub(r"[^0-9]", "", s)
    if len(digits) == 7:
        roc_year = int(digits[:3])
        month = int(digits[3:5])
        day = int(digits[5:7])
        year = roc_year + 1911
        try:
            return datetime(year, month, day).strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


def _parse_roc_ym(val: Any) -> str | None:
    """Parse Taiwan ROC year-month (e.g. '11511') into 'YYYY-MM'."""
    if val is None:
        return None
    digits = re.sub(r"[^0-9]", "", str(val).strip())
    if len(digits) == 5:
        roc_year = int(digits[:3])
        month = int(digits[3:5])
        if 1 <= month <= 12:
            return f"{roc_year + 1911:04d}-{month:02d}"
    return None


class TWSECache:
    """In-memory TTL cache for TWSE & TPEX OpenAPI bulk endpoints."""

    def __init__(self, ttl_seconds: int = 600, fail_backoff_seconds: int = 30) -> None:
        self.ttl = ttl_seconds
        self.fail_backoff = fail_backoff_seconds
        self._bwibbu: dict[str, dict[str, Any]] = {}
        self._bwibbu_ts: float = 0.0
        self._bwibbu_fail_ts: float = 0.0
        self._day_all: dict[str, dict[str, Any]] = {}
        self._day_all_ts: float = 0.0
        self._day_all_fail_ts: float = 0.0
        self._tpex_quotes: dict[str, dict[str, Any]] = {}
        self._tpex_quotes_ts: float = 0.0
        self._tpex_quotes_fail_ts: float = 0.0
        self._tpex_pe: dict[str, dict[str, Any]] = {}
        self._tpex_pe_ts: float = 0.0
        self._tpex_pe_fail_ts: float = 0.0
        self._twse_rev: dict[str, dict[str, Any]] = {}
        self._twse_rev_ts: float = 0.0
        self._twse_rev_fail_ts: float = 0.0
        self._tpex_rev: dict[str, dict[str, Any]] = {}
        self._tpex_rev_ts: float = 0.0
        self._tpex_rev_fail_ts: float = 0.0
        self._t86: dict[str, dict[str, Any]] = {}
        self._t86_date: str | None = None
        self._t86_ts: float = 0.0
        self._t86_fail_ts: float = 0.0
        self._mi_index: dict[str, dict[str, Any]] = {}
        self._mi_index_twii: dict[str, Any] | None = None
        self._mi_index_date: str | None = None
        self._mi_index_ts: float = 0.0
        self._mi_index_fail_ts: float = 0.0
        self._lock = asyncio.Lock()

    def _needs_refresh(self, data: dict[str, Any], ts: float, fail_ts: float) -> bool:
        now = time.monotonic()
        if fail_ts > 0 and (now - fail_ts) < self.fail_backoff:
            return False
        return not data or (now - ts) > self.ttl

    async def get_bwibbu(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._bwibbu, self._bwibbu_ts, self._bwibbu_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._bwibbu, self._bwibbu_ts, self._bwibbu_fail_ts):
                    await self._refresh_bwibbu()
        return self._bwibbu.get(symbol)

    async def get_day_all(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._day_all, self._day_all_ts, self._day_all_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._day_all, self._day_all_ts, self._day_all_fail_ts):
                    await self._refresh_day_all()
        return self._day_all.get(symbol)

    async def get_tpex_quote(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._tpex_quotes, self._tpex_quotes_ts, self._tpex_quotes_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._tpex_quotes, self._tpex_quotes_ts, self._tpex_quotes_fail_ts):
                    await self._refresh_tpex_quotes()
        return self._tpex_quotes.get(symbol)

    async def get_tpex_pe(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._tpex_pe, self._tpex_pe_ts, self._tpex_pe_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._tpex_pe, self._tpex_pe_ts, self._tpex_pe_fail_ts):
                    await self._refresh_tpex_pe()
        return self._tpex_pe.get(symbol)

    async def get_t86(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._t86, self._t86_ts, self._t86_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._t86, self._t86_ts, self._t86_fail_ts):
                    await self._refresh_t86()
        return self._t86.get(symbol)

    async def get_mi_index(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._mi_index, self._mi_index_ts, self._mi_index_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._mi_index, self._mi_index_ts, self._mi_index_fail_ts):
                    await self._refresh_mi_index()
        return self._mi_index.get(symbol)

    async def get_mi_twii(self) -> dict[str, Any] | None:
        if self._needs_refresh(self._mi_index, self._mi_index_ts, self._mi_index_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._mi_index, self._mi_index_ts, self._mi_index_fail_ts):
                    await self._refresh_mi_index()
        return self._mi_index_twii

    async def get_twse_monthly_rev(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._twse_rev, self._twse_rev_ts, self._twse_rev_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._twse_rev, self._twse_rev_ts, self._twse_rev_fail_ts):
                    await self._refresh_twse_rev()
        return self._twse_rev.get(symbol)

    async def get_tpex_monthly_rev(self, symbol: str) -> dict[str, Any] | None:
        if self._needs_refresh(self._tpex_rev, self._tpex_rev_ts, self._tpex_rev_fail_ts):
            async with self._lock:
                if self._needs_refresh(self._tpex_rev, self._tpex_rev_ts, self._tpex_rev_fail_ts):
                    await self._refresh_tpex_rev()
        return self._tpex_rev.get(symbol)

    async def _refresh_twse_rev(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TWSE_MONTHLY_REV_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    parsed = {
                        str(r.get("公司代號", "")).strip().upper(): r
                        for r in rows
                        if isinstance(r, dict) and r.get("公司代號")
                    }
                    if parsed:
                        self._twse_rev = parsed
                        self._twse_rev_ts = time.monotonic()
                        self._twse_rev_fail_ts = 0.0
                        return
                self._twse_rev_fail_ts = time.monotonic()
        except Exception as exc:
            self._twse_rev_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TWSE monthly revenue t187ap05_L: %s", exc)

    async def _refresh_tpex_rev(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TPEX_MONTHLY_REV_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    parsed = {
                        str(r.get("公司代號", "")).strip().upper(): r
                        for r in rows
                        if isinstance(r, dict) and r.get("公司代號")
                    }
                    if parsed:
                        self._tpex_rev = parsed
                        self._tpex_rev_ts = time.monotonic()
                        self._tpex_rev_fail_ts = 0.0
                        return
                self._tpex_rev_fail_ts = time.monotonic()
        except Exception as exc:
            self._tpex_rev_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TPEX monthly revenue mopsfin_t187ap05_O: %s", exc)

    async def _refresh_bwibbu(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TWSE_BWIBBU_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    self._bwibbu = {
                        str(r.get("Code", "")).strip().upper(): r
                        for r in rows
                        if r.get("Code")
                    }
                    self._bwibbu_ts = time.monotonic()
                    self._bwibbu_fail_ts = 0.0
        except Exception as exc:
            self._bwibbu_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TWSE BWIBBU_ALL: %s", exc)

    async def _refresh_day_all(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TWSE_STOCK_DAY_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    self._day_all = {
                        str(r.get("Code", "")).strip().upper(): r
                        for r in rows
                        if r.get("Code")
                    }
                    self._day_all_ts = time.monotonic()
                    self._day_all_fail_ts = 0.0
        except Exception as exc:
            self._day_all_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TWSE STOCK_DAY_ALL: %s", exc)

    async def _refresh_tpex_quotes(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TPEX_QUOTES_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    self._tpex_quotes = {
                        str(r.get("SecuritiesCompanyCode", "")).strip().upper(): r
                        for r in rows
                        if r.get("SecuritiesCompanyCode")
                    }
                    self._tpex_quotes_ts = time.monotonic()
                    self._tpex_quotes_fail_ts = 0.0
        except Exception as exc:
            self._tpex_quotes_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TPEX mainboard quotes: %s", exc)

    async def _refresh_tpex_pe(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                resp = await client.get(TPEX_PERATIO_URL)
                resp.raise_for_status()
                rows = resp.json()
                if isinstance(rows, list):
                    self._tpex_pe = {
                        str(r.get("SecuritiesCompanyCode", "")).strip().upper(): r
                        for r in rows
                        if r.get("SecuritiesCompanyCode")
                    }
                    self._tpex_pe_ts = time.monotonic()
                    self._tpex_pe_fail_ts = 0.0
        except Exception as exc:
            self._tpex_pe_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TPEX PE ratio analysis: %s", exc)

    async def _refresh_t86(self) -> None:
        """Fetch latest TWSE T86 institutional investor net buy/sell (三大法人買賣超)."""
        tw_tz = timezone(timedelta(hours=8))
        today_tw = datetime.now(tw_tz).date()
        try:
            async with httpx.AsyncClient(timeout=8.0, headers=HTTP_HEADERS) as client:
                for offset in range(12):
                    dt = today_tw - timedelta(days=offset)
                    if dt.weekday() >= 5:
                        continue
                    date_param = dt.strftime("%Y%m%d")
                    resp = await client.get(
                        TWSE_T86_URL,
                        params={"date": date_param, "selectType": "ALLBUT0999", "response": "json"},
                    )
                    if resp.status_code != 200:
                        continue
                    payload = resp.json()
                    if payload.get("stat") != "OK" or not payload.get("data"):
                        continue
                    parsed: dict[str, dict[str, Any]] = {}
                    iso_date = dt.strftime("%Y-%m-%d")
                    for row in payload["data"]:
                        if not isinstance(row, list) or len(row) < 12:
                            continue
                        code = str(row[0]).strip().upper()
                        if not code:
                            continue
                        # Official TWSE T86 columns:
                        # [4]=外陸資買賣超(不含自營), [7]=外資自營買賣超, [10]=投信買賣超, [11]=自營商買賣超, [-1]=三大法人合計
                        f_main = _safe_int(row[4]) or 0
                        f_prop = _safe_int(row[7]) if len(row) > 7 else 0
                        foreign_net = f_main + (f_prop or 0)
                        trust_net = _safe_int(row[10])
                        dealer_net = _safe_int(row[11])
                        total_net = _safe_int(row[-1])
                        parsed[code] = {
                            "trade_date": iso_date,
                            "foreign_net_shares": foreign_net,
                            "trust_net_shares": trust_net,
                            "dealer_net_shares": dealer_net,
                            "total_net_shares": total_net,
                        }
                    if parsed:
                        self._t86 = parsed
                        self._t86_date = iso_date
                        self._t86_ts = time.monotonic()
                        self._t86_fail_ts = 0.0
                        return
            self._t86_fail_ts = time.monotonic()
        except Exception as exc:
            self._t86_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TWSE T86 institutional flow: %s", exc)

    async def _refresh_mi_index(self) -> None:
        """Fetch latest official TWSE MI_INDEX daily closing quotes (more timely than STOCK_DAY_ALL / yfinance)."""
        tw_tz = timezone(timedelta(hours=8))
        today_tw = datetime.now(tw_tz).date()
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=HTTP_HEADERS) as client:
                for offset in range(10):
                    dt = today_tw - timedelta(days=offset)
                    if dt.weekday() >= 5:
                        continue
                    date_param = dt.strftime("%Y%m%d")
                    resp = await client.get(
                        TWSE_MI_INDEX_URL,
                        params={"date": date_param, "type": "ALLBUT0999", "response": "json"},
                    )
                    if resp.status_code != 200:
                        continue
                    payload = resp.json()
                    if payload.get("stat") != "OK" or not payload.get("tables"):
                        continue
                    parsed: dict[str, dict[str, Any]] = {}
                    twii_patch: dict[str, Any] | None = None
                    iso_date = dt.strftime("%Y-%m-%d")
                    for tbl in payload["tables"]:
                        title = str(tbl.get("title", ""))
                        if "價格指數(臺灣證券交易所)" in title and tbl.get("data"):
                            for idx_row in tbl["data"]:
                                if idx_row and "發行量加權股價指數" in str(idx_row[0]):
                                    t_close = _safe_float(idx_row[1])
                                    if t_close is not None and t_close > 0:
                                        twii_patch = {"trade_date": iso_date, "close": t_close}
                                    break
                        if "每日收盤行情" not in title or not tbl.get("data"):
                            continue
                        for row in tbl["data"]:
                            if not isinstance(row, list) or len(row) < 11:
                                continue
                            code = str(row[0]).strip().upper()
                            close = _safe_float(row[8])
                            if not code or close is None or close <= 0:
                                continue
                            open_p = _safe_float(row[5]) or close
                            high_p = _safe_float(row[6]) or max(open_p, close)
                            low_p = _safe_float(row[7]) or min(open_p, close)
                            dir_str = str(row[9])
                            no_compare = "X" in dir_str
                            if no_compare:
                                change = None
                                prev_close = None
                            else:
                                sign = -1.0 if "-" in dir_str else (1.0 if "+" in dir_str else 0.0)
                                diff_abs = _safe_float(row[10])
                                change = round(sign * diff_abs, 4) if diff_abs is not None else None
                                prev_close = (
                                    round(close - change, 4)
                                    if (change is not None and close - change > 0)
                                    else None
                                )
                            parsed[code] = {
                                "trade_date": iso_date,
                                "name": str(row[1]).strip(),
                                "open": open_p,
                                "high": high_p,
                                "low": low_p,
                                "close": close,
                                "previous_close": prev_close,
                                "change": change,
                                "volume": _safe_int(row[2]),
                                "no_compare": no_compare,
                            }
                    if parsed:
                        self._mi_index = parsed
                        self._mi_index_twii = twii_patch
                        self._mi_index_date = iso_date
                        self._mi_index_ts = time.monotonic()
                        self._mi_index_fail_ts = 0.0
                        return
            self._mi_index_fail_ts = time.monotonic()
        except Exception as exc:
            self._mi_index_fail_ts = time.monotonic()
            logger.warning("Failed to fetch TWSE MI_INDEX daily quotes: %s", exc)


def _is_us_regular_session(now_utc: datetime | None = None) -> bool:
    """Return True during US equity regular trading hours (Mon-Fri 09:30-16:05 America/New_York)."""
    utc_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        et_dt = utc_dt.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        yr = utc_dt.year
        mar_1 = datetime(yr, 3, 1, tzinfo=timezone.utc)
        dst_start = mar_1 + timedelta(days=(6 - mar_1.weekday()) % 7 + 7, hours=7)
        nov_1 = datetime(yr, 11, 1, tzinfo=timezone.utc)
        dst_end = nov_1 + timedelta(days=(6 - nov_1.weekday()) % 7, hours=6)
        offset = timedelta(hours=-4 if dst_start <= utc_dt < dst_end else -5)
        et_dt = utc_dt.astimezone(timezone(offset))
    if et_dt.weekday() >= 5:
        return False
    mins = et_dt.hour * 60 + et_dt.minute
    return (9 * 60 + 30) <= mins <= (16 * 60 + 5)


class OvernightMacroCache:
    """In-memory TTL cache for overnight US market cues (^GSPC, ^SOX, TSM ADR)."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        fail_backoff_seconds: int = 120,
        intraday_ttl_seconds: int = 300,
    ) -> None:
        self.ttl = ttl_seconds
        self.fail_backoff = fail_backoff_seconds
        self.intraday_ttl = intraday_ttl_seconds
        self._data: dict[str, Any] | None = None
        self._ts: float = 0.0
        self._fail_ts: float = 0.0
        self._lock = asyncio.Lock()

    def _needs_refresh(self) -> bool:
        now = time.monotonic()
        if self._fail_ts > 0 and (now - self._fail_ts) < self.fail_backoff:
            return False
        effective_ttl = min(self.ttl, self.intraday_ttl) if _is_us_regular_session() else self.ttl
        return self._data is None or (now - self._ts) > effective_ttl

    async def get_snapshot(
        self,
        tw_last_trade_date: str | None,
        mi_twii: dict[str, Any] | None = None,
        mi_twii_fetcher: Callable[[], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> OvernightMacroSnapshot | None:
        if self._needs_refresh():
            async with self._lock:
                if self._needs_refresh():
                    await asyncio.to_thread(self._refresh_sync)
        if not self._data:
            return None
        us_date = self._data.get("trade_date")
        is_fresh = bool(
            us_date
            and tw_last_trade_date
            and str(us_date) >= str(tw_last_trade_date)
        )
        twii_r20 = self._data.get("twii_return_20d")
        twii_r60 = self._data.get("twii_return_60d")
        # Patch stale Yahoo Finance ^TWII with official TWSE MI_INDEX TAIEX close
        # when yfinance has a trailing NaN bar right after Taiwan market close
        # (including when the analyzed symbol is an OTC/TPEX stock that didn't fetch MI_INDEX yet).
        yf_twii_date = self._data.get("_twii_last_date")
        if (
            mi_twii is None
            and mi_twii_fetcher is not None
            and tw_last_trade_date
            and (not yf_twii_date or str(tw_last_trade_date) > str(yf_twii_date))
        ):
            try:
                mi_twii = await mi_twii_fetcher()
            except Exception as exc:
                logger.debug("Lazy MI_INDEX TAIEX fetch failed: %s", exc)
        if mi_twii and mi_twii.get("close") and mi_twii.get("trade_date"):
            mi_close = _safe_float(mi_twii.get("close"))
            mi_dt = str(mi_twii["trade_date"])
            if mi_close is not None and mi_close > 0 and (not yf_twii_date or mi_dt > str(yf_twii_date)):
                t_closes: list[float] = list(self._data.get("_twii_closes_tail", []))
                if t_closes:
                    updated = t_closes + [mi_close]
                    if len(updated) >= 21 and updated[-21] > 0:
                        twii_r20 = round((updated[-1] - updated[-21]) / updated[-21] * 100.0, 2)
                    if len(updated) >= 61 and updated[-61] > 0:
                        twii_r60 = round((updated[-1] - updated[-61]) / updated[-61] * 100.0, 2)
        return OvernightMacroSnapshot(
            trade_date=us_date,
            sp500_change_pct=self._data.get("sp500_change_pct"),
            sox_change_pct=self._data.get("sox_change_pct"),
            tsm_adr_change_pct=self._data.get("tsm_adr_change_pct"),
            vix_level=self._data.get("vix_level"),
            vix_change_pct=self._data.get("vix_change_pct"),
            twii_return_20d=twii_r20,
            twii_return_60d=twii_r60,
            us_10y_yield=self._data.get("us_10y_yield"),
            us_10y_change_bp=self._data.get("us_10y_change_bp"),
            us_10y_20d_change_bp=self._data.get("us_10y_20d_change_bp"),
            us_10y_60d_change_bp=self._data.get("us_10y_60d_change_bp"),
            us_3m_yield=self._data.get("us_3m_yield"),
            us_3m_60d_change_bp=self._data.get("us_3m_60d_change_bp"),
            usd_twd=self._data.get("usd_twd"),
            usd_twd_change_pct=self._data.get("usd_twd_change_pct"),
            usd_twd_20d_change_pct=self._data.get("usd_twd_20d_change_pct"),
            tw_policy_rate_pct=CBC_POLICY_RATE_PCT,
            cbc_rate_change_bp=compute_decayed_cbc_change_bp(
                CBC_LAST_DECISION_DATE,
                CBC_LAST_RATE_CHANGE_BP,
                as_of=tw_last_trade_date,
            ),
            is_fresh_for_tw=is_fresh,
        )

    def _refresh_sync(self) -> None:
        try:
            mapping = {
                "sp500_change_pct": "^GSPC",
                "sox_change_pct": "^SOX",
                "tsm_adr_change_pct": "TSM",
                "vix_change_pct": "^VIX",
            }
            fetched: dict[str, Any] = {}
            dates: list[str] = []
            change_dates: dict[str, str] = {}
            for key, sym in mapping.items():
                try:
                    hist = yf.Ticker(sym).history(period="5d", interval="1d", auto_adjust=False)
                    if hist is None or hist.empty:
                        continue
                    closes = hist["Close"].dropna()
                    if len(closes) < 2:
                        continue
                    c_now = _safe_float(closes.iloc[-1])
                    c_prev = _safe_float(closes.iloc[-2])
                    if c_now is not None and c_prev and c_prev > 0:
                        bar_dt = closes.index[-1].strftime("%Y-%m-%d")
                        fetched[key] = round((c_now - c_prev) / c_prev * 100.0, 2)
                        change_dates[key] = bar_dt
                        if sym == "^VIX":
                            fetched["vix_level"] = round(c_now, 2)
                        else:
                            dates.append(bar_dt)
                except Exception as exc:
                    logger.debug("Overnight macro fetch failed for %s: %s", sym, exc)

            # Interest-rate yield curve (^TNX 10Y Treasury, ^IRX 3M T-bill) & USD/TWD FX (TWD=X)
            for rate_sym, prefix in (("^TNX", "us_10y"), ("^IRX", "us_3m"), ("TWD=X", "usd_twd")):
                try:
                    r_hist = yf.Ticker(rate_sym).history(period="6mo", interval="1d", auto_adjust=False)
                    if r_hist is None or r_hist.empty:
                        continue
                    r_closes = r_hist["Close"].dropna()
                    if r_closes.empty:
                        continue
                    c_now = _safe_float(r_closes.iloc[-1])
                    if c_now is None or c_now <= 0:
                        continue
                    r_dt = r_closes.index[-1].strftime("%Y-%m-%d")
                    if prefix == "usd_twd":
                        fetched["usd_twd"] = round(c_now, 3)
                        if len(r_closes) >= 2:
                            c_prev = _safe_float(r_closes.iloc[-2])
                            if c_prev and c_prev > 0:
                                fetched["usd_twd_change_pct"] = round((c_now - c_prev) / c_prev * 100.0, 2)
                                change_dates["usd_twd_change_pct"] = r_dt
                        if len(r_closes) >= 21:
                            c_20 = _safe_float(r_closes.iloc[-21])
                            if c_20 and c_20 > 0:
                                fetched["usd_twd_20d_change_pct"] = round((c_now - c_20) / c_20 * 100.0, 2)
                    else:
                        fetched[f"{prefix}_yield"] = round(c_now, 3)
                        if prefix == "us_10y" and len(r_closes) >= 2:
                            c_prev = _safe_float(r_closes.iloc[-2])
                            if c_prev is not None:
                                fetched["us_10y_change_bp"] = round((c_now - c_prev) * 100.0, 1)
                                change_dates["us_10y_change_bp"] = r_dt
                        if prefix == "us_10y" and len(r_closes) >= 21:
                            c_20 = _safe_float(r_closes.iloc[-21])
                            if c_20 is not None:
                                fetched["us_10y_20d_change_bp"] = round((c_now - c_20) * 100.0, 1)
                        if len(r_closes) >= 61:
                            c_60 = _safe_float(r_closes.iloc[-61])
                            if c_60 is not None:
                                fetched[f"{prefix}_60d_change_bp"] = round((c_now - c_60) * 100.0, 1)
                except Exception as exc:
                    logger.debug("Rate/FX macro fetch failed for %s: %s", rate_sym, exc)

            # TAIEX (^TWII) 20D & 60D benchmark returns for relative strength (RS) calculation
            try:
                twii_hist = yf.Ticker("^TWII").history(period="6mo", interval="1d", auto_adjust=False)
                if twii_hist is not None and not twii_hist.empty:
                    t_closes = twii_hist["Close"].dropna()
                    if not t_closes.empty:
                        fetched["_twii_last_date"] = t_closes.index[-1].strftime("%Y-%m-%d")
                        fetched["_twii_closes_tail"] = [float(v) for v in t_closes.tail(65).tolist()]
                    if len(t_closes) >= 21:
                        c_last = _safe_float(t_closes.iloc[-1])
                        c_20 = _safe_float(t_closes.iloc[-21])
                        if c_last and c_20 and c_20 > 0:
                            fetched["twii_return_20d"] = round((c_last - c_20) / c_20 * 100.0, 2)
                    if len(t_closes) >= 61:
                        c_last = _safe_float(t_closes.iloc[-1])
                        c_60 = _safe_float(t_closes.iloc[-61])
                        if c_last and c_60 and c_60 > 0:
                            fetched["twii_return_60d"] = round((c_last - c_60) / c_60 * 100.0, 2)
            except Exception as exc:
                logger.debug("TAIEX benchmark fetch failed: %s", exc)

            if fetched and dates:
                latest_us_dt = max(dates)
                fetched["trade_date"] = latest_us_dt
                # Drop any 1D change series whose latest bar lags `latest_us_dt` (e.g. delayed index feed at US open)
                for chg_key, dt_val in change_dates.items():
                    if dt_val < latest_us_dt:
                        fetched.pop(chg_key, None)
                self._data = fetched
                self._ts = time.monotonic()
                self._fail_ts = 0.0
            else:
                self._fail_ts = time.monotonic()
        except Exception as exc:
            self._fail_ts = time.monotonic()
            logger.warning("Overnight macro refresh failed: %s", exc)


class MarketDataProvider:
    def __init__(self) -> None:
        self.twse_cache = TWSECache(ttl_seconds=600)
        self.macro_cache = OvernightMacroCache(ttl_seconds=1800)

    async def resolve_symbol_meta(self, symbol: str) -> tuple[str, str, bool]:
        """Return (name, sector, is_etf) for a validated Taiwan stock symbol."""
        sym = validate_tw_symbol(symbol)
        if sym in KNOWN_TICKERS:
            meta = KNOWN_TICKERS[sym]
            return meta["name"], meta["sector"], bool(meta["is_etf"])

        bw = await self.twse_cache.get_bwibbu(sym)
        if bw and bw.get("Name"):
            etf = is_etf_symbol(sym)
            return str(bw["Name"]).strip(), "ETF" if etf else "台股上市", etf

        day = await self.twse_cache.get_day_all(sym)
        if day and day.get("Name"):
            etf = is_etf_symbol(sym)
            return str(day["Name"]).strip(), "ETF" if etf else "台股上市", etf

        tpex_q = await self.twse_cache.get_tpex_quote(sym)
        if tpex_q and tpex_q.get("CompanyName"):
            etf = is_etf_symbol(sym)
            return str(tpex_q["CompanyName"]).strip(), "ETF" if etf else "台股上櫃", etf

        tpex_pe = await self.twse_cache.get_tpex_pe(sym)
        if tpex_pe and tpex_pe.get("CompanyName"):
            etf = is_etf_symbol(sym)
            return str(tpex_pe["CompanyName"]).strip(), "ETF" if etf else "台股上櫃", etf

        etf = is_etf_symbol(sym)
        return sym, "ETF" if etf else "台股", etf

    async def fetch_market_and_financials(
        self, symbol: str
    ) -> tuple[QuoteSnapshot, RawFinancialMetrics]:
        sym = validate_tw_symbol(symbol)
        known = KNOWN_TICKERS.get(sym, {})
        etf = bool(known.get("is_etf", is_etf_symbol(sym)))

        twse_bw, twse_day, twse_t86 = await asyncio.gather(
            self.twse_cache.get_bwibbu(sym),
            self.twse_cache.get_day_all(sym),
            self.twse_cache.get_t86(sym),
        )

        # If found on TWSE, fetch MI_INDEX in parallel with Yahoo Finance;
        # otherwise check TPEX (OTC / 上櫃) in parallel with Yahoo Finance, and fall back to MI_INDEX if not TPEX.
        tpex_q: dict[str, Any] | None = None
        tpex_pe: dict[str, Any] | None = None
        twse_mi: dict[str, Any] | None = None
        if twse_bw or twse_day:
            twse_mi, yf_data = await asyncio.gather(
                self.twse_cache.get_mi_index(sym),
                asyncio.to_thread(self._fetch_yfinance_sync, sym, etf),
            )
        else:
            tpex_q, tpex_pe, yf_data = await asyncio.gather(
                self.twse_cache.get_tpex_quote(sym),
                self.twse_cache.get_tpex_pe(sym),
                asyncio.to_thread(self._fetch_yfinance_sync, sym, etf),
            )
            if not tpex_q and not tpex_pe:
                twse_mi = await self.twse_cache.get_mi_index(sym)

        name = (
            known.get("name")
            or (twse_bw.get("Name") if twse_bw else None)
            or (twse_day.get("Name") if twse_day else None)
            or (twse_mi.get("name") if twse_mi else None)
            or (tpex_q.get("CompanyName") if tpex_q else None)
            or (tpex_pe.get("CompanyName") if tpex_pe else None)
            or yf_data.get("name")
            or sym
        )
        name = str(name).strip()
        sector = (
            known.get("sector")
            or yf_data.get("sector")
            or ("ETF" if etf else ("台股上櫃" if (tpex_q or tpex_pe) else "台股"))
        )
        market = (
            yf_data.get("market")
            or ("TWSE" if (twse_bw or twse_day or twse_mi) else ("TPEX" if (tpex_q or tpex_pe) else "TWSE/TPEX"))
        )

        # Price & change: prefer Yahoo Finance intraday/latest close, fallback to TWSE/TPEX
        price = yf_data.get("price")
        prev_close = yf_data.get("previous_close")
        change = yf_data.get("change")
        change_pct = yf_data.get("change_percent")
        volume = yf_data.get("volume")
        last_trade_date = yf_data.get("last_trade_date")
        ma5 = yf_data.get("ma5")
        ma20 = yf_data.get("ma20")
        ma60 = yf_data.get("ma60")
        return_20d = yf_data.get("return_20d")
        return_60d = yf_data.get("return_60d")
        rsi_14 = yf_data.get("rsi_14")
        volatility_pct = yf_data.get("volatility_pct")
        high_52w = yf_data.get("high_52w")
        low_52w = yf_data.get("low_52w")
        price_history: list[dict[str, Any]] = list(yf_data.get("price_history", []))
        ohlcv_history: list[dict[str, Any]] = list(yf_data.get("ohlcv_history", []))

        # Patch stale Yahoo Finance close when official TWSE MI_INDEX or TPEX OpenAPI already published
        # a newer close (common right after Taiwan market close when yfinance emits a trailing NaN close bar).
        official_patch: dict[str, Any] | None = None
        patch_is_twse_mi = False
        if twse_mi and twse_mi.get("close") is not None:
            official_patch = twse_mi
            patch_is_twse_mi = True
        elif tpex_q:
            tpex_close = _safe_float(tpex_q.get("Close"))
            if tpex_close is not None and tpex_close > 0:
                tpex_change = _safe_float(tpex_q.get("Change"))
                tpex_prev = (
                    round(tpex_close - tpex_change, 4)
                    if (tpex_change is not None and tpex_close - tpex_change > 0)
                    else None
                )
                tpex_open = _safe_float(tpex_q.get("Open")) or tpex_close
                tpex_high = _safe_float(tpex_q.get("High")) or max(tpex_open, tpex_close)
                tpex_low = _safe_float(tpex_q.get("Low")) or min(tpex_open, tpex_close)
                official_patch = {
                    "trade_date": _parse_roc_date(tpex_q.get("Date")),
                    "open": tpex_open,
                    "high": tpex_high,
                    "low": tpex_low,
                    "close": tpex_close,
                    "previous_close": tpex_prev,
                    "change": tpex_change,
                    "volume": _safe_int(tpex_q.get("TradingShares")),
                    "no_compare": False,
                }

        mi_applied = False
        official_applied = False
        if official_patch and official_patch.get("close") is not None:
            patch_date = official_patch.get("trade_date")
            if price is None or (patch_date and (not last_trade_date or str(patch_date) > str(last_trade_date))):
                p_close = float(official_patch["close"])
                no_compare = bool(official_patch.get("no_compare"))
                p_change = official_patch.get("change")
                p_prev = official_patch.get("previous_close")
                if not no_compare:
                    if p_prev is None and price is not None and price > 0:
                        p_prev = price
                    if p_change is None and p_prev is not None:
                        p_change = p_close - p_prev
                price = p_close
                prev_close = p_prev
                change = p_change
                change_pct = (
                    (p_change / p_prev * 100.0)
                    if (not no_compare and p_change is not None and p_prev and p_prev > 0)
                    else (None if no_compare else change_pct)
                )
                if official_patch.get("volume") is not None:
                    volume = official_patch["volume"]
                if high_52w is not None and p_close > high_52w:
                    high_52w = p_close
                if low_52w is not None and p_close < low_52w:
                    low_52w = p_close
                if patch_date:
                    last_trade_date = str(patch_date)
                    mmdd = f"{patch_date[5:7]}/{patch_date[8:10]}" if len(str(patch_date)) >= 10 else str(patch_date)
                    if not price_history or price_history[-1].get("date") != mmdd:
                        price_history = (price_history + [{"date": mmdd, "close": round(p_close, 2)}])[-30:]
                    else:
                        price_history[-1] = {"date": mmdd, "close": round(p_close, 2)}
                    p_open = float(official_patch.get("open") or p_close)
                    p_high = float(official_patch.get("high") or max(p_open, p_close))
                    p_low = float(official_patch.get("low") or min(p_open, p_close))
                    p_vol = float(official_patch.get("volume") or 0)
                    patched_bar = {
                        "date": str(patch_date)[:10],
                        "open": round(max(0.01, p_open), 2),
                        "high": round(max(0.01, p_high, p_open, p_close), 2),
                        "low": round(max(0.01, min(p_low, p_open, p_close)), 2),
                        "close": round(max(0.01, p_close), 2),
                        "volume": max(0.0, p_vol),
                    }
                    if not ohlcv_history or ohlcv_history[-1].get("date") != patched_bar["date"]:
                        ohlcv_history = (ohlcv_history + [patched_bar])[-120:]
                    else:
                        ohlcv_history[-1] = patched_bar

                closes_tail: list[float] = list(yf_data.get("_closes_tail", []))
                if closes_tail:
                    updated_closes = closes_tail + [p_close]
                    if len(updated_closes) >= 5:
                        ma5 = sum(updated_closes[-5:]) / 5.0
                    if len(updated_closes) >= 20:
                        ma20 = sum(updated_closes[-20:]) / 20.0
                    if len(updated_closes) >= 60:
                        ma60 = sum(updated_closes[-60:]) / 60.0
                    if len(updated_closes) >= 21 and updated_closes[-21] > 0:
                        return_20d = (p_close - updated_closes[-21]) / updated_closes[-21] * 100.0
                    if len(updated_closes) >= 61 and updated_closes[-61] > 0:
                        return_60d = (p_close - updated_closes[-61]) / updated_closes[-61] * 100.0
                    if len(updated_closes) >= 15:
                        diffs = [updated_closes[i] - updated_closes[i - 1] for i in range(len(updated_closes) - 14, len(updated_closes))]
                        avg_gain = sum(d for d in diffs if d > 0) / 14.0
                        avg_loss = sum(-d for d in diffs if d < 0) / 14.0
                        rsi_14 = (100.0 if avg_gain > 0 else 50.0) if avg_loss == 0 else (100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
                    if len(updated_closes) >= 20:
                        rets = [
                            (updated_closes[i] - updated_closes[i - 1]) / updated_closes[i - 1]
                            for i in range(1, len(updated_closes))
                            if updated_closes[i - 1] > 0
                        ][-60:]
                        if len(rets) >= 10:
                            mean_r = sum(rets) / len(rets)
                            var_r = sum((r - mean_r) ** 2 for r in rets) / max(len(rets) - 1, 1)
                            volatility_pct = math.sqrt(var_r) * math.sqrt(252.0) * 100.0
                official_applied = True
                mi_applied = patch_is_twse_mi

        if price is None and twse_day:
            price = _safe_float(twse_day.get("ClosingPrice"))
            twse_change = _safe_float(twse_day.get("Change"))
            if price is not None and twse_change is not None:
                change = twse_change
                prev_close = round(price - twse_change, 2)
                if prev_close and prev_close > 0:
                    change_pct = round((twse_change / prev_close) * 100.0, 2)
            volume = _safe_int(twse_day.get("TradeVolume"))
        elif price is None and tpex_q:
            price = _safe_float(tpex_q.get("Close"))
            tpex_change = _safe_float(tpex_q.get("Change"))
            if price is not None and tpex_change is not None:
                change = tpex_change
                prev_close = round(price - tpex_change, 2)
                if prev_close and prev_close > 0:
                    change_pct = round((tpex_change / prev_close) * 100.0, 2)
            volume = _safe_int(tpex_q.get("TradingShares"))

        # PE ratio: prefer official TWSE/TPEX PE, fallback to Yahoo Finance
        twse_pe = _safe_float(twse_bw.get("PEratio")) if twse_bw else None
        twse_pb = _safe_float(twse_bw.get("PBratio")) if twse_bw else None
        twse_dy = _safe_float(twse_bw.get("DividendYield")) if twse_bw else None

        otc_pe = _safe_float(tpex_pe.get("PriceEarningRatio")) if tpex_pe else None
        otc_pb = _safe_float(tpex_pe.get("PriceBookRatio")) if tpex_pe else None
        otc_dy = _safe_float(tpex_pe.get("YieldRatio")) if tpex_pe else None

        official_pe = twse_pe if (twse_pe is not None and twse_pe > 0) else (
            otc_pe if (otc_pe is not None and otc_pe > 0) else None
        )
        pe_ratio = official_pe if official_pe is not None else yf_data.get("pe_ratio")
        pb_ratio = (
            twse_pb
            if twse_pb is not None
            else (otc_pb if otc_pb is not None else yf_data.get("pb_ratio"))
        )
        dividend_yield = (
            twse_dy
            if twse_dy is not None
            else (otc_dy if otc_dy is not None else yf_data.get("dividend_yield"))
        )

        sources: list[str] = []
        if twse_bw or twse_day:
            sources.append("TWSE OpenAPI")
        if mi_applied:
            sources.append("TWSE MI_INDEX")
        if tpex_q or tpex_pe:
            sources.append("TPEX OpenAPI")
        if yf_data.get("ok"):
            sources.append(f"Yahoo Finance ({yf_data.get('yf_symbol', sym + '.TW')})")

        market_cap = yf_data.get("market_cap")
        if market_cap is None:
            market_cap = get_fallback_market_cap(sym)
        market_cap_tier = classify_market_cap_tier(market_cap, is_etf=etf)

        mi_twii = self.twse_cache._mi_index_twii
        overnight_macro: OvernightMacroSnapshot | None = None
        if (yf_data.get("ok") or official_applied) and last_trade_date:
            try:
                overnight_macro = await self.macro_cache.get_snapshot(
                    last_trade_date,
                    mi_twii=mi_twii,
                    mi_twii_fetcher=self.twse_cache.get_mi_twii,
                )
            except TypeError:
                # Backward compatibility with test monkeypatches using 1-arg fake_macro(dt)
                overnight_macro = await self.macro_cache.get_snapshot(last_trade_date)

        institutional_flow: InstitutionalFlowSnapshot | None = None
        if twse_t86 and twse_t86.get("total_net_shares") is not None:
            total_net = twse_t86.get("total_net_shares")
            t86_date = twse_t86.get("trade_date")
            avg_vol = yf_data.get("avg_volume_20d")
            # Only divide by today's volume when T86 matches the same trade date and volume is not
            # an early intraday partial reading; otherwise use 20-day average volume.
            same_day_full_vol = (
                volume is not None
                and volume > 0
                and t86_date == last_trade_date
                and (avg_vol is None or avg_vol <= 0 or volume >= avg_vol * 0.25)
            )
            vol_denom = volume if same_day_full_vol else (avg_vol if (avg_vol and avg_vol > 0) else volume)
            net_ratio = (
                round(max(-1.0, min(1.0, total_net / vol_denom)), 4)
                if (total_net is not None and vol_denom and vol_denom > 0)
                else None
            )
            institutional_flow = InstitutionalFlowSnapshot(
                trade_date=t86_date,
                foreign_net_shares=twse_t86.get("foreign_net_shares"),
                trust_net_shares=twse_t86.get("trust_net_shares"),
                dealer_net_shares=twse_t86.get("dealer_net_shares"),
                total_net_shares=total_net,
                net_volume_ratio=net_ratio,
            )

        # Fetch official MOPS monthly revenue (TWSE t187ap05_L / TPEX mopsfin_t187ap05_O) for non-ETF equities
        mops_rev: dict[str, Any] | None = None
        if not etf:
            if tpex_q or tpex_pe:
                mops_rev = await self.twse_cache.get_tpex_monthly_rev(sym)
            elif twse_bw or twse_day or twse_mi:
                mops_rev = await self.twse_cache.get_twse_monthly_rev(sym)

        rev_ym: str | None = None
        m_rev_yoy: float | None = None
        m_rev_mom: float | None = None
        cum_rev_yoy: float | None = None
        rev_note = ""
        if mops_rev:
            rev_ym = _parse_roc_ym(mops_rev.get("資料年月"))
            m_rev_yoy = _safe_float(mops_rev.get("營業收入-去年同月增減(%)"))
            m_rev_mom = _safe_float(mops_rev.get("營業收入-上月比較增減(%)"))
            cum_rev_yoy = _safe_float(mops_rev.get("累計營業收入-前期比較增減(%)"))
            raw_note = str(mops_rev.get("備註") or "").strip()
            if raw_note and raw_note not in {"-", "--", "無", "N/A", "None"}:
                rev_note = raw_note
            if "MOPS 公開資訊觀測站" not in sources:
                sources.append("MOPS 公開資訊觀測站")

        # Fallback to official MOPS YoY if Yahoo Finance quarterly YoY is missing (use cumulative YTD for volatile financials)
        is_fin_sector = (not etf) and any(kw in (sector or "") for kw in ("金融", "金控", "銀行", "保險"))
        final_rev_yoy = yf_data.get("revenue_yoy")
        if final_rev_yoy is None and not etf:
            final_rev_yoy = cum_rev_yoy if is_fin_sector else (m_rev_yoy if m_rev_yoy is not None else cum_rev_yoy)

        quote = QuoteSnapshot(
            symbol=sym,
            name=name,
            sector=sector,
            is_etf=etf,
            market=market,
            price=round(price, 2) if price is not None else None,
            previous_close=round(prev_close, 2) if prev_close is not None else None,
            change=round(change, 2) if change is not None else None,
            change_percent=round(change_pct, 2) if change_pct is not None else None,
            volume=volume,
            avg_volume_20d=yf_data.get("avg_volume_20d"),
            market_cap=round(market_cap, 2) if market_cap is not None else None,
            market_cap_tier=market_cap_tier,
            ma5=round(ma5, 2) if ma5 is not None else None,
            ma20=round(ma20, 2) if ma20 is not None else None,
            ma60=round(ma60, 2) if ma60 is not None else None,
            return_20d=round(return_20d, 2) if return_20d is not None else None,
            return_60d=round(return_60d, 2) if return_60d is not None else None,
            rsi_14=round(rsi_14, 2) if rsi_14 is not None else None,
            volatility_pct=round(volatility_pct, 2) if volatility_pct is not None else None,
            high_52w=round(high_52w, 2) if high_52w is not None else None,
            low_52w=round(low_52w, 2) if low_52w is not None else None,
            dividend_yield=round(dividend_yield, 2) if dividend_yield is not None else None,
            pb_ratio=round(pb_ratio, 2) if pb_ratio is not None else None,
            last_trade_date=last_trade_date,
            overnight_macro=overnight_macro,
            institutional_flow=institutional_flow,
            price_history=price_history,
            ohlcv_history=ohlcv_history,
            data_source=" + ".join(sources) if sources else "離線/暫無即時報價",
        )

        raw_metrics = RawFinancialMetrics(
            eps=round(yf_data["eps"], 2) if yf_data.get("eps") is not None else None,
            gross_margin=round(yf_data["gross_margin"], 2)
            if yf_data.get("gross_margin") is not None
            else None,
            pe_ratio=round(pe_ratio, 2) if pe_ratio is not None else None,
            revenue_yoy=round(final_rev_yoy, 2)
            if final_rev_yoy is not None
            else None,
            revenue_qoq=round(yf_data["revenue_qoq"], 2)
            if yf_data.get("revenue_qoq") is not None
            else None,
            monthly_revenue_ym=rev_ym,
            monthly_revenue_yoy=round(m_rev_yoy, 2) if m_rev_yoy is not None else None,
            monthly_revenue_mom=round(m_rev_mom, 2) if m_rev_mom is not None else None,
            cumulative_revenue_yoy=round(cum_rev_yoy, 2) if cum_rev_yoy is not None else None,
            monthly_revenue_note=rev_note,
            eps_period="ETF 不適用企業 EPS" if etf else "近四季累計 (TTM)",
            margin_period="ETF 不適用企業毛利率" if etf else "最新季度財報",
            yoy_label="近一年報酬率 (YoY)" if etf else "營收年增率 (YoY)",
            qoq_label="近一季報酬率 (QoQ)" if etf else "營收季增率 (QoQ)",
            data_sources=sources,
        )

        return quote, raw_metrics

    def _fetch_yfinance_sync(self, sym: str, is_etf: bool) -> dict[str, Any]:
        result: dict[str, Any] = {"ok": False}
        candidates = [(f"{sym}.TW", "TWSE"), (f"{sym}.TWO", "TPEX")]

        for yf_sym, market in candidates:
            try:
                ticker = yf.Ticker(yf_sym)
                hist = ticker.history(period="1y", interval="1d", auto_adjust=False)
                if hist is None or hist.empty:
                    continue

                closes = hist["Close"].dropna()
                if closes.empty:
                    continue

                latest_price = _safe_float(closes.iloc[-1])
                prev_close = (
                    _safe_float(closes.iloc[-2]) if len(closes) >= 2 else latest_price
                )
                change = (
                    (latest_price - prev_close)
                    if (latest_price is not None and prev_close is not None)
                    else None
                )
                change_pct = (
                    (change / prev_close * 100.0)
                    if (change is not None and prev_close and prev_close > 0)
                    else None
                )
                latest_vol: int | None = None
                if "Volume" in hist.columns:
                    # Align volume to the last valid non-NaN Close bar (guards against trailing NaN-close bars)
                    vol_at_close = hist.loc[closes.index[-1], "Volume"]
                    if hasattr(vol_at_close, "iloc"):
                        vol_at_close = vol_at_close.iloc[-1]
                    latest_vol = _safe_int(vol_at_close)
                avg_volume_20d: int | None = None
                if "Volume" in hist.columns:
                    # Align 20D average volume to valid non-NaN Close bars (excludes trailing NaN-close partial/0 bars)
                    valid_vols = hist.loc[closes.index, "Volume"].dropna()
                    valid_vols = valid_vols[valid_vols > 0].tail(20)
                    if not valid_vols.empty:
                        avg_volume_20d = _safe_int(valid_vols.mean())

                ma5 = _safe_float(closes.tail(5).mean()) if len(closes) >= 5 else None
                ma20 = _safe_float(closes.tail(20).mean()) if len(closes) >= 20 else None
                ma60 = _safe_float(closes.tail(60).mean()) if len(closes) >= 60 else None
                return_20d: float | None = None
                return_60d: float | None = None
                if latest_price is not None and len(closes) >= 21:
                    c20 = _safe_float(closes.iloc[-21])
                    if c20 and c20 > 0:
                        return_20d = (latest_price - c20) / c20 * 100.0
                if latest_price is not None and len(closes) >= 61:
                    c60 = _safe_float(closes.iloc[-61])
                    if c60 and c60 > 0:
                        return_60d = (latest_price - c60) / c60 * 100.0

                # 14-day RSI
                rsi_14: float | None = None
                if len(closes) >= 15:
                    deltas = closes.diff().dropna().tail(14)
                    gains = deltas.clip(lower=0.0)
                    losses = (-deltas).clip(lower=0.0)
                    avg_gain = _safe_float(gains.mean())
                    avg_loss = _safe_float(losses.mean())
                    if avg_gain is not None and avg_loss is not None:
                        if avg_loss == 0:
                            rsi_14 = 100.0 if avg_gain > 0 else 50.0
                        else:
                            rs = avg_gain / avg_loss
                            rsi_14 = 100.0 - (100.0 / (1.0 + rs))

                # Annualized volatility over recent 60 trading days (%)
                volatility_pct: float | None = None
                if len(closes) >= 20:
                    rets = closes.pct_change().dropna().tail(60)
                    if len(rets) >= 10:
                        std_val = _safe_float(rets.std())
                        if std_val is not None:
                            volatility_pct = std_val * math.sqrt(252.0) * 100.0

                high_52w = _safe_float(hist["High"].max()) if "High" in hist.columns else None
                low_52w = _safe_float(hist["Low"].min()) if "Low" in hist.columns else None

                # Last 30 trading days for mini chart + last 120 OHLCV bars for Kronos K-line model
                tail_hist = closes.tail(30)
                last_trade_date = closes.index[-1].strftime("%Y-%m-%d")
                price_history = [
                    {"date": idx.strftime("%m/%d"), "close": round(float(val), 2)}
                    for idx, val in tail_hist.items()
                ]
                ohlcv_history: list[dict[str, Any]] = []
                valid_df = hist.loc[closes.index].tail(120)
                has_open = "Open" in valid_df.columns
                has_high = "High" in valid_df.columns
                has_low = "Low" in valid_df.columns
                has_vol = "Volume" in valid_df.columns
                for idx, row in valid_df.iterrows():
                    c_val = _safe_float(row["Close"])
                    if c_val is None or c_val <= 0:
                        continue
                    o_val = (_safe_float(row["Open"]) if has_open else None) or c_val
                    h_val = (_safe_float(row["High"]) if has_high else None) or max(o_val, c_val)
                    l_val = (_safe_float(row["Low"]) if has_low else None) or min(o_val, c_val)
                    v_val = (_safe_float(row["Volume"]) if has_vol else None) or 0.0
                    ohlcv_history.append(
                        {
                            "date": idx.strftime("%Y-%m-%d"),
                            "open": round(o_val, 2),
                            "high": round(max(h_val, o_val, c_val), 2),
                            "low": round(max(0.01, min(l_val, o_val, c_val)), 2),
                            "close": round(c_val, 2),
                            "volume": max(0.0, v_val),
                        }
                    )

                info: dict[str, Any] = {}
                try:
                    info = ticker.info or {}
                except Exception as exc:
                    logger.debug("yfinance info failed for %s: %s", yf_sym, exc)

                market_cap = _safe_float(info.get("marketCap"))
                if market_cap is None:
                    market_cap = _safe_float(info.get("totalAssets"))
                pe_ratio = _safe_float(info.get("trailingPE")) or _safe_float(
                    info.get("forwardPE")
                )
                pb_ratio = _safe_float(info.get("priceToBook"))
                dy_raw = _safe_float(info.get("dividendYield"))
                # yfinance dividendYield can be either 0.025 (2.5%) or already 2.5 depending on version
                dividend_yield = None
                if dy_raw is not None and dy_raw > 0:
                    dividend_yield = dy_raw * 100.0 if dy_raw < 0.25 else dy_raw

                eps: float | None = None
                gross_margin: float | None = None
                rev_yoy: float | None = None
                rev_qoq: float | None = None

                if is_etf:
                    # For ETFs, measure YoY (1-year return) and QoQ (~63 trading days return)
                    if latest_price is not None and len(closes) >= 20:
                        first_price = _safe_float(closes.iloc[0])
                        if first_price and first_price > 0:
                            rev_yoy = (latest_price - first_price) / first_price * 100.0
                        q_idx = max(0, len(closes) - 63)
                        q_price = _safe_float(closes.iloc[q_idx])
                        if q_price and q_price > 0:
                            rev_qoq = (latest_price - q_price) / q_price * 100.0
                else:
                    eps = _safe_float(info.get("trailingEps"))
                    gm_raw = _safe_float(info.get("grossMargins"))
                    # Yahoo Finance returns 0.0 as a placeholder for banks/financials that do not report GAAP Gross Profit
                    if gm_raw is not None and gm_raw != 0.0:
                        gross_margin = gm_raw * 100.0 if abs(gm_raw) <= 1.5 else gm_raw
                    rg_raw = _safe_float(info.get("revenueGrowth"))
                    if rg_raw is not None:
                        rev_yoy = rg_raw * 100.0 if abs(rg_raw) <= 5.0 else rg_raw

                    # Extract quarterly income statement for QoQ, and backup Gross Margin / YoY / EPS
                    try:
                        q_stmt = ticker.quarterly_income_stmt
                        if q_stmt is not None and not q_stmt.empty:
                            rev_row = self._find_stmt_row(
                                q_stmt, ["Total Revenue", "Operating Revenue"]
                            )
                            gp_row = self._find_stmt_row(q_stmt, ["Gross Profit"])
                            eps_row = self._find_stmt_row(
                                q_stmt, ["Diluted EPS", "Basic EPS"]
                            )

                            if rev_row is not None:
                                vals = [
                                    _safe_float(v)
                                    for v in rev_row.values
                                    if _safe_float(v) is not None
                                ]
                                if len(vals) >= 2 and vals[1] and vals[1] != 0:
                                    rev_qoq = (vals[0] - vals[1]) / abs(vals[1]) * 100.0
                                if (
                                    rev_yoy is None
                                    and len(vals) >= 5
                                    and vals[4]
                                    and vals[4] != 0
                                ):
                                    rev_yoy = (vals[0] - vals[4]) / abs(vals[4]) * 100.0

                            if (
                                gross_margin is None
                                and rev_row is not None
                                and gp_row is not None
                            ):
                                r0 = _safe_float(rev_row.iloc[0])
                                g0 = _safe_float(gp_row.iloc[0])
                                if r0 and r0 > 0 and g0 is not None:
                                    gross_margin = (g0 / r0) * 100.0

                            if eps is None and eps_row is not None:
                                eps_vals = [
                                    _safe_float(v)
                                    for v in eps_row.values[:4]
                                    if _safe_float(v) is not None
                                ]
                                if eps_vals:
                                    eps = sum(eps_vals)
                    except Exception as exc:
                        logger.debug(
                            "yfinance quarterly_income_stmt failed for %s: %s",
                            yf_sym,
                            exc,
                        )

                result.update(
                    {
                        "ok": True,
                        "yf_symbol": yf_sym,
                        "market": market,
                        "name": info.get("shortName") or info.get("longName"),
                        "sector": info.get("sector"),
                        "price": latest_price,
                        "previous_close": prev_close,
                        "change": change,
                        "change_percent": change_pct,
                        "volume": latest_vol,
                        "avg_volume_20d": avg_volume_20d,
                        "market_cap": market_cap,
                        "ma5": ma5,
                        "ma20": ma20,
                        "ma60": ma60,
                        "return_20d": return_20d,
                        "return_60d": return_60d,
                        "rsi_14": rsi_14,
                        "volatility_pct": volatility_pct,
                        "high_52w": high_52w,
                        "low_52w": low_52w,
                        "last_trade_date": last_trade_date,
                        "price_history": price_history,
                        "ohlcv_history": ohlcv_history,
                        "_closes_tail": [float(v) for v in closes.tail(65).tolist()],
                        "pe_ratio": pe_ratio,
                        "pb_ratio": pb_ratio,
                        "dividend_yield": dividend_yield,
                        "eps": eps,
                        "gross_margin": gross_margin,
                        "revenue_yoy": rev_yoy,
                        "revenue_qoq": rev_qoq,
                    }
                )
                return result
            except Exception as exc:
                logger.warning("yfinance fetch error for %s: %s", yf_sym, exc)
                continue

        return result

    @staticmethod
    def _find_stmt_row(df: Any, candidates: list[str]) -> Any:
        for name in candidates:
            if name in df.index:
                return df.loc[name]
        return None
