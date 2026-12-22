from __future__ import annotations

import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TW_MONITOR_DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = DATA_DIR / "monitor.db"

DEFAULT_WATCHLIST: list[str] = ["2330", "2454", "3008", "0050", "00631L"]

# Default background monitoring interval in seconds (15 minutes for 24h continuous polling)
DEFAULT_POLL_INTERVAL_SECONDS: int = int(os.environ.get("TW_MONITOR_POLL_INTERVAL", "900"))
MIN_POLL_INTERVAL_SECONDS: int = 60
MAX_POLL_INTERVAL_SECONDS: int = 86400

# Weights mandated by Step 4
FUNDAMENTAL_WEIGHT: float = 0.60
SENTIMENT_WEIGHT: float = 0.40

# Central Bank Monetary Policy Baseline (updated for 2026-12-17 Q4 CBC +0.125% hike & Dec 2026 FOMC +25bp)
# Overridable via environment variables for 24H container deployments without code edits.
CBC_POLICY_RATE_PCT: float = float(os.environ.get("TW_MONITOR_CBC_RATE_PCT", "2.125"))
CBC_LAST_RATE_CHANGE_BP: float = float(os.environ.get("TW_MONITOR_CBC_CHANGE_BP", "12.5"))
CBC_LAST_DECISION_DATE: str = os.environ.get("TW_MONITOR_CBC_DECISION_DATE", "2026-12-17")
FED_FUNDS_UPPER_PCT: float = float(os.environ.get("TW_MONITOR_FED_UPPER_PCT", "4.25"))


def compute_decayed_cbc_change_bp(
    decision_date: str | date | None,
    change_bp: float,
    as_of: str | date | None = None,
    decay_days: int = 45,
) -> float:
    """Linearly decay a CBC policy-rate decision impulse (bps) to 0 over `decay_days` calendar days."""
    if isinstance(change_bp, bool) or not isinstance(change_bp, (int, float)) or not math.isfinite(change_bp):
        return 0.0
    if not decision_date or decay_days <= 0:
        return 0.0

    def _to_date(val: str | date) -> date | None:
        if isinstance(val, datetime):
            return val.date()
        if isinstance(val, date):
            return val
        try:
            return date.fromisoformat(str(val).strip()[:10])
        except ValueError:
            return None

    dec_dt = _to_date(decision_date)
    if dec_dt is None:
        return 0.0
    as_of_dt = _to_date(as_of) if as_of is not None else None
    if as_of_dt is None:
        as_of_dt = datetime.now(timezone(timedelta(hours=8))).date()

    days_since = (as_of_dt - dec_dt).days
    if 0 <= days_since <= decay_days:
        return round(float(change_bp) * max(0.0, 1.0 - days_since / float(decay_days)), 2)
    return 0.0

# Large-cap blue-chip screening threshold (default NT$100B = 1,000 億元 to exclude small/junk stocks)
DEFAULT_MIN_MARKET_CAP_BILLION: float = 100.0

# Curated Taiwan Large-Cap Blue-Chip Universe (台灣50核心大型權值股，排除小型與低流動性標的)
LARGE_CAP_UNIVERSE: list[str] = [
    "2330",  # 台積電
    "2317",  # 鴻海
    "2454",  # 聯發科
    "2308",  # 台達電
    "2382",  # 廣達
    "2881",  # 富邦金
    "2882",  # 國泰金
    "2891",  # 中信金
    "2412",  # 中華電
    "3711",  # 日月光投控
    "2303",  # 聯電
    "3008",  # 大立光
    "2357",  # 華碩
    "3231",  # 緯創
    "2345",  # 智邦
    "2379",  # 瑞昱
    "3034",  # 聯詠
    "2886",  # 兆豐金
    "2884",  # 玉山金
    "1216",  # 統一
]

# Known Taiwan stock / ETF metadata and 5-year historical / sector reference benchmarks
KNOWN_TICKERS: dict[str, dict[str, Any]] = {
    "2330": {
        "name": "台積電",
        "en_name": "TSMC",
        "sector": "半導體晶圓代工",
        "is_etf": False,
        "fallback_market_cap_billion": 26000.0,
        "benchmarks": {
            "eps": {"ref": 32.5, "low": 22.0, "high": 45.0, "label": "近五年年化平均 EPS 32.5 元（晶圓代工龍頭基準）"},
            "gross_margin": {"ref": 53.0, "low": 50.0, "high": 56.0, "label": "公司長期目標區間 53% 以上（近五年均值 53.0%）"},
            "pe_ratio": {"ref": 19.5, "low": 15.0, "high": 25.0, "label": "台積電近五年歷史本益比中位數 19.5 倍（區間 15~25 倍）"},
            "revenue_yoy": {"ref": 15.0, "low": 5.0, "high": 25.0, "label": "先進製程成長期市場預期年增率 15.0%"},
            "revenue_qoq": {"ref": 5.0, "low": -2.0, "high": 12.0, "label": "晶圓代工季度營收季增基準 5.0%"},
        },
    },
    "2317": {
        "name": "鴻海",
        "en_name": "Hon Hai Precision",
        "sector": "AI 伺服器與電子代工",
        "is_etf": False,
        "fallback_market_cap_billion": 2500.0,
        "benchmarks": {
            "eps": {"ref": 10.5, "low": 8.0, "high": 15.0, "label": "近五年平均 EPS 10.5 元（AI 伺服器轉型基準）"},
            "gross_margin": {"ref": 6.2, "low": 5.5, "high": 7.5, "label": "大型 EMS 代工長期毛利率基準 6.2%"},
            "pe_ratio": {"ref": 13.5, "low": 10.0, "high": 18.0, "label": "鴻海歷史與 AI 伺服器重估本益比區間 10~18 倍"},
            "revenue_yoy": {"ref": 10.0, "low": 0.0, "high": 22.0, "label": "AI 機櫃出貨帶動之營收年增基準 10.0%"},
            "revenue_qoq": {"ref": 4.0, "low": -8.0, "high": 15.0, "label": "消費電子與伺服器拉貨季度成長基準 4.0%"},
        },
    },
    "2454": {
        "name": "聯發科",
        "en_name": "MediaTek",
        "sector": "IC 設計",
        "is_etf": False,
        "fallback_market_cap_billion": 2100.0,
        "benchmarks": {
            "eps": {"ref": 58.0, "low": 40.0, "high": 75.0, "label": "近五年平均 EPS 58.0 元（旗艦晶片週期基準）"},
            "gross_margin": {"ref": 47.5, "low": 45.0, "high": 50.0, "label": "聯發科長期法說目標區間 46%~49%（均值 47.5%）"},
            "pe_ratio": {"ref": 18.0, "low": 13.0, "high": 24.0, "label": "台灣一線 IC 設計近五年歷史本益比 18.0 倍"},
            "revenue_yoy": {"ref": 12.0, "low": 0.0, "high": 22.0, "label": "IC 設計產業景氣基準年增率 12.0%"},
            "revenue_qoq": {"ref": 4.0, "low": -5.0, "high": 10.0, "label": "手機與 AI SoC 季度營收季增基準 4.0%"},
        },
    },
    "2308": {
        "name": "台達電",
        "en_name": "Delta Electronics",
        "sector": "電源管理與 AI 散熱",
        "is_etf": False,
        "fallback_market_cap_billion": 1050.0,
        "benchmarks": {
            "eps": {"ref": 13.5, "low": 10.0, "high": 18.0, "label": "電源與 AI 液冷龍頭近五年參考 EPS 13.5 元"},
            "gross_margin": {"ref": 31.0, "low": 28.0, "high": 35.0, "label": "台達電高毛利電源與自動化業務毛利率基準 31.0%"},
            "pe_ratio": {"ref": 24.0, "low": 18.0, "high": 30.0, "label": "台達電近五年歷史本益比區間 18~30 倍"},
            "revenue_yoy": {"ref": 12.0, "low": 2.0, "high": 22.0, "label": "資料中心電源與能源基礎設施年增基準 12.0%"},
            "revenue_qoq": {"ref": 3.5, "low": -4.0, "high": 10.0, "label": "季度營收成長參考值 3.5%"},
        },
    },
    "2382": {
        "name": "廣達",
        "en_name": "Quanta Computer",
        "sector": "AI 伺服器代工",
        "is_etf": False,
        "fallback_market_cap_billion": 1000.0,
        "benchmarks": {
            "eps": {"ref": 12.0, "low": 8.0, "high": 17.0, "label": "AI 伺服器主要代工廠參考 EPS 12.0 元"},
            "gross_margin": {"ref": 7.8, "low": 6.5, "high": 9.2, "label": "雲端伺服器與筆電代工毛利率基準 7.8%"},
            "pe_ratio": {"ref": 18.0, "low": 13.0, "high": 24.0, "label": "AI 伺服器族群本益比中位數 18.0 倍"},
            "revenue_yoy": {"ref": 15.0, "low": 0.0, "high": 35.0, "label": "CSP 資料中心資本支出週期年增基準 15.0%"},
            "revenue_qoq": {"ref": 5.0, "low": -6.0, "high": 15.0, "label": "伺服器季度拉貨季增基準 5.0%"},
        },
    },
    "2881": {
        "name": "富邦金",
        "en_name": "Fubon Financial",
        "sector": "金融保險",
        "is_etf": False,
        "fallback_market_cap_billion": 1200.0,
        "benchmarks": {
            "eps": {"ref": 7.5, "low": 4.5, "high": 11.0, "label": "台灣金控獲利王近五年平均 EPS 7.5 元"},
            "gross_margin": {"ref": 35.0, "low": 20.0, "high": 50.0, "label": "金融控股業營運利差參考基準 35.0%"},
            "pe_ratio": {"ref": 11.5, "low": 8.5, "high": 14.5, "label": "台灣大型金控近五年歷史本益比區間 8.5~14.5 倍"},
            "revenue_yoy": {"ref": 10.0, "low": -5.0, "high": 25.0, "label": "金融業年度淨收益成長基準 10.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -10.0, "high": 15.0, "label": "金控季度營收變化基準 2.0%"},
        },
    },
    "2882": {
        "name": "國泰金",
        "en_name": "Cathay Financial",
        "sector": "金融保險",
        "is_etf": False,
        "fallback_market_cap_billion": 950.0,
        "benchmarks": {
            "eps": {"ref": 5.5, "low": 3.0, "high": 8.5, "label": "大型壽險金控近五年平均 EPS 5.5 元"},
            "gross_margin": {"ref": 32.0, "low": 18.0, "high": 48.0, "label": "金融業利差與承保收益參考基準 32.0%"},
            "pe_ratio": {"ref": 11.5, "low": 8.5, "high": 15.0, "label": "大型壽險金控歷史本益比區間 8.5~15 倍"},
            "revenue_yoy": {"ref": 8.0, "low": -5.0, "high": 22.0, "label": "金控年度收益成長基準 8.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -10.0, "high": 14.0, "label": "金控季度收益基準 2.0%"},
        },
    },
    "2891": {
        "name": "中信金",
        "en_name": "CTBC Financial",
        "sector": "金融保險",
        "is_etf": False,
        "fallback_market_cap_billion": 780.0,
        "benchmarks": {
            "eps": {"ref": 3.0, "low": 2.2, "high": 4.0, "label": "銀行型金控龍頭參考 EPS 3.0 元"},
            "gross_margin": {"ref": 35.0, "low": 22.0, "high": 50.0, "label": "銀行與財富管理淨收益參考基準 35.0%"},
            "pe_ratio": {"ref": 11.5, "low": 9.0, "high": 14.0, "label": "大型銀行金控本益比區間 9~14 倍"},
            "revenue_yoy": {"ref": 8.0, "low": 0.0, "high": 18.0, "label": "銀行手續費與利息淨收益年增基準 8.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -5.0, "high": 10.0, "label": "銀行金控季度成長基準 2.0%"},
        },
    },
    "2412": {
        "name": "中華電",
        "en_name": "Chunghwa Telecom",
        "sector": "電信通訊",
        "is_etf": False,
        "fallback_market_cap_billion": 980.0,
        "benchmarks": {
            "eps": {"ref": 4.7, "low": 4.3, "high": 5.2, "label": "電信龍頭近五年穩定 EPS 基準 4.7 元"},
            "gross_margin": {"ref": 36.5, "low": 34.0, "high": 39.0, "label": "電信服務穩定毛利率基準 36.5%"},
            "pe_ratio": {"ref": 25.0, "low": 22.0, "high": 28.0, "label": "高股息防禦型電信龍頭歷史本益比 25.0 倍"},
            "revenue_yoy": {"ref": 3.0, "low": 0.0, "high": 6.0, "label": "成熟電信與資通訊業務年增基準 3.0%"},
            "revenue_qoq": {"ref": 1.0, "low": -3.0, "high": 5.0, "label": "電信季度營收基準 1.0%"},
        },
    },
    "3711": {
        "name": "日月光投控",
        "en_name": "ASE Technology",
        "sector": "半導體封測",
        "is_etf": False,
        "fallback_market_cap_billion": 720.0,
        "benchmarks": {
            "eps": {"ref": 9.0, "low": 6.5, "high": 13.0, "label": "全球封測龍頭近五年平均 EPS 9.0 元"},
            "gross_margin": {"ref": 16.5, "low": 14.5, "high": 20.0, "label": "先進封裝與傳統封測混合毛利率基準 16.5%"},
            "pe_ratio": {"ref": 16.0, "low": 12.0, "high": 21.0, "label": "半導體封測龍頭歷史本益比區間 12~21 倍"},
            "revenue_yoy": {"ref": 10.0, "low": -2.0, "high": 20.0, "label": "CoWoS 先進封測外溢年增基準 10.0%"},
            "revenue_qoq": {"ref": 3.5, "low": -5.0, "high": 10.0, "label": "封測季度營收基準 3.5%"},
        },
    },
    "2303": {
        "name": "聯電",
        "en_name": "UMC",
        "sector": "半導體晶圓代工",
        "is_etf": False,
        "fallback_market_cap_billion": 600.0,
        "benchmarks": {
            "eps": {"ref": 4.2, "low": 3.0, "high": 6.0, "label": "成熟製程晶圓代工參考 EPS 4.2 元"},
            "gross_margin": {"ref": 33.0, "low": 28.0, "high": 40.0, "label": "成熟製程晶圓代工毛利率基準 33.0%"},
            "pe_ratio": {"ref": 12.5, "low": 9.5, "high": 16.0, "label": "成熟製程代工歷史本益比中位數 12.5 倍"},
            "revenue_yoy": {"ref": 5.0, "low": -5.0, "high": 15.0, "label": "成熟製程景氣循環年增基準 5.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -5.0, "high": 8.0, "label": "晶圓代工季度營收基準 2.0%"},
        },
    },
    "3008": {
        "name": "大立光",
        "en_name": "Largan Precision",
        "sector": "光學鏡頭",
        "is_etf": False,
        "fallback_market_cap_billion": 340.0,
        "benchmarks": {
            "eps": {"ref": 155.0, "low": 120.0, "high": 200.0, "label": "近五年平均 EPS 155.0 元（高階光學龍頭基準）"},
            "gross_margin": {"ref": 52.0, "low": 47.0, "high": 60.0, "label": "高階鏡頭近五年歷史毛利率中位數 52.0%"},
            "pe_ratio": {"ref": 16.5, "low": 12.0, "high": 22.0, "label": "大立光近五年本益比中位數 16.5 倍（區間 12~22 倍）"},
            "revenue_yoy": {"ref": 8.0, "low": -5.0, "high": 18.0, "label": "高階手機光學升級循環年增基準 8.0%"},
            "revenue_qoq": {"ref": 3.0, "low": -8.0, "high": 15.0, "label": "光學廠拉貨淡旺季均值季增 3.0%"},
        },
    },
    "2357": {
        "name": "華碩",
        "en_name": "ASUSTeK",
        "sector": "AI PC 與主機板",
        "is_etf": False,
        "fallback_market_cap_billion": 440.0,
        "benchmarks": {
            "eps": {"ref": 35.0, "low": 22.0, "high": 50.0, "label": "一線品牌與 AI PC 廠參考 EPS 35.0 元"},
            "gross_margin": {"ref": 16.0, "low": 13.5, "high": 19.0, "label": "品牌主機板與電競筆電毛利率基準 16.0%"},
            "pe_ratio": {"ref": 14.5, "low": 11.0, "high": 19.0, "label": "PC 品牌龍頭歷史本益比區間 11~19 倍"},
            "revenue_yoy": {"ref": 10.0, "low": -2.0, "high": 22.0, "label": "AI PC 與伺服器業務年增基準 10.0%"},
            "revenue_qoq": {"ref": 3.0, "low": -6.0, "high": 12.0, "label": "品牌出貨季度變化基準 3.0%"},
        },
    },
    "3231": {
        "name": "緯創",
        "en_name": "Wistron",
        "sector": "AI 伺服器",
        "is_etf": False,
        "fallback_market_cap_billion": 320.0,
        "benchmarks": {
            "eps": {"ref": 5.5, "low": 3.8, "high": 8.0, "label": "AI 伺服器基板核心供應商參考 EPS 5.5 元"},
            "gross_margin": {"ref": 8.0, "low": 6.8, "high": 9.5, "label": "AI 伺服器轉型後毛利率基準 8.0%"},
            "pe_ratio": {"ref": 17.0, "low": 12.0, "high": 23.0, "label": "AI 伺服器代工族群本益比區間 12~23 倍"},
            "revenue_yoy": {"ref": 12.0, "low": 0.0, "high": 28.0, "label": "AI GPU 伺服器拉貨年增基準 12.0%"},
            "revenue_qoq": {"ref": 4.0, "low": -6.0, "high": 14.0, "label": "伺服器季度拉貨基準 4.0%"},
        },
    },
    "2345": {
        "name": "智邦",
        "en_name": "Accton Technology",
        "sector": "高階網通交換器",
        "is_etf": False,
        "fallback_market_cap_billion": 380.0,
        "benchmarks": {
            "eps": {"ref": 19.0, "low": 14.0, "high": 26.0, "label": "資料中心白牌交換器龍頭參考 EPS 19.0 元"},
            "gross_margin": {"ref": 21.5, "low": 19.0, "high": 24.5, "label": "高階 400G/800G 交換器毛利率基準 21.5%"},
            "pe_ratio": {"ref": 24.0, "low": 18.0, "high": 32.0, "label": "AI 網通龍頭歷史本益比區間 18~32 倍"},
            "revenue_yoy": {"ref": 16.0, "low": 5.0, "high": 30.0, "label": "AI 資料中心高速交換器年增基準 16.0%"},
            "revenue_qoq": {"ref": 5.0, "low": -4.0, "high": 14.0, "label": "高階網通季度成長基準 5.0%"},
        },
    },
    "2379": {
        "name": "瑞昱",
        "en_name": "Realtek",
        "sector": "網通 IC 設計",
        "is_etf": False,
        "fallback_market_cap_billion": 260.0,
        "benchmarks": {
            "eps": {"ref": 26.0, "low": 18.0, "high": 35.0, "label": "網通晶片龍頭參考 EPS 26.0 元"},
            "gross_margin": {"ref": 48.0, "low": 44.0, "high": 52.0, "label": "網通 IC 設計毛利率基準 48.0%"},
            "pe_ratio": {"ref": 17.5, "low": 13.0, "high": 22.0, "label": "網通 IC 設計歷史本益比區間 13~22 倍"},
            "revenue_yoy": {"ref": 10.0, "low": 0.0, "high": 20.0, "label": "Wi-Fi 7 與車用乙太網路升級年增基準 10.0%"},
            "revenue_qoq": {"ref": 3.0, "low": -5.0, "high": 10.0, "label": "IC 設計季度成長基準 3.0%"},
        },
    },
    "3034": {
        "name": "聯詠",
        "en_name": "Novatek",
        "sector": "驅動 IC 設計",
        "is_etf": False,
        "fallback_market_cap_billion": 310.0,
        "benchmarks": {
            "eps": {"ref": 36.0, "low": 26.0, "high": 48.0, "label": "面板驅動與 OLED IC 龍頭參考 EPS 36.0 元"},
            "gross_margin": {"ref": 41.0, "low": 38.0, "high": 45.0, "label": "顯示晶片毛利率中位數 41.0%"},
            "pe_ratio": {"ref": 14.0, "low": 10.5, "high": 18.0, "label": "驅動 IC 龍頭歷史本益比區間 10.5~18 倍"},
            "revenue_yoy": {"ref": 8.0, "low": -4.0, "high": 18.0, "label": "OLED 滲透率提升年增基準 8.0%"},
            "revenue_qoq": {"ref": 2.5, "low": -6.0, "high": 10.0, "label": "驅動 IC 季度拉貨基準 2.5%"},
        },
    },
    "2886": {
        "name": "兆豐金",
        "en_name": "Mega Financial",
        "sector": "官股金融",
        "is_etf": False,
        "fallback_market_cap_billion": 580.0,
        "benchmarks": {
            "eps": {"ref": 2.3, "low": 1.8, "high": 2.9, "label": "官股外匯銀行龍頭參考 EPS 2.3 元"},
            "gross_margin": {"ref": 34.0, "low": 22.0, "high": 48.0, "label": "官股銀行淨利差與手續費參考基準 34.0%"},
            "pe_ratio": {"ref": 16.0, "low": 13.0, "high": 19.0, "label": "防禦型官股金控歷史本益比區間 13~19 倍"},
            "revenue_yoy": {"ref": 6.0, "low": 0.0, "high": 14.0, "label": "官股金控年收益成長基準 6.0%"},
            "revenue_qoq": {"ref": 1.5, "low": -5.0, "high": 8.0, "label": "官股金控季度成長基準 1.5%"},
        },
    },
    "2884": {
        "name": "玉山金",
        "en_name": "E.SUN Financial",
        "sector": "金融保險",
        "is_etf": False,
        "fallback_market_cap_billion": 440.0,
        "benchmarks": {
            "eps": {"ref": 1.6, "low": 1.2, "high": 2.1, "label": "民營消金與財管金控參考 EPS 1.6 元"},
            "gross_margin": {"ref": 34.0, "low": 22.0, "high": 48.0, "label": "消金銀行收益參考基準 34.0%"},
            "pe_ratio": {"ref": 16.5, "low": 13.5, "high": 20.0, "label": "玉山金歷史本益比區間 13.5~20 倍"},
            "revenue_yoy": {"ref": 8.0, "low": 0.0, "high": 16.0, "label": "財管與信用卡業務年增基準 8.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -5.0, "high": 9.0, "label": "銀行金控季度成長基準 2.0%"},
        },
    },
    "1216": {
        "name": "統一",
        "en_name": "Uni-President",
        "sector": "食品與零售通路",
        "is_etf": False,
        "fallback_market_cap_billion": 460.0,
        "benchmarks": {
            "eps": {"ref": 3.6, "low": 3.0, "high": 4.4, "label": "食品與超商通路龍頭參考 EPS 3.6 元"},
            "gross_margin": {"ref": 32.5, "low": 30.0, "high": 35.0, "label": "食品與通路綜合毛利率基準 32.5%"},
            "pe_ratio": {"ref": 21.5, "low": 18.0, "high": 25.0, "label": "消費防禦龍頭歷史本益比區間 18~25 倍"},
            "revenue_yoy": {"ref": 6.0, "low": 1.0, "high": 12.0, "label": "內需消費與通路擴張年增基準 6.0%"},
            "revenue_qoq": {"ref": 2.0, "low": -4.0, "high": 8.0, "label": "消費通路季度營收基準 2.0%"},
        },
    },
    "0050": {
        "name": "元大台灣50",
        "en_name": "Yuanta Taiwan Top 50 ETF",
        "sector": "市值型 ETF",
        "is_etf": True,
        "fallback_market_cap_billion": 450.0,
        "benchmarks": {
            "eps": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "ETF 無單一企業 EPS（改以台灣50成分股獲利與股息殖利率評估）"},
            "gross_margin": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "ETF 無單一企業毛利率（改以追蹤大盤報酬與折溢價評估）"},
            "pe_ratio": {"ref": 16.8, "low": 13.0, "high": 21.0, "label": "台灣加權/台灣50指數近十年歷史本益比均值 16.8 倍"},
            "revenue_yoy": {"ref": 10.0, "low": 0.0, "high": 20.0, "label": "台灣50指數長期年化含息報酬基準 10.0%（以近一年股價報酬 YoY 衡量）"},
            "revenue_qoq": {"ref": 2.5, "low": -5.0, "high": 8.0, "label": "大盤季度報酬基準 2.5%（以近一季股價報酬 QoQ 衡量）"},
        },
    },
    "00631L": {
        "name": "元大台灣50正2",
        "en_name": "Yuanta Daily Taiwan 50 Bull 2X ETF",
        "sector": "槓桿型 ETF (2X)",
        "is_etf": True,
        "fallback_market_cap_billion": 45.0,
        "benchmarks": {
            "eps": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "槓桿型 ETF 無企業 EPS（以台灣50期貨每日兩倍槓桿報酬與波動耗損評估）"},
            "gross_margin": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "槓桿型 ETF 無企業毛利率（需關注年化波動率與正逆價差）"},
            "pe_ratio": {"ref": 16.8, "low": 13.0, "high": 21.0, "label": "對應標的台灣50指數歷史本益比中位數 16.8 倍（槓桿商品對估值擴張敏感度為 2 倍）"},
            "revenue_yoy": {"ref": 18.0, "low": -10.0, "high": 35.0, "label": "2 倍槓桿 ETF 年度動能參考基準 18.0%（以近一年報酬 YoY 衡量）"},
            "revenue_qoq": {"ref": 5.0, "low": -10.0, "high": 15.0, "label": "2 倍槓桿 ETF 季度動能參考基準 5.0%（以近一季報酬 QoQ 衡量）"},
        },
    },
}

DEFAULT_EQUITY_BENCHMARKS: dict[str, dict[str, Any]] = {
    "eps": {"ref": 5.0, "low": 2.0, "high": 12.0, "label": "台股上市櫃企業中位數參考 EPS 5.0 元"},
    "gross_margin": {"ref": 28.0, "low": 18.0, "high": 42.0, "label": "台股科技與製造業綜合參考毛利率 28.0%"},
    "pe_ratio": {"ref": 16.5, "low": 12.0, "high": 22.0, "label": "台股大盤長期歷史本益比均值 16.5 倍"},
    "revenue_yoy": {"ref": 8.0, "low": 0.0, "high": 18.0, "label": "台股上市企業年營收成長參考值 8.0%"},
    "revenue_qoq": {"ref": 3.0, "low": -5.0, "high": 10.0, "label": "台股上市企業季營收成長參考值 3.0%"},
}

DEFAULT_ETF_BENCHMARKS: dict[str, dict[str, Any]] = {
    "eps": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "ETF 無單一企業 EPS（改以成分股估值與殖利率評估）"},
    "gross_margin": {"ref": 0.0, "low": 0.0, "high": 0.0, "label": "ETF 無單一企業毛利率（改以追蹤報酬與波動風險評估）"},
    "pe_ratio": {"ref": 16.5, "low": 12.5, "high": 21.0, "label": "台股大盤歷史本益比中位數 16.5 倍"},
    "revenue_yoy": {"ref": 9.0, "low": -2.0, "high": 18.0, "label": "台股 ETF 年度報酬參考基準 9.0%"},
    "revenue_qoq": {"ref": 2.5, "low": -5.0, "high": 8.0, "label": "台股 ETF 季度報酬參考基準 2.5%"},
}


def is_etf_symbol(symbol: str) -> bool:
    s = symbol.strip().upper()
    if s in KNOWN_TICKERS:
        return bool(KNOWN_TICKERS[s]["is_etf"])
    return s.startswith("00")


def get_benchmarks_for_symbol(symbol: str) -> dict[str, dict[str, Any]]:
    s = symbol.strip().upper()
    if s in KNOWN_TICKERS:
        return KNOWN_TICKERS[s]["benchmarks"]
    if is_etf_symbol(s):
        return DEFAULT_ETF_BENCHMARKS
    return DEFAULT_EQUITY_BENCHMARKS


def get_fallback_market_cap(symbol: str) -> float | None:
    """Return fallback market cap (in TWD) ONLY for curated known large-cap/ETF tickers."""
    s = symbol.strip().upper()
    info = KNOWN_TICKERS.get(s)
    if info and info.get("fallback_market_cap_billion"):
        return float(info["fallback_market_cap_billion"]) * 1_000_000_000.0
    return None


def classify_market_cap_tier(market_cap: float | None, is_etf: bool = False) -> str:
    if is_etf:
        return "指數型 ETF"
    if market_cap is None or market_cap <= 0:
        return "市值待確認"
    if market_cap >= 1_000_000_000_000.0:
        return "超大型權值股 (≥1兆)"
    if market_cap >= 100_000_000_000.0:
        return "大型藍籌股 (≥1000億)"
    if market_cap >= 50_000_000_000.0:
        return "中大型股 (500~1000億)"
    return "中小型股 (<500億)"
