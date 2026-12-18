from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

SentimentLabel = Literal["利多", "利空", "中立"]
DecisionAction = Literal["強力買進", "分批建倉", "觀望", "減碼", "清倉"]
MetricStatus = Literal["偏高", "偏低", "合理", "不適用", "資料缺漏"]
PredictionDirection = Literal["看多", "偏多震盪", "中性盤整", "偏空修正", "看空"]


class WatchlistItem(BaseModel):
    symbol: str
    name: str
    sector: str = ""
    is_etf: bool = False
    added_at: str
    price: float | None = None
    change: float | None = None
    change_percent: float | None = None
    market_cap: float | None = None
    market_cap_tier: str = ""
    decision: DecisionAction | None = None
    composite_score: float | None = None
    sentiment_label: SentimentLabel | None = None
    predicted_return_pct: float | None = None
    predicted_price: float | None = None
    prediction_direction: PredictionDirection | None = None
    last_analyzed_at: str | None = None


class AddWatchlistRequest(BaseModel):
    symbol: str = Field(..., min_length=2, max_length=12, description="台股代號，例如 2330, 0050, 00631L")


class OvernightMacroSnapshot(BaseModel):
    trade_date: str | None = None  # YYYY-MM-DD of latest completed US session
    sp500_change_pct: float | None = None
    sox_change_pct: float | None = None
    tsm_adr_change_pct: float | None = None
    vix_level: float | None = None
    vix_change_pct: float | None = None
    twii_return_20d: float | None = None
    twii_return_60d: float | None = None
    us_10y_yield: float | None = None  # ^TNX (%)
    us_10y_change_bp: float | None = None  # 1D yield change (bps)
    us_10y_20d_change_bp: float | None = None  # 20D yield velocity (bps)
    us_10y_60d_change_bp: float | None = None  # 60D yield velocity (bps)
    us_3m_yield: float | None = None  # ^IRX 13-week T-bill (%)
    us_3m_60d_change_bp: float | None = None  # 60D short-rate velocity (bps)
    usd_twd: float | None = None  # TWD=X spot FX
    usd_twd_change_pct: float | None = None  # 1D % (+ = TWD depreciation)
    usd_twd_20d_change_pct: float | None = None  # 20D % (+ = FINI outflow pressure)
    tw_policy_rate_pct: float | None = None  # Taiwan CBC rediscount rate (%)
    cbc_rate_change_bp: float | None = None  # Active CBC rate hike/cut impulse (bps)
    is_fresh_for_tw: bool = False  # True iff US trade_date >= TW last_trade_date


class InstitutionalFlowSnapshot(BaseModel):
    trade_date: str | None = None  # YYYY-MM-DD of TWSE T86 report
    foreign_net_shares: int | None = None
    trust_net_shares: int | None = None
    dealer_net_shares: int | None = None
    total_net_shares: int | None = None
    net_volume_ratio: float | None = None  # total_net_shares / daily_volume


class QuoteSnapshot(BaseModel):
    symbol: str
    name: str
    sector: str
    is_etf: bool
    market: str = "TWSE"
    price: float | None = None
    previous_close: float | None = None
    change: float | None = None
    change_percent: float | None = None
    volume: int | None = None
    avg_volume_20d: int | None = None
    market_cap: float | None = None
    market_cap_tier: str = ""
    ma5: float | None = None
    ma20: float | None = None
    ma60: float | None = None
    return_20d: float | None = None
    return_60d: float | None = None
    rsi_14: float | None = None
    volatility_pct: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    dividend_yield: float | None = None
    pb_ratio: float | None = None
    currency: str = "TWD"
    last_trade_date: str | None = None
    overnight_macro: OvernightMacroSnapshot | None = None
    institutional_flow: InstitutionalFlowSnapshot | None = None
    price_history: list[dict[str, float | str]] = Field(default_factory=list)
    ohlcv_history: list[dict[str, float | str]] = Field(default_factory=list)
    data_source: str = ""


class RawFinancialMetrics(BaseModel):
    eps: float | None = None
    gross_margin: float | None = None  # percentage, e.g. 53.5
    pe_ratio: float | None = None
    revenue_yoy: float | None = None  # percentage, e.g. 24.3
    revenue_qoq: float | None = None  # percentage, e.g. 8.1
    monthly_revenue_ym: str | None = None  # YYYY-MM from official MOPS t187ap05
    monthly_revenue_yoy: float | None = None  # Official single-month revenue YoY (%)
    monthly_revenue_mom: float | None = None  # Official single-month revenue MoM (%)
    cumulative_revenue_yoy: float | None = None  # Official YTD cumulative revenue YoY (%)
    monthly_revenue_note: str = ""  # Official MOPS revenue change commentary
    eps_period: str = "近四季累計 (TTM)"
    margin_period: str = "最新季度財報"
    yoy_label: str = "營收年增率 (YoY)"
    qoq_label: str = "營收季增率 (QoQ)"
    data_sources: list[str] = Field(default_factory=list)


class MetricAnalysis(BaseModel):
    key: Literal["eps", "gross_margin", "pe_ratio", "revenue_yoy", "revenue_qoq"]
    label: str
    value: float | None = None
    unit: str
    reference_value: float | None = None
    reference_low: float | None = None
    reference_high: float | None = None
    status: MetricStatus
    score: float = Field(..., ge=0.0, le=100.0)
    # Step 3 mandatory strict analysis fields:
    market_reference: str = Field(..., min_length=1, description="市場參考值")
    high_low_meaning: str = Field(..., min_length=1, description="該數值過高或過低代表的意義")
    price_impact: str = Field(..., min_length=1, description="該數據目前的表現對當前股價的潛在影響")


class NewsItem(BaseModel):
    id: str
    symbol: str
    title: str
    summary: str = ""
    source: str
    url: str
    published_at: str
    category: Literal["財經新聞", "法說會與季報", "專家觀點"] = "財經新聞"
    sentiment: SentimentLabel
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    matched_keywords: list[str] = Field(default_factory=list)


class EarningsBrief(BaseModel):
    headline: str
    highlights: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    rank: int
    category: Literal["基本面", "情緒面", "估值與動能"]
    title: str
    detail: str
    impact: Literal["正向", "負向", "中性"]


class DecisionOutput(BaseModel):
    action: DecisionAction
    fundamental_score: float = Field(..., ge=0.0, le=100.0)
    sentiment_score: float = Field(..., ge=0.0, le=100.0)
    fundamental_weight: float = 0.60
    sentiment_weight: float = 0.40
    composite_score: float = Field(..., ge=0.0, le=100.0)
    summary: str
    evidences: list[EvidenceItem] = Field(..., min_length=3, max_length=3)


class PipelineStepLog(BaseModel):
    step: int
    name: str
    status: Literal["completed", "partial", "failed"]
    duration_ms: int
    detail: str


class PredictionFactor(BaseModel):
    name: str
    contribution_pct: float
    signal: Literal["正向", "負向", "中性"]
    detail: str


class HorizonForecast(BaseModel):
    key: Literal["tomorrow", "short_term", "medium_term"]
    label: str
    horizon_days: int
    predicted_price: float | None = None
    predicted_low: float | None = None
    predicted_high: float | None = None
    predicted_return_pct: float
    direction: PredictionDirection
    confidence: float = Field(..., ge=0.0, le=100.0)
    summary: str


class KronosForecastSnapshot(BaseModel):
    model_id: str
    lookback_days: int
    sample_count: int
    pred_1d_return_pct: float
    pred_5d_return_pct: float
    blend_weight_1d: float
    blend_weight_5d: float
    predicted_candles: list[dict[str, float | str]] = Field(default_factory=list)
    summary: str


class StockPrediction(BaseModel):
    horizon_days: int = 30
    current_price: float | None = None
    predicted_price: float | None = None
    predicted_low: float | None = None
    predicted_high: float | None = None
    predicted_return_pct: float
    direction: PredictionDirection
    confidence: float = Field(..., ge=0.0, le=100.0)
    trend_signal: str
    rsi_14: float | None = None
    ma5: float | None = None
    ma20: float | None = None
    ma60: float | None = None
    volatility_pct: float | None = None
    tomorrow: HorizonForecast | None = None
    short_term: HorizonForecast | None = None
    kronos: KronosForecastSnapshot | None = None
    macro_rate_summary: str | None = None
    factors: list[PredictionFactor] = Field(default_factory=list)
    rationale: str
    disclaimer: str = (
        "本預測由本地多因子量化模型（基本面與每月營收動能＋央行利率/DCF多維估值＋均線/相對強度/法人籌碼＋隔夜美股與債匯連動＋專家/法說新聞情緒＋Kronos K線基礎模型）即時運算，"
        "不消耗外部 LLM API Token，僅供研究參考，不構成任何投資買賣建議。"
    )


class QuickTradeAdvice(BaseModel):
    stance: Literal["積極做多", "分批做多", "小額試單", "觀望為主", "減碼／輕空", "偏空做空"]
    direction_type: Literal["long", "neutral", "short"]
    allocation_label: str
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    summary_text: str


class RankedStockPrediction(BaseModel):
    rank: int
    symbol: str
    name: str
    sector: str
    is_etf: bool
    market_cap: float | None = None
    market_cap_billion: float | None = None
    market_cap_tier: str = ""
    price: float | None = None
    change_percent: float | None = None
    predicted_price: float | None = None
    predicted_low: float | None = None
    predicted_high: float | None = None
    predicted_return_pct: float
    tomorrow_return_pct: float | None = None
    tomorrow_price: float | None = None
    short_term_return_pct: float | None = None
    short_term_price: float | None = None
    direction: PredictionDirection
    confidence: float
    action: DecisionAction
    composite_score: float
    fundamental_score: float
    sentiment_score: float
    trend_signal: str
    key_catalyst: str
    quick_advice: QuickTradeAdvice | None = None
    in_watchlist: bool = False
    updated_at: str


class PredictionRankingResponse(BaseModel):
    items: list[RankedStockPrediction]
    min_market_cap_billion: float
    bullish_only: bool
    include_etf: bool
    total_cached_stocks: int
    qualified_count: int
    excluded_small_cap_count: int
    universe_size: int
    universe_scanned_count: int
    generated_at: str
    filter_note: str


class StockAnalysisReport(BaseModel):
    symbol: str
    generated_at: str
    trigger: Literal["manual", "scheduled"] = "manual"
    quote: QuoteSnapshot
    raw_metrics: RawFinancialMetrics
    financial_health: list[MetricAnalysis]
    earnings_brief: EarningsBrief
    news: list[NewsItem]
    sentiment_summary: dict[str, int | float | str]
    decision: DecisionOutput
    prediction: StockPrediction | None = None
    pipeline_steps: list[PipelineStepLog]


class SchedulerStatus(BaseModel):
    running: bool
    interval_seconds: int
    last_run_at: str | None = None
    next_run_at: str | None = None
    total_runs: int = 0
    last_scanned_symbols: list[str] = Field(default_factory=list)
    last_error: str | None = None


class UpdateSchedulerRequest(BaseModel):
    interval_seconds: int = Field(..., ge=60, le=86400)
