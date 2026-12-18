export type SentimentLabel = "利多" | "利空" | "中立";
export type DecisionAction = "強力買進" | "分批建倉" | "觀望" | "減碼" | "清倉";
export type MetricStatus = "偏高" | "偏低" | "合理" | "不適用" | "資料缺漏";
export type PredictionDirection = "看多" | "偏多震盪" | "中性盤整" | "偏空修正" | "看空";

export interface WatchlistItem {
  symbol: string;
  name: string;
  sector: string;
  is_etf: boolean;
  added_at: string;
  price: number | null;
  change: number | null;
  change_percent: number | null;
  market_cap: number | null;
  market_cap_tier: string;
  decision: DecisionAction | null;
  composite_score: number | null;
  sentiment_label: SentimentLabel | null;
  predicted_return_pct: number | null;
  predicted_price: number | null;
  prediction_direction: PredictionDirection | null;
  last_analyzed_at: string | null;
}

export interface QuoteSnapshot {
  symbol: string;
  name: string;
  sector: string;
  is_etf: boolean;
  market: string;
  price: number | null;
  previous_close: number | null;
  change: number | null;
  change_percent: number | null;
  volume: number | null;
  avg_volume_20d: number | null;
  market_cap: number | null;
  market_cap_tier: string;
  ma5: number | null;
  ma20: number | null;
  ma60: number | null;
  rsi_14: number | null;
  volatility_pct: number | null;
  high_52w: number | null;
  low_52w: number | null;
  dividend_yield: number | null;
  pb_ratio: number | null;
  currency: string;
  price_history: { date: string; close: number }[];
  data_source: string;
}

export interface RawFinancialMetrics {
  eps: number | null;
  gross_margin: number | null;
  pe_ratio: number | null;
  revenue_yoy: number | null;
  revenue_qoq: number | null;
  eps_period: string;
  margin_period: string;
  yoy_label: string;
  qoq_label: string;
  data_sources: string[];
}

export interface MetricAnalysis {
  key: "eps" | "gross_margin" | "pe_ratio" | "revenue_yoy" | "revenue_qoq";
  label: string;
  value: number | null;
  unit: string;
  reference_value: number | null;
  reference_low: number | null;
  reference_high: number | null;
  status: MetricStatus;
  score: number;
  market_reference: string;
  high_low_meaning: string;
  price_impact: string;
}

export interface NewsItem {
  id: string;
  symbol: string;
  title: string;
  summary: string;
  source: string;
  url: string;
  published_at: string;
  category: "財經新聞" | "法說會與季報" | "專家觀點";
  sentiment: SentimentLabel;
  sentiment_score: number;
  matched_keywords: string[];
}

export interface EarningsBrief {
  headline: string;
  highlights: string[];
  sources: string[];
}

export interface EvidenceItem {
  rank: number;
  category: "基本面" | "情緒面" | "估值與動能";
  title: string;
  detail: string;
  impact: "正向" | "負向" | "中性";
}

export interface DecisionOutput {
  action: DecisionAction;
  fundamental_score: number;
  sentiment_score: number;
  fundamental_weight: number;
  sentiment_weight: number;
  composite_score: number;
  summary: string;
  evidences: EvidenceItem[];
}

export interface PipelineStepLog {
  step: number;
  name: string;
  status: "completed" | "partial" | "failed";
  duration_ms: number;
  detail: string;
}

export interface SentimentSummary {
  total: number;
  bullish_count: number;
  bearish_count: number;
  neutral_count: number;
  average_polarity: number;
  score_0_100: number;
  overall_label: SentimentLabel;
}

export interface PredictionFactor {
  name: string;
  contribution_pct: number;
  signal: "正向" | "負向" | "中性";
  detail: string;
}

export interface HorizonForecast {
  key: "tomorrow" | "short_term" | "medium_term";
  label: string;
  horizon_days: number;
  predicted_price: number | null;
  predicted_low: number | null;
  predicted_high: number | null;
  predicted_return_pct: number;
  direction: PredictionDirection;
  confidence: number;
  summary: string;
}

export interface KronosPredictedCandle {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface KronosForecastSnapshot {
  model_id: string;
  lookback_days: number;
  sample_count: number;
  pred_1d_return_pct: number;
  pred_5d_return_pct: number;
  blend_weight_1d: number;
  blend_weight_5d: number;
  predicted_candles: KronosPredictedCandle[];
  summary: string;
}

export interface StockPrediction {
  horizon_days: number;
  current_price: number | null;
  predicted_price: number | null;
  predicted_low: number | null;
  predicted_high: number | null;
  predicted_return_pct: number;
  direction: PredictionDirection;
  confidence: number;
  trend_signal: string;
  rsi_14: number | null;
  ma5: number | null;
  ma20: number | null;
  ma60: number | null;
  volatility_pct: number | null;
  tomorrow?: HorizonForecast | null;
  short_term?: HorizonForecast | null;
  kronos?: KronosForecastSnapshot | null;
  macro_rate_summary?: string | null;
  factors: PredictionFactor[];
  rationale: string;
  disclaimer: string;
}

export interface QuickTradeAdvice {
  stance: "積極做多" | "分批做多" | "小額試單" | "觀望為主" | "減碼／輕空" | "偏空做空";
  direction_type: "long" | "neutral" | "short";
  allocation_label: string;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  summary_text: string;
}

export interface RankedStockPrediction {
  rank: number;
  symbol: string;
  name: string;
  sector: string;
  is_etf: boolean;
  market_cap: number | null;
  market_cap_billion: number | null;
  market_cap_tier: string;
  price: number | null;
  change_percent: number | null;
  predicted_price: number | null;
  predicted_low: number | null;
  predicted_high: number | null;
  predicted_return_pct: number;
  tomorrow_return_pct?: number | null;
  tomorrow_price?: number | null;
  short_term_return_pct?: number | null;
  short_term_price?: number | null;
  direction: PredictionDirection;
  confidence: number;
  action: DecisionAction;
  composite_score: number;
  fundamental_score: number;
  sentiment_score: number;
  trend_signal: string;
  key_catalyst: string;
  quick_advice?: QuickTradeAdvice | null;
  in_watchlist: boolean;
  updated_at: string;
}

export interface PredictionRankingResponse {
  items: RankedStockPrediction[];
  min_market_cap_billion: number;
  bullish_only: boolean;
  include_etf: boolean;
  total_cached_stocks: number;
  qualified_count: number;
  excluded_small_cap_count: number;
  universe_size: number;
  universe_scanned_count: number;
  generated_at: string;
  filter_note: string;
}

export interface StockAnalysisReport {
  symbol: string;
  generated_at: string;
  trigger: "manual" | "scheduled";
  quote: QuoteSnapshot;
  raw_metrics: RawFinancialMetrics;
  financial_health: MetricAnalysis[];
  earnings_brief: EarningsBrief;
  news: NewsItem[];
  sentiment_summary: SentimentSummary;
  decision: DecisionOutput;
  prediction: StockPrediction | null;
  pipeline_steps: PipelineStepLog[];
}

export interface SchedulerStatus {
  running: boolean;
  interval_seconds: number;
  last_run_at: string | null;
  next_run_at: string | null;
  total_runs: number;
  last_scanned_symbols: string[];
  last_error: string | null;
}
