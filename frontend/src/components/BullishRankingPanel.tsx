import { useMemo } from "react";
import {
  Check,
  Eye,
  Filter,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  TrendingUp,
  Trophy,
} from "lucide-react";
import type { DecisionAction, PredictionRankingResponse, RankedStockPrediction } from "../types";

interface Props {
  ranking: PredictionRankingResponse | null;
  loading: boolean;
  scanning: boolean;
  addingSymbols: ReadonlySet<string>;
  error: string | null;
  minCapBillion: number;
  bullishOnly: boolean;
  includeEtf: boolean;
  onChangeMinCap: (capBillion: number) => void;
  onToggleBullishOnly: (val: boolean) => void;
  onToggleIncludeEtf: (val: boolean) => void;
  onResetFilters: () => void;
  onScanLargeCaps: () => void;
  onInspectStock: (symbol: string) => void;
  onAddWatchlist: (symbol: string) => Promise<void>;
}

const CAP_THRESHOLDS = [
  { label: "≥ 500 億（中大型以上）", value: 50 },
  { label: "≥ 1,000 億（大型藍籌・推薦）", value: 100 },
  { label: "≥ 3,000 億（重量級龍頭）", value: 300 },
  { label: "≥ 1 兆元（超大型權值股）", value: 1000 },
];

function formatMarketCapZh(capBillion: number | null): string {
  if (capBillion === null) return "N/A";
  if (capBillion >= 1000) {
    return `${(capBillion / 1000).toFixed(2)} 兆`;
  }
  return `${Math.round(capBillion * 10).toLocaleString("zh-TW")} 億`;
}

function decisionClass(action: DecisionAction): string {
  switch (action) {
    case "強力買進":
    case "分批建倉":
      return "badge badge-up";
    case "減碼":
    case "清倉":
      return "badge badge-down";
    default:
      return "badge badge-amber";
  }
}

function rankMedalClass(rank: number): string {
  if (rank === 1) return "rank-badge rank-gold";
  if (rank === 2) return "rank-badge rank-silver";
  if (rank === 3) return "rank-badge rank-bronze";
  return "rank-badge";
}

function advicePillClass(dirType: "long" | "neutral" | "short"): string {
  if (dirType === "long") return "rk-advice-pill advice-long";
  if (dirType === "short") return "rk-advice-pill advice-short";
  return "rk-advice-pill advice-neutral";
}

export function BullishRankingPanel({
  ranking,
  loading,
  scanning,
  addingSymbols,
  error,
  minCapBillion,
  bullishOnly,
  includeEtf,
  onChangeMinCap,
  onToggleBullishOnly,
  onToggleIncludeEtf,
  onResetFilters,
  onScanLargeCaps,
  onInspectStock,
  onAddWatchlist,
}: Props) {
  const items: RankedStockPrediction[] = ranking?.items ?? [];
  const topPick = items.length > 0 ? items[0] : null;

  const maxAbsReturn = useMemo(
    () => Math.max(10, ...items.map((it) => Math.abs(it.predicted_return_pct))),
    [items]
  );

  const hasRestrictiveFilters = bullishOnly || minCapBillion > 50 || !includeEtf;

  return (
    <section className="panel ranking-panel">
      <div className="panel-header" style={{ flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 className="panel-title" style={{ fontSize: 17 }}>
            <Trophy size={18} color="#fbbf24" aria-hidden="true" />
            大型藍籌看好股・未來 30 日預估漲幅排行榜
          </h2>
          <p className="ranking-subtitle">
            嚴選台灣大型權值與龍頭企業，自動排除小型股與低流動性投機標的，依多因子量化模型預估漲幅由高至低排序
          </p>
        </div>

        <button
          type="button"
          className="btn btn-accent-solid"
          onClick={onScanLargeCaps}
          disabled={scanning}
          aria-busy={scanning}
        >
          <RefreshCw size={15} className={scanning ? "spin" : ""} aria-hidden="true" />
          <span>
            {scanning
              ? "正在掃描 20 檔大型權值股..."
              : `一鍵掃描 ${ranking?.universe_size ?? 20} 檔大型權值股`}
          </span>
        </button>
      </div>

      {/* Filter Bar */}
      <div className="ranking-filters">
        <div className="filter-group">
          <Filter size={14} color="#38bdf8" aria-hidden="true" />
          <label htmlFor="min-cap-select" className="filter-label">
            市值門檻（排除小型股）：
          </label>
          <select
            id="min-cap-select"
            className="select-input"
            value={minCapBillion}
            disabled={loading || scanning}
            onChange={(e) => onChangeMinCap(Number(e.target.value))}
          >
            {CAP_THRESHOLDS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <label className="filter-checkbox">
          <input
            type="checkbox"
            checked={bullishOnly}
            disabled={loading || scanning}
            onChange={(e) => onToggleBullishOnly(e.target.checked)}
          />
          <span>僅顯示看好股（看多／偏多）</span>
        </label>

        <label className="filter-checkbox">
          <input
            type="checkbox"
            checked={includeEtf}
            disabled={loading || scanning}
            onChange={(e) => onToggleIncludeEtf(e.target.checked)}
          />
          <span>包含大型 ETF</span>
        </label>
      </div>

      {/* KPI Strip */}
      <div className="ranking-kpi-grid">
        <div className="ranking-kpi-card">
          <span className="kpi-label">大型權值股池掃描進度</span>
          <strong className="kpi-value">
            {ranking ? `${ranking.universe_scanned_count} / ${ranking.universe_size} 檔` : "--"}
          </strong>
        </div>
        <div className="ranking-kpi-card">
          <span className="kpi-label">{bullishOnly ? "上榜看好大型股" : "符合門檻大型股"}</span>
          <strong className="kpi-value text-up">
            {ranking ? `${ranking.qualified_count} 檔` : "--"}
          </strong>
        </div>
        <div className="ranking-kpi-card">
          <span className="kpi-label">預估漲幅冠軍</span>
          <strong className="kpi-value text-up">
            {topPick
              ? `${topPick.symbol} ${topPick.name} (${topPick.predicted_return_pct > 0 ? "+" : ""}${topPick.predicted_return_pct.toFixed(2)}%)`
              : "尚無上榜標的"}
          </strong>
        </div>
        <div className="ranking-kpi-card">
          <span className="kpi-label">已自動過濾小型／未達標股</span>
          <strong className="kpi-value" style={{ color: "#38bdf8" }}>
            {ranking ? `${ranking.excluded_small_cap_count} 檔` : "--"}
          </strong>
        </div>
      </div>

      {ranking?.filter_note && (
        <div className="filter-note-bar">
          <ShieldCheck size={14} color="#38bdf8" style={{ flexShrink: 0 }} aria-hidden="true" />
          <span>{ranking.filter_note}</span>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      {(loading || scanning) && items.length > 0 && (
        <div className="inline-loading-bar" role="status">
          <Loader2 size={14} className="spin" aria-hidden="true" />
          <span>{scanning ? "正在重新掃描大型權值股池..." : "更新排行資料中..."}</span>
        </div>
      )}

      {(loading || scanning) && items.length === 0 && (
        <div className="skeleton-stack" aria-busy="true" aria-label="載入大型看好股排行中">
          <div className="loading-state" style={{ padding: "18px 16px 6px" }}>
            <Loader2 size={24} className="spin" color="#38bdf8" aria-hidden="true" />
            <div style={{ fontSize: 13 }}>
              {scanning
                ? "正在抓取台灣 20 檔大型權值股即時財報、技術均線與新聞並運算 30 日股價預測（純本地 0 Token 運算）..."
                : "載入大型看好股漲幅排行榜中..."}
            </div>
          </div>
          {[1, 2, 3, 4, 5].map((idx) => (
            <div key={idx} className="skeleton-card">
              <div className="skeleton-row">
                <div className="skeleton-line" style={{ width: "36%", height: 18 }} />
                <div className="skeleton-line" style={{ width: "22%", height: 18 }} />
                <div className="skeleton-line" style={{ width: "20%", height: 18 }} />
              </div>
              <div className="skeleton-line" style={{ width: "70%", height: 12 }} />
            </div>
          ))}
        </div>
      )}

      {!loading && !scanning && items.length === 0 && (
        <div className="empty-ranking-box">
          <TrendingUp size={30} color="#38bdf8" aria-hidden="true" />
          <div style={{ fontWeight: 700, fontSize: 15 }}>
            尚未掃描足夠的大型權值股，或目前篩選條件下無符合標的
          </div>
          <p style={{ margin: 0, fontSize: 13, color: "#94a3b8", maxWidth: 520, lineHeight: 1.6 }}>
            點擊下方按鈕立即掃描 20 檔台灣大型權值藍籌股（台積電、鴻海、聯發科、台達電、廣達、富邦金等），系統會自動計算每檔 30 日預測漲幅並排出看好股排行榜。
          </p>
          <div className="empty-ranking-actions">
            <button
              type="button"
              className="btn btn-accent-solid"
              onClick={onScanLargeCaps}
              disabled={scanning}
            >
              <RefreshCw size={15} aria-hidden="true" />
              <span>立即掃描 20 檔大型權值股</span>
            </button>
            {hasRestrictiveFilters && (ranking?.total_cached_stocks ?? 0) > 0 && (
              <button type="button" className="btn" onClick={onResetFilters}>
                <RotateCcw size={15} aria-hidden="true" />
                <span>放寬篩選條件</span>
              </button>
            )}
          </div>
        </div>
      )}

      {items.length > 0 && (
        <>
          {/* Desktop / Tablet Data Table */}
          <div className="ranking-table-wrap ranking-desktop-only">
            <table className="ranking-table">
              <thead>
                <tr>
                  <th style={{ width: 46 }}>排名</th>
                  <th>大型權值標的</th>
                  <th>市值規模</th>
                  <th>現價 / 日漲跌</th>
                  <th style={{ minWidth: 146 }}>預估漲幅 (30日/近期/明日)</th>
                  <th>目標價與區間</th>
                  <th>信心度 / 建議</th>
                  <th className="rk-col-advice">快速總結建議（倉位／進出場）</th>
                  <th className="rk-col-actions">操作</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => {
                  const isPos = item.predicted_return_pct > 0;
                  const isNeg = item.predicted_return_pct < 0;
                  const retCls = isPos ? "text-up" : isNeg ? "text-down" : "text-neutral";
                  const dayPct = item.change_percent;
                  const dayCls =
                    dayPct === null
                      ? "text-neutral"
                      : dayPct > 0
                      ? "text-up"
                      : dayPct < 0
                      ? "text-down"
                      : "text-neutral";
                  const barPct = Math.min(
                    100,
                    (Math.abs(item.predicted_return_pct) / maxAbsReturn) * 100
                  );
                  const isAdding = addingSymbols.has(item.symbol);

                  return (
                    <tr
                      key={item.symbol}
                      className="ranking-row"
                      onClick={() => onInspectStock(item.symbol)}
                    >
                      <td>
                        <span className={rankMedalClass(item.rank)}>#{item.rank}</span>
                      </td>
                      <td>
                        <div className="rk-stock-name">
                          <span className="wl-symbol">{item.symbol}</span>
                          <strong>{item.name}</strong>
                        </div>
                        <div className="rk-stock-sub">{item.sector}</div>
                      </td>
                      <td>
                        <div style={{ fontWeight: 700, fontSize: 13 }}>
                          {formatMarketCapZh(item.market_cap_billion)}
                        </div>
                        <span className="cap-tier-pill">{item.market_cap_tier}</span>
                      </td>
                      <td>
                        <div style={{ fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>
                          {item.price !== null ? item.price.toFixed(2) : "--"}
                        </div>
                        {dayPct !== null && (
                          <div className={dayCls} style={{ fontSize: 12 }}>
                            {dayPct > 0 ? "+" : ""}
                            {dayPct.toFixed(2)}%
                          </div>
                        )}
                      </td>
                      <td>
                        <div className={`rk-upside-val ${retCls}`}>
                          {item.predicted_return_pct > 0 ? "+" : ""}
                          {item.predicted_return_pct.toFixed(2)}%
                          <span className="rk-dir-tag">{item.direction}</span>
                        </div>
                        <div className="progress-track" style={{ height: 6, marginTop: 4 }}>
                          <div
                            className="progress-fill"
                            style={{
                              width: `${Math.max(8, barPct)}%`,
                              background: isPos
                                ? "linear-gradient(90deg, #f97316, #ef4444)"
                                : "linear-gradient(90deg, #22c55e, #10b981)",
                            }}
                          />
                        </div>
                        {(item.tomorrow_return_pct != null || item.short_term_return_pct != null) && (
                          <div className="rk-sub-horizons">
                            {item.tomorrow_return_pct != null && (
                              <span>
                                明日{" "}
                                <strong
                                  className={
                                    item.tomorrow_return_pct > 0
                                      ? "text-up"
                                      : item.tomorrow_return_pct < 0
                                      ? "text-down"
                                      : "text-neutral"
                                  }
                                >
                                  {item.tomorrow_return_pct > 0 ? "+" : ""}
                                  {item.tomorrow_return_pct.toFixed(2)}%
                                </strong>
                              </span>
                            )}
                            {item.short_term_return_pct != null && (
                              <span>
                                近5日{" "}
                                <strong
                                  className={
                                    item.short_term_return_pct > 0
                                      ? "text-up"
                                      : item.short_term_return_pct < 0
                                      ? "text-down"
                                      : "text-neutral"
                                  }
                                >
                                  {item.short_term_return_pct > 0 ? "+" : ""}
                                  {item.short_term_return_pct.toFixed(2)}%
                                </strong>
                              </span>
                            )}
                          </div>
                        )}
                      </td>
                      <td>
                        <div style={{ fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>
                          {item.predicted_price !== null
                            ? `${item.predicted_price.toFixed(1)} 元`
                            : "--"}
                        </div>
                        {item.predicted_low !== null && item.predicted_high !== null && (
                          <div style={{ fontSize: 11, color: "#94a3b8" }}>
                            {item.predicted_low.toFixed(0)} ~ {item.predicted_high.toFixed(0)}
                          </div>
                        )}
                      </td>
                      <td>
                        <div style={{ marginBottom: 4 }}>
                          <span className={decisionClass(item.action)}>{item.action}</span>
                        </div>
                        <div style={{ fontSize: 11, color: "#94a3b8" }}>
                          信心 {item.confidence.toFixed(0)}% · 綜合 {item.composite_score.toFixed(0)} 分
                        </div>
                      </td>
                      <td className="rk-col-advice">
                        {item.quick_advice ? (
                          <div
                            className="rk-advice-cell"
                            title={`${item.quick_advice.summary_text}\n關鍵催化：${item.key_catalyst}`}
                          >
                            <div className="rk-advice-top">
                              <span className={advicePillClass(item.quick_advice.direction_type)}>
                                {item.quick_advice.stance}
                              </span>
                              <span className="rk-advice-alloc">
                                {item.quick_advice.allocation_label}
                              </span>
                            </div>
                            <div className="rk-advice-levels">
                              {item.quick_advice.stop_loss_price !== null && (
                                <span>停損 {item.quick_advice.stop_loss_price.toFixed(1)}</span>
                              )}
                              {item.quick_advice.stop_loss_price !== null &&
                                item.quick_advice.take_profit_price !== null && <span> · </span>}
                              {item.quick_advice.take_profit_price !== null && (
                                <span>目標 {item.quick_advice.take_profit_price.toFixed(1)}</span>
                              )}
                            </div>
                          </div>
                        ) : (
                          <>
                            <div className="rk-catalyst" title={item.key_catalyst}>
                              {item.key_catalyst}
                            </div>
                            <div className="rk-trend" title={item.trend_signal}>
                              {item.trend_signal}
                            </div>
                          </>
                        )}
                      </td>
                      <td className="rk-col-actions">
                        <div
                          style={{ display: "inline-flex", gap: 6, alignItems: "center" }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onInspectStock(item.symbol)}
                            title="查看完整四步驟報告與預測拆解"
                          >
                            <Eye size={14} aria-hidden="true" />
                            <span>詳情</span>
                          </button>
                          {item.in_watchlist ? (
                            <span className="badge badge-neutral" style={{ alignSelf: "center" }}>
                              <Check size={12} aria-hidden="true" /> 已監控
                            </span>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-sm btn-primary"
                              disabled={isAdding}
                              aria-busy={isAdding}
                              onClick={() => void onAddWatchlist(item.symbol)}
                              title="加入左側 24 小時監控清單"
                            >
                              {isAdding ? (
                                <Loader2 size={14} className="spin" aria-hidden="true" />
                              ) : (
                                <Plus size={14} aria-hidden="true" />
                              )}
                              <span>{isAdding ? "加入中" : "追蹤"}</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Mobile Card List (< 768px) */}
          <div className="ranking-mobile-list">
            {items.map((item) => {
              const isPos = item.predicted_return_pct > 0;
              const isNeg = item.predicted_return_pct < 0;
              const retCls = isPos ? "text-up" : isNeg ? "text-down" : "text-neutral";
              const dayPct = item.change_percent;
              const dayCls =
                dayPct === null
                  ? "text-neutral"
                  : dayPct > 0
                  ? "text-up"
                  : dayPct < 0
                  ? "text-down"
                  : "text-neutral";
              const barPct = Math.min(
                100,
                (Math.abs(item.predicted_return_pct) / maxAbsReturn) * 100
              );
              const isAdding = addingSymbols.has(item.symbol);

              return (
                <article
                  key={item.symbol}
                  className="ranking-mobile-card"
                  onClick={() => onInspectStock(item.symbol)}
                >
                  <div className="rmc-header">
                    <div className="rmc-title-group">
                      <span className={rankMedalClass(item.rank)}>#{item.rank}</span>
                      <div>
                        <div className="rk-stock-name">
                          <span className="wl-symbol">{item.symbol}</span>
                          <strong>{item.name}</strong>
                        </div>
                        <div className="rk-stock-sub">
                          {item.sector} · {formatMarketCapZh(item.market_cap_billion)}
                        </div>
                      </div>
                    </div>
                    <span className={decisionClass(item.action)}>{item.action}</span>
                  </div>

                  <div className="rmc-metrics-grid">
                    <div className="rmc-metric-cell">
                      <span className="rmc-label">現價 / 日漲跌</span>
                      <strong className="rmc-val">
                        {item.price !== null ? item.price.toFixed(2) : "--"}
                      </strong>
                      {dayPct !== null && (
                        <span className={dayCls} style={{ fontSize: 12 }}>
                          {dayPct > 0 ? "+" : ""}
                          {dayPct.toFixed(2)}%
                        </span>
                      )}
                    </div>
                    <div className="rmc-metric-cell">
                      <span className="rmc-label">預估 30 日漲幅</span>
                      <strong className={`rmc-val ${retCls}`}>
                        {item.predicted_return_pct > 0 ? "+" : ""}
                        {item.predicted_return_pct.toFixed(2)}%
                      </strong>
                      <span className="rk-dir-tag" style={{ width: "fit-content" }}>
                        {item.direction}
                      </span>
                    </div>
                    <div className="rmc-metric-cell">
                      <span className="rmc-label">目標價 / 信心</span>
                      <strong className="rmc-val">
                        {item.predicted_price !== null ? `${item.predicted_price.toFixed(1)}` : "--"}
                      </strong>
                      <span style={{ fontSize: 11, color: "#94a3b8" }}>
                        信心 {item.confidence.toFixed(0)}%
                      </span>
                    </div>
                  </div>

                  <div className="progress-track" style={{ height: 6 }}>
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.max(8, barPct)}%`,
                        background: isPos
                          ? "linear-gradient(90deg, #f97316, #ef4444)"
                          : "linear-gradient(90deg, #22c55e, #10b981)",
                      }}
                    />
                  </div>

                  {(item.tomorrow_return_pct != null || item.short_term_return_pct != null) && (
                    <div className="rmc-sub-horizons">
                      {item.tomorrow_return_pct != null && (
                        <span className="rmc-horizon-pill">
                          明日預測{" "}
                          <strong
                            className={
                              item.tomorrow_return_pct > 0
                                ? "text-up"
                                : item.tomorrow_return_pct < 0
                                ? "text-down"
                                : "text-neutral"
                            }
                          >
                            {item.tomorrow_return_pct > 0 ? "+" : ""}
                            {item.tomorrow_return_pct.toFixed(2)}%
                          </strong>
                          {item.tomorrow_price != null && ` (${item.tomorrow_price.toFixed(1)})`}
                        </span>
                      )}
                      {item.short_term_return_pct != null && (
                        <span className="rmc-horizon-pill">
                          近期5日{" "}
                          <strong
                            className={
                              item.short_term_return_pct > 0
                                ? "text-up"
                                : item.short_term_return_pct < 0
                                ? "text-down"
                                : "text-neutral"
                            }
                          >
                            {item.short_term_return_pct > 0 ? "+" : ""}
                            {item.short_term_return_pct.toFixed(2)}%
                          </strong>
                          {item.short_term_price != null && ` (${item.short_term_price.toFixed(1)})`}
                        </span>
                      )}
                    </div>
                  )}

                  {item.quick_advice && (
                    <div className={`rmc-advice-box advice-box-${item.quick_advice.direction_type}`}>
                      <div className="rmc-advice-head">
                        <span className={advicePillClass(item.quick_advice.direction_type)}>
                          {item.quick_advice.stance}
                        </span>
                        <strong className="rmc-advice-alloc">
                          {item.quick_advice.allocation_label}
                        </strong>
                      </div>
                      <div className="rmc-advice-levels">
                        {item.quick_advice.stop_loss_price !== null && (
                          <span>參考停損：{item.quick_advice.stop_loss_price.toFixed(1)} 元</span>
                        )}
                        {item.quick_advice.take_profit_price !== null && (
                          <span>目標價：{item.quick_advice.take_profit_price.toFixed(1)} 元</span>
                        )}
                      </div>
                    </div>
                  )}

                  <div className="rmc-catalyst">{item.key_catalyst}</div>

                  <div
                    className="rmc-actions"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ flex: 1 }}
                      onClick={() => onInspectStock(item.symbol)}
                    >
                      <Eye size={14} aria-hidden="true" />
                      <span>查看深度報告</span>
                    </button>
                    {item.in_watchlist ? (
                      <span className="badge badge-neutral" style={{ padding: "8px 12px" }}>
                        <Check size={13} aria-hidden="true" /> 已監控
                      </span>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={isAdding}
                        aria-busy={isAdding}
                        onClick={() => void onAddWatchlist(item.symbol)}
                      >
                        {isAdding ? (
                          <Loader2 size={14} className="spin" aria-hidden="true" />
                        ) : (
                          <Plus size={14} aria-hidden="true" />
                        )}
                        <span>{isAdding ? "加入中" : "追蹤"}</span>
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}
