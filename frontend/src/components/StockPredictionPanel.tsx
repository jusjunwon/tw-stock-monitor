import { useState } from "react";
import { Activity, AlertTriangle, BarChart3, Clock, Cpu, Landmark, Sparkles, TrendingDown, TrendingUp } from "lucide-react";
import type { HorizonForecast, PredictionDirection, StockPrediction } from "../types";

interface Props {
  symbol: string;
  name: string;
  prediction: StockPrediction;
}

type HorizonKey = "tomorrow" | "short_term" | "medium_term";

function directionBadgeStyle(dir: PredictionDirection): { bg: string; color: string; border: string } {
  switch (dir) {
    case "看多":
      return { bg: "rgba(239, 68, 68, 0.22)", color: "#f87171", border: "1px solid #ef4444" };
    case "偏多震盪":
      return { bg: "rgba(249, 115, 22, 0.2)", color: "#fb923c", border: "1px solid #f97316" };
    case "中性盤整":
      return { bg: "rgba(245, 158, 11, 0.18)", color: "#fbbf24", border: "1px solid #f59e0b" };
    case "偏空修正":
      return { bg: "rgba(34, 197, 94, 0.18)", color: "#4ade80", border: "1px solid #22c55e" };
    case "看空":
      return { bg: "rgba(16, 185, 129, 0.24)", color: "#34d399", border: "1px solid #10b981" };
  }
}

function retColorClass(ret: number): string {
  if (ret > 0) return "text-up";
  if (ret < 0) return "text-down";
  return "text-neutral";
}

export function StockPredictionPanel({ symbol, name, prediction }: Props) {
  const [activeKey, setActiveKey] = useState<HorizonKey>("tomorrow");

  const mediumHorizon: HorizonForecast = {
    key: "medium_term",
    label: `中期預測（未來 ${prediction.horizon_days} 交易日）`,
    horizon_days: prediction.horizon_days,
    predicted_price: prediction.predicted_price,
    predicted_low: prediction.predicted_low,
    predicted_high: prediction.predicted_high,
    predicted_return_pct: prediction.predicted_return_pct,
    direction: prediction.direction,
    confidence: prediction.confidence,
    summary: prediction.rationale,
  };

  const horizons: HorizonForecast[] = [
    ...(prediction.tomorrow ? [prediction.tomorrow] : []),
    ...(prediction.short_term ? [prediction.short_term] : []),
    mediumHorizon,
  ];

  const active = horizons.find((h) => h.key === activeKey) ?? mediumHorizon;

  const isPositive = active.predicted_return_pct > 0;
  const isNegative = active.predicted_return_pct < 0;
  const retClass = retColorClass(active.predicted_return_pct);
  const dirStyle = directionBadgeStyle(active.direction);

  // Compute visual marker positions along [minPrice, maxPrice]
  let rangeMarkers: {
    minVal: number;
    maxVal: number;
    lowPct: number;
    highPct: number;
    currentPct: number;
    targetPct: number;
  } | null = null;

  if (
    prediction.current_price !== null &&
    active.predicted_price !== null &&
    active.predicted_low !== null &&
    active.predicted_high !== null
  ) {
    const minVal = Math.min(active.predicted_low, prediction.current_price);
    const maxVal = Math.max(active.predicted_high, prediction.current_price);
    const span = Math.max(maxVal - minVal, 0.01);
    rangeMarkers = {
      minVal,
      maxVal,
      lowPct: ((active.predicted_low - minVal) / span) * 100,
      highPct: ((active.predicted_high - minVal) / span) * 100,
      currentPct: ((prediction.current_price - minVal) / span) * 100,
      targetPct: ((active.predicted_price - minVal) / span) * 100,
    };
  }

  return (
    <section className="panel prediction-panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Sparkles size={16} color="#f87171" />
          個股多週期股價預測：明日 / 近期 / 30日（{symbol} {name}）
        </h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="badge badge-accent">
            {prediction.kronos ? "多因子＋Kronos K線AI" : "0 Token 多因子量化預測"}
          </span>
          <span
            className="badge"
            style={{
              background: dirStyle.bg,
              color: dirStyle.color,
              border: dirStyle.border,
              fontWeight: 700,
            }}
          >
            {active.direction}
          </span>
        </div>
      </div>

      {/* Multi-Horizon Summary Strip (明日 / 近期 5D / 中期 30D) */}
      <div className="horizon-strip" role="tablist" aria-label="預測週期切換">
        {horizons.map((h) => {
          const isActive = h.key === active.key;
          const hDirStyle = directionBadgeStyle(h.direction);
          return (
            <button
              key={h.key}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`horizon-card ${isActive ? "active" : ""}`}
              onClick={() => setActiveKey(h.key)}
            >
              <div className="horizon-card-top">
                <span className="horizon-card-label">
                  <Clock size={12} aria-hidden="true" />
                  {h.label}
                </span>
                <span
                  className="badge"
                  style={{
                    background: hDirStyle.bg,
                    color: hDirStyle.color,
                    border: hDirStyle.border,
                    fontSize: 10,
                    padding: "2px 6px",
                  }}
                >
                  {h.direction}
                </span>
              </div>
              <div className="horizon-card-metrics">
                <strong className={`horizon-card-ret ${retColorClass(h.predicted_return_pct)}`}>
                  {h.predicted_return_pct > 0 ? "+" : ""}
                  {h.predicted_return_pct.toFixed(2)}%
                </strong>
                <span className="horizon-card-price">
                  目標 {h.predicted_price !== null ? `${h.predicted_price.toFixed(1)} 元` : "N/A"}
                </span>
              </div>
              {h.predicted_low !== null && h.predicted_high !== null && (
                <div className="horizon-card-range">
                  區間 {h.predicted_low.toFixed(1)} ~ {h.predicted_high.toFixed(1)} · 信心 {h.confidence.toFixed(0)}%
                </div>
              )}
            </button>
          );
        })}
      </div>

      <div className="prediction-grid">
        {/* Left Hero Forecast Card */}
        <div className="prediction-hero">
          <div className="prediction-return-row">
            <div>
              <div className="prediction-kicker">
                {active.label} — 預估漲跌幅
              </div>
              <div className={`prediction-return-value ${retClass}`}>
                {isPositive ? (
                  <TrendingUp size={26} />
                ) : isNegative ? (
                  <TrendingDown size={26} />
                ) : (
                  <Activity size={26} />
                )}
                <span>
                  {active.predicted_return_pct > 0 ? "+" : ""}
                  {active.predicted_return_pct.toFixed(2)}%
                </span>
              </div>
            </div>

            <div style={{ textAlign: "right" }}>
              <div className="prediction-kicker">預估目標價</div>
              <div className="prediction-target-price">
                {active.predicted_price !== null
                  ? `${active.predicted_price.toFixed(2)} 元`
                  : "N/A"}
              </div>
              {prediction.current_price !== null && (
                <div style={{ fontSize: 11, color: "#94a3b8" }}>
                  現價 {prediction.current_price.toFixed(2)} 元
                </div>
              )}
            </div>
          </div>

          {rangeMarkers &&
            active.predicted_low !== null &&
            active.predicted_high !== null &&
            prediction.current_price !== null &&
            active.predicted_price !== null && (
              <div className="price-range-box">
                <div className="price-range-labels">
                  <span>保守下緣 {active.predicted_low.toFixed(1)}</span>
                  <span>目標中樞 {active.predicted_price.toFixed(1)}</span>
                  <span>樂觀上緣 {active.predicted_high.toFixed(1)}</span>
                </div>
                <div className="price-range-track">
                  <div
                    className="price-range-band"
                    style={{
                      left: `${rangeMarkers.lowPct}%`,
                      width: `${Math.max(4, rangeMarkers.highPct - rangeMarkers.lowPct)}%`,
                    }}
                    title={`預測區間 ${active.predicted_low.toFixed(1)} ~ ${active.predicted_high.toFixed(1)}`}
                  />
                  <div
                    className="price-range-fill"
                    style={{
                      left: `${Math.min(rangeMarkers.currentPct, rangeMarkers.targetPct)}%`,
                      width: `${Math.max(
                        3,
                        Math.abs(rangeMarkers.targetPct - rangeMarkers.currentPct)
                      )}%`,
                      background: isPositive
                        ? "linear-gradient(90deg, #f97316, #ef4444)"
                        : "linear-gradient(90deg, #22c55e, #10b981)",
                    }}
                  />
                  <span
                    className="price-range-dot current"
                    style={{ left: `${rangeMarkers.currentPct}%` }}
                    title={`現價 ${prediction.current_price.toFixed(2)}`}
                  />
                  <span
                    className="price-range-dot target"
                    style={{ left: `${rangeMarkers.targetPct}%` }}
                    title={`目標價 ${active.predicted_price.toFixed(2)}`}
                  />
                </div>
                <div className="price-range-legend">
                  <span>▬ 淡藍段：預測區間</span>
                  <span>● 白點：現價</span>
                  <span>● 亮點：預測目標價</span>
                </div>
              </div>
            )}

          <div className="confidence-row">
            <div className="score-bar-label">
              <span>{active.horizon_days === 1 ? "明日" : active.horizon_days === 5 ? "近期 5 日" : "30 日"}模型預測信心度</span>
              <strong>{active.confidence.toFixed(1)}%</strong>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${Math.min(100, Math.max(0, active.confidence))}%`,
                  background: "linear-gradient(90deg, #38bdf8, #818cf8)",
                }}
              />
            </div>
          </div>

          <div className="tech-mini-grid">
            <div className="tech-mini-cell">
              <span>MA5</span>
              <strong>{prediction.ma5 !== null ? prediction.ma5.toFixed(1) : "--"}</strong>
            </div>
            <div className="tech-mini-cell">
              <span>MA20 (月線)</span>
              <strong>{prediction.ma20 !== null ? prediction.ma20.toFixed(1) : "--"}</strong>
            </div>
            <div className="tech-mini-cell">
              <span>MA60 (季線)</span>
              <strong>{prediction.ma60 !== null ? prediction.ma60.toFixed(1) : "--"}</strong>
            </div>
            <div className="tech-mini-cell">
              <span>RSI (14)</span>
              <strong>{prediction.rsi_14 !== null ? prediction.rsi_14.toFixed(1) : "--"}</strong>
            </div>
            <div className="tech-mini-cell">
              <span>年化波動率</span>
              <strong>
                {prediction.volatility_pct !== null ? `${prediction.volatility_pct.toFixed(1)}%` : "--"}
              </strong>
            </div>
          </div>

          <p className="prediction-rationale">{active.summary}</p>

          {prediction.macro_rate_summary && (
            <div className="macro-rate-box">
              <Landmark size={14} color="#f59e0b" style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
              <span>{prediction.macro_rate_summary}</span>
            </div>
          )}

          {prediction.kronos && prediction.kronos.predicted_candles.length > 0 && (
            <div className="kronos-box">
              <div className="kronos-box-header">
                <span className="kronos-box-title">
                  <Cpu size={14} color="#a78bfa" aria-hidden="true" />
                  Kronos 金融 K 線基礎模型軌跡（{prediction.kronos.model_id.split("/").pop()}）
                </span>
                <span className="kronos-box-meta">
                  回看 {prediction.kronos.lookback_days} 日K · 權重 1D {(prediction.kronos.blend_weight_1d * 100).toFixed(0)}% / 5D {(prediction.kronos.blend_weight_5d * 100).toFixed(0)}%
                </span>
              </div>
              <div className="kronos-candles-grid">
                {prediction.kronos.predicted_candles.slice(0, 5).map((candle) => {
                  const isUp = candle.close >= candle.open;
                  return (
                    <div key={candle.date} className={`kronos-candle-cell ${isUp ? "up" : "down"}`}>
                      <div className="kronos-candle-date">{candle.date.slice(5)}</div>
                      <div className={`kronos-candle-close ${isUp ? "text-up" : "text-down"}`}>
                        {candle.close.toFixed(1)}
                      </div>
                      <div className="kronos-candle-hl">
                        <span>H {candle.high.toFixed(1)}</span>
                        <span>L {candle.low.toFixed(1)}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Right Factor Attribution */}
        <div className="prediction-factors-col">
          <div className="factors-heading">
            <BarChart3 size={15} color="#38bdf8" />
            <span>
              {prediction.factors.length >= 5
                ? "五因子預測漲跌幅拆解（含 Kronos AI）"
                : "四因子預測漲跌幅拆解"}
            </span>
          </div>

          <div className="factors-list">
            {prediction.factors.map((f) => {
              const cls = retColorClass(f.contribution_pct);
              const barWidth = Math.min(100, (Math.abs(f.contribution_pct) / 9.0) * 100);
              return (
                <div key={f.name} className="factor-card">
                  <div className="factor-head">
                    <span className="factor-name">{f.name}</span>
                    <span className={`factor-contrib ${cls}`}>
                      {f.contribution_pct > 0 ? "+" : ""}
                      {f.contribution_pct.toFixed(2)}%
                    </span>
                  </div>
                  <div className="progress-track" style={{ height: 5, margin: "6px 0" }}>
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.max(4, barWidth)}%`,
                        background:
                          f.contribution_pct > 0
                            ? "#ef4444"
                            : f.contribution_pct < 0
                            ? "#22c55e"
                            : "#64748b",
                      }}
                    />
                  </div>
                  <p className="factor-detail">{f.detail}</p>
                </div>
              );
            })}
          </div>

          <div className="prediction-disclaimer">
            <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{prediction.disclaimer}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
