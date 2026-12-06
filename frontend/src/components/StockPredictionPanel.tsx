import { Activity, AlertTriangle, BarChart3, Sparkles, TrendingDown, TrendingUp } from "lucide-react";
import type { PredictionDirection, StockPrediction } from "../types";

interface Props {
  symbol: string;
  name: string;
  prediction: StockPrediction;
}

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

export function StockPredictionPanel({ symbol, name, prediction }: Props) {
  const isPositive = prediction.predicted_return_pct > 0;
  const isNegative = prediction.predicted_return_pct < 0;
  const retClass = isPositive ? "text-up" : isNegative ? "text-down" : "text-neutral";
  const dirStyle = directionBadgeStyle(prediction.direction);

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
    prediction.predicted_price !== null &&
    prediction.predicted_low !== null &&
    prediction.predicted_high !== null
  ) {
    const minVal = Math.min(prediction.predicted_low, prediction.current_price);
    const maxVal = Math.max(prediction.predicted_high, prediction.current_price);
    const span = Math.max(maxVal - minVal, 0.01);
    rangeMarkers = {
      minVal,
      maxVal,
      lowPct: ((prediction.predicted_low - minVal) / span) * 100,
      highPct: ((prediction.predicted_high - minVal) / span) * 100,
      currentPct: ((prediction.current_price - minVal) / span) * 100,
      targetPct: ((prediction.predicted_price - minVal) / span) * 100,
    };
  }

  return (
    <section className="panel prediction-panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Sparkles size={16} color="#f87171" />
          個股未來 {prediction.horizon_days} 個交易日股價預測（{symbol} {name}）
        </h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="badge badge-accent">0 Token 多因子量化預測</span>
          <span
            className="badge"
            style={{
              background: dirStyle.bg,
              color: dirStyle.color,
              border: dirStyle.border,
              fontWeight: 700,
            }}
          >
            {prediction.direction}
          </span>
        </div>
      </div>

      <div className="prediction-grid">
        {/* Left Hero Forecast Card */}
        <div className="prediction-hero">
          <div className="prediction-return-row">
            <div>
              <div className="prediction-kicker">預估 {prediction.horizon_days} 日漲跌幅</div>
              <div className={`prediction-return-value ${retClass}`}>
                {isPositive ? (
                  <TrendingUp size={26} />
                ) : isNegative ? (
                  <TrendingDown size={26} />
                ) : (
                  <Activity size={26} />
                )}
                <span>
                  {prediction.predicted_return_pct > 0 ? "+" : ""}
                  {prediction.predicted_return_pct.toFixed(2)}%
                </span>
              </div>
            </div>

            <div style={{ textAlign: "right" }}>
              <div className="prediction-kicker">預估目標價</div>
              <div className="prediction-target-price">
                {prediction.predicted_price !== null
                  ? `${prediction.predicted_price.toFixed(2)} 元`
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
            prediction.predicted_low !== null &&
            prediction.predicted_high !== null &&
            prediction.current_price !== null &&
            prediction.predicted_price !== null && (
              <div className="price-range-box">
                <div className="price-range-labels">
                  <span>保守下緣 {prediction.predicted_low.toFixed(1)}</span>
                  <span>目標中樞 {prediction.predicted_price.toFixed(1)}</span>
                  <span>樂觀上緣 {prediction.predicted_high.toFixed(1)}</span>
                </div>
                <div className="price-range-track">
                  <div
                    className="price-range-band"
                    style={{
                      left: `${rangeMarkers.lowPct}%`,
                      width: `${Math.max(4, rangeMarkers.highPct - rangeMarkers.lowPct)}%`,
                    }}
                    title={`預測區間 ${prediction.predicted_low.toFixed(1)} ~ ${prediction.predicted_high.toFixed(1)}`}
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
                    title={`目標價 ${prediction.predicted_price.toFixed(2)}`}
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
              <span>模型預測信心度</span>
              <strong>{prediction.confidence.toFixed(1)}%</strong>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${Math.min(100, Math.max(0, prediction.confidence))}%`,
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

          <p className="prediction-rationale">{prediction.rationale}</p>
        </div>

        {/* Right Factor Attribution */}
        <div className="prediction-factors-col">
          <div className="factors-heading">
            <BarChart3 size={15} color="#38bdf8" />
            <span>四因子預測漲跌幅拆解</span>
          </div>

          <div className="factors-list">
            {prediction.factors.map((f) => {
              const cls =
                f.contribution_pct > 0
                  ? "text-up"
                  : f.contribution_pct < 0
                  ? "text-down"
                  : "text-neutral";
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
