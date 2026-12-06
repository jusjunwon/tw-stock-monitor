import { BarChart3 } from "lucide-react";
import type { MetricAnalysis, MetricStatus } from "../types";

interface Props {
  metrics: MetricAnalysis[];
}

function statusBadgeClass(status: MetricStatus, key: MetricAnalysis["key"]): string {
  if (status === "不適用" || status === "資料缺漏") return "badge badge-neutral";
  if (status === "合理") return "badge badge-accent";
  // For P/E ratio, 偏低 is cheaper (favorable), 偏高 is expensive (caution)
  if (key === "pe_ratio") {
    return status === "偏低" ? "badge badge-up" : "badge badge-amber";
  }
  return status === "偏高" ? "badge badge-up" : "badge badge-down";
}

function BenchmarkBar({ m }: { m: MetricAnalysis }) {
  if (
    m.value === null ||
    m.reference_low === null ||
    m.reference_high === null ||
    m.reference_value === null
  ) {
    return null;
  }

  const minVal =
    Math.min(m.reference_low, m.value) - Math.abs(m.reference_high - m.reference_low) * 0.2;
  const maxVal =
    Math.max(m.reference_high, m.value) + Math.abs(m.reference_high - m.reference_low) * 0.2;
  const span = Math.max(maxVal - minVal, 1);

  const toPct = (v: number) => Math.max(0, Math.min(100, ((v - minVal) / span) * 100));
  const refPct = toPct(m.reference_value);
  const valPct = toPct(m.value);
  const lowPct = toPct(m.reference_low);
  const highPct = toPct(m.reference_high);

  return (
    <div className="benchmark-bar-wrap">
      <div className="benchmark-labels">
        <span>
          下緣 {m.reference_low.toFixed(1)}
          {m.unit}
        </span>
        <span>
          均值 {m.reference_value.toFixed(1)}
          {m.unit}
        </span>
        <span>
          上緣 {m.reference_high.toFixed(1)}
          {m.unit}
        </span>
      </div>
      <div className="benchmark-track">
        <div
          className="benchmark-range"
          style={{
            left: `${lowPct}%`,
            width: `${Math.max(2, highPct - lowPct)}%`,
          }}
        />
        <div
          title={`參考均值 ${m.reference_value}${m.unit}`}
          className="benchmark-ref-line"
          style={{ left: `${refPct}%` }}
        />
        <div
          title={`目前數值 ${m.value}${m.unit}`}
          className="benchmark-val-dot"
          style={{ left: `calc(${valPct}% - 5px)` }}
        />
      </div>
    </div>
  );
}

export function FinancialHealthPanel({ metrics }: Props) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <BarChart3 size={16} color="#38bdf8" aria-hidden="true" />
          財報健診面板 (Financial Health)
        </h2>
        <span className="badge badge-neutral badge-wrap">
          嚴格三段式分析：市場參考值 → 高低意義 → 股價潛在影響
        </span>
      </div>

      {metrics.length === 0 ? (
        <div className="empty-state-box">
          <div className="empty-state-title">尚無財報健診指標</div>
          <p className="empty-state-desc">目前無法取得此標的之財務指標資料。</p>
        </div>
      ) : (
        <div className="metrics-grid">
          {metrics.map((m) => (
            <div key={m.key} className="metric-card">
              <div className="metric-top">
                <div>
                  <div className="metric-label">{m.label}</div>
                  <div className="metric-value">
                    {m.value !== null ? `${m.value.toFixed(2)}${m.unit}` : "N/A"}
                  </div>
                </div>

                <div className="metric-status-col">
                  <span className={statusBadgeClass(m.status, m.key)}>{m.status}</span>
                  <span className="metric-score-label">
                    單項評分 {m.score.toFixed(0)}/100
                  </span>
                </div>
              </div>

              <BenchmarkBar m={m} />

              <div className="strict-rule-box">
                <div className="strict-rule-row">
                  <span className="strict-rule-tag tag-ref">市場參考值</span>
                  <span style={{ color: "#cbd5e1" }}>{m.market_reference}</span>
                </div>
                <div className="strict-rule-row">
                  <span className="strict-rule-tag tag-meaning">過高或過低意義</span>
                  <span style={{ color: "#94a3b8" }}>{m.high_low_meaning}</span>
                </div>
                <div className="strict-rule-row">
                  <span className="strict-rule-tag tag-impact">對股價潛在影響</span>
                  <span style={{ color: "#f1f5f9" }}>{m.price_impact}</span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
