import { ShieldCheck, Target } from "lucide-react";
import type { DecisionAction, DecisionOutput } from "../types";

interface Props {
  decision: DecisionOutput;
}

function actionStyle(action: DecisionAction): { bg: string; color: string; border: string } {
  switch (action) {
    case "強力買進":
      return { bg: "rgba(239, 68, 68, 0.22)", color: "#f87171", border: "1px solid #ef4444" };
    case "分批建倉":
      return { bg: "rgba(249, 115, 22, 0.2)", color: "#fb923c", border: "1px solid #f97316" };
    case "觀望":
      return { bg: "rgba(245, 158, 11, 0.18)", color: "#fbbf24", border: "1px solid #f59e0b" };
    case "減碼":
      return { bg: "rgba(34, 197, 94, 0.18)", color: "#4ade80", border: "1px solid #22c55e" };
    case "清倉":
      return { bg: "rgba(16, 185, 129, 0.24)", color: "#34d399", border: "1px solid #10b981" };
  }
}

function impactBadge(impact: "正向" | "負向" | "中性"): string {
  if (impact === "正向") return "badge badge-up";
  if (impact === "負向") return "badge badge-down";
  return "badge badge-neutral";
}

export function ActionableInsightsPanel({ decision }: Props) {
  const style = actionStyle(decision.action);

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Target size={16} color="#f59e0b" />
          決策建議區 (Actionable Insights)
        </h2>
        <span className="badge badge-accent">
          財報基本面 60% ＋ 新聞情緒面 40%
        </span>
      </div>

      <div className="decision-layout">
        <div className="decision-hero-card">
          <div
            className="decision-action-badge"
            style={{
              background: style.bg,
              color: style.color,
              border: style.border,
            }}
          >
            {decision.action}
          </div>

          <div style={{ textAlign: "center" }}>
            <div style={{ fontSize: 12, color: "#94a3b8" }}>量化綜合決策評分</div>
            <div style={{ fontSize: 30, fontWeight: 800, fontVariantNumeric: "tabular-nums" }}>
              {decision.composite_score.toFixed(1)}
              <span style={{ fontSize: 14, color: "#64748b", fontWeight: 500 }}> / 100</span>
            </div>
          </div>

          <div className="score-bar-group">
            <div>
              <div className="score-bar-label">
                <span>財報基本面（權重 60%）</span>
                <strong>{decision.fundamental_score.toFixed(1)} 分</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(100, Math.max(0, decision.fundamental_score))}%`,
                    background: "linear-gradient(90deg, #0284c7, #38bdf8)",
                  }}
                />
              </div>
            </div>

            <div>
              <div className="score-bar-label">
                <span>新聞情緒面（權重 40%）</span>
                <strong>{decision.sentiment_score.toFixed(1)} 分</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(100, Math.max(0, decision.sentiment_score))}%`,
                    background: "linear-gradient(90deg, #7c3aed, #a78bfa)",
                  }}
                />
              </div>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: 12, color: "#cbd5e1", lineHeight: 1.6 }}>
            {decision.summary}
          </p>
        </div>

        <div>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              fontSize: 13,
              fontWeight: 700,
              color: "#cbd5e1",
              marginBottom: 10,
            }}
          >
            <ShieldCheck size={15} color="#38bdf8" />
            支撐此決策的三個核心證據
          </div>

          <div className="evidences-list">
            {decision.evidences.map((ev) => (
              <div key={ev.rank} className="evidence-card">
                <div className="evidence-head">
                  <div className="evidence-title">
                    <span style={{ color: "#38bdf8", marginRight: 6 }}>#{ev.rank}</span>
                    {ev.title}
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <span className="badge badge-neutral">{ev.category}</span>
                    <span className={impactBadge(ev.impact)}>{ev.impact}</span>
                  </div>
                </div>
                <p className="evidence-detail">{ev.detail}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
