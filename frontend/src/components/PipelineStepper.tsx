import { AlertTriangle, CheckCircle2, Cpu, XCircle } from "lucide-react";
import type { PipelineStepLog } from "../types";

interface Props {
  steps: PipelineStepLog[];
  generatedAt: string;
  trigger: "manual" | "scheduled";
}

function formatGeneratedAt(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) {
    return iso || "--";
  }
  return dt.toLocaleString("zh-TW", {
    timeZone: "Asia/Taipei",
    hour12: false,
  });
}

export function PipelineStepper({ steps, generatedAt, trigger }: Props) {
  const formattedTime = formatGeneratedAt(generatedAt);

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Cpu size={16} color="#38bdf8" aria-hidden="true" />
          AI 四步驟背景分析流程追蹤
        </h2>
        <div className="pipeline-meta">
          <span className="badge badge-accent">
            {trigger === "scheduled" ? "定時 24H 觸發" : "手動點擊觸發"}
          </span>
          <span>最後分析：{formattedTime}</span>
        </div>
      </div>

      <div className="pipeline-grid">
        {steps.map((s) => (
          <div key={s.step} className="pipeline-step">
            <div className="pipeline-step-head">
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                {s.status === "failed" ? (
                  <XCircle size={13} color="#ef4444" aria-hidden="true" />
                ) : s.status === "partial" ? (
                  <AlertTriangle size={13} color="#f59e0b" aria-hidden="true" />
                ) : (
                  <CheckCircle2 size={13} color="#22c55e" aria-hidden="true" />
                )}
                {s.name}
              </span>
              <span className="pipeline-duration">{s.duration_ms}ms</span>
            </div>
            <div className="pipeline-step-detail">{s.detail}</div>
          </div>
        ))}
      </div>
    </section>
  );
}
