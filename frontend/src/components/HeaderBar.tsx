import { useEffect, useState } from "react";
import { Activity, Clock, Cpu, RefreshCw, WifiOff } from "lucide-react";
import type { SchedulerStatus } from "../types";

interface Props {
  scheduler: SchedulerStatus | null;
  scanningAll: boolean;
  updatingInterval: boolean;
  isOnline: boolean;
  onScanAll: () => void;
  onChangeInterval: (seconds: number) => void;
}

const INTERVAL_OPTIONS = [
  { label: "每 1 分鐘", value: 60 },
  { label: "每 5 分鐘", value: 300 },
  { label: "每 15 分鐘", value: 900 },
  { label: "每 30 分鐘", value: 1800 },
  { label: "每 60 分鐘", value: 3600 },
];

export function HeaderBar({
  scheduler,
  scanningAll,
  updatingInterval,
  isOnline,
  onScanAll,
  onChangeInterval,
}: Props) {
  const [clock, setClock] = useState<string>("");

  useEffect(() => {
    const update = () => {
      const now = new Date();
      setClock(
        now.toLocaleString("zh-TW", {
          timeZone: "Asia/Taipei",
          hour12: false,
          month: "2-digit",
          day: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        })
      );
    };
    update();
    const id = setInterval(update, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <header className="header-bar">
      <div className="header-brand">
        <div className="brand-icon" aria-hidden="true">
          <Activity size={20} />
        </div>
        <div className="header-brand-text">
          <h1 className="header-title">台股 24H 量化監控儀表板</h1>
          <p className="header-subtitle">
            TWSE / Yahoo Finance 即時財報健診 × 30日多因子股價預測 × 大型藍籌看好股漲幅排行
          </p>
        </div>
      </div>

      <div className="header-controls">
        <div className="header-pills">
          <div className="status-pill" title="台北標準時間">
            <Clock size={14} aria-hidden="true" />
            <span>台北 {clock}</span>
          </div>

          <div
            className="status-pill status-pill-zero-token"
            title="背景 24H 自動更新完全使用免費公開行情與本地 Python 量化模型運算，不呼叫任何 LLM API，消耗 0 Token"
          >
            <Cpu size={14} color="#38bdf8" aria-hidden="true" />
            <span>0 Token 本地量化</span>
          </div>

          {!isOnline ? (
            <div className="status-pill status-pill-offline" role="status">
              <WifiOff size={14} aria-hidden="true" />
              <span>離線模式</span>
            </div>
          ) : (
            <div className="status-pill" title="24 小時背景定時巡檢狀態">
              <span
                className="live-dot"
                style={{
                  background: scheduler?.running ? "#22c55e" : "#f59e0b",
                  boxShadow: scheduler?.running ? "0 0 8px #22c55e" : "none",
                }}
              />
              <span>
                {scheduler?.running ? "24H 自動監控運行中" : "監控待命中"}
                {scheduler?.total_runs ? `（已巡檢 ${scheduler.total_runs} 次）` : ""}
              </span>
            </div>
          )}
        </div>

        <div className="header-actions">
          <select
            className="select-input"
            aria-label="定時監控週期"
            value={scheduler?.interval_seconds ?? 900}
            disabled={updatingInterval || !isOnline}
            onChange={(e) => onChangeInterval(Number(e.target.value))}
          >
            {INTERVAL_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-primary"
            onClick={onScanAll}
            disabled={scanningAll || !isOnline}
            aria-busy={scanningAll}
          >
            <RefreshCw size={15} className={scanningAll ? "spin" : ""} aria-hidden="true" />
            <span>{scanningAll ? "全清單掃描中..." : "全清單即時掃描"}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
