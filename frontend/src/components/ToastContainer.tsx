import { AlertCircle, CheckCircle2, Info, WifiOff, X } from "lucide-react";

export type ToastType = "success" | "error" | "info";

export interface ToastMessage {
  id: number;
  type: ToastType;
  text: string;
}

interface ToastContainerProps {
  toasts: ToastMessage[];
  onDismiss: (id: number) => void;
}

export function ToastContainer({ toasts, onDismiss }: ToastContainerProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="toast-container" role="region" aria-label="系統通知" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-item toast-${t.type}`} role="status">
          <span className="toast-icon" aria-hidden="true">
            {t.type === "success" && <CheckCircle2 size={18} />}
            {t.type === "error" && <AlertCircle size={18} />}
            {t.type === "info" && <Info size={18} />}
          </span>
          <span className="toast-text">{t.text}</span>
          <button
            type="button"
            className="toast-close"
            onClick={() => onDismiss(t.id)}
            aria-label="關閉通知"
          >
            <X size={16} />
          </button>
        </div>
      ))}
    </div>
  );
}

export function OfflineBanner({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="offline-banner" role="alert">
      <div className="offline-banner-inner">
        <WifiOff size={16} />
        <span>目前處於離線狀態或無法連線至伺服器，部分即時資料可能無法更新。</span>
        <button type="button" className="btn btn-sm offline-retry-btn" onClick={onRetry}>
          重新連線
        </button>
      </div>
    </div>
  );
}
