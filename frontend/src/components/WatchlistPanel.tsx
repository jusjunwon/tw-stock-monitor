import { FormEvent, useState } from "react";
import { Inbox, ListFilter, Loader2, Plus, Trash2 } from "lucide-react";
import type { DecisionAction, WatchlistItem } from "../types";

interface Props {
  items: WatchlistItem[];
  selectedSymbol: string;
  loading: boolean;
  adding: boolean;
  removingSymbols: ReadonlySet<string>;
  error: string | null;
  onSelect: (symbol: string) => void;
  onAdd: (symbol: string) => Promise<boolean>;
  onRemove: (symbol: string) => Promise<void>;
  onClearError?: () => void;
}

const QUICK_ADD_SUGGESTIONS = [
  { symbol: "2330", label: "2330 台積電" },
  { symbol: "2317", label: "2317 鴻海" },
  { symbol: "0050", label: "0050 台灣50" },
];

function decisionBadgeClass(action: DecisionAction | null): string {
  switch (action) {
    case "強力買進":
    case "分批建倉":
      return "badge badge-up";
    case "減碼":
    case "清倉":
      return "badge badge-down";
    case "觀望":
      return "badge badge-amber";
    default:
      return "badge badge-neutral";
  }
}

export function WatchlistPanel({
  items,
  selectedSymbol,
  loading,
  adding,
  removingSymbols,
  error,
  onSelect,
  onAdd,
  onRemove,
  onClearError,
}: Props) {
  const [input, setInput] = useState("");

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = input.trim().toUpperCase();
    if (!trimmed || adding) return;
    const ok = await onAdd(trimmed);
    if (ok) {
      setInput("");
    }
  }

  return (
    <aside className="panel watchlist-sidebar" aria-label="股票監控清單">
      <div className="panel-header" style={{ marginBottom: 4 }}>
        <h2 className="panel-title">
          <ListFilter size={16} color="#38bdf8" aria-hidden="true" />
          股票監控清單 (Watchlist)
        </h2>
        <span className="badge badge-accent">{items.length} 檔</span>
      </div>

      <form className="add-form" onSubmit={handleSubmit}>
        <input
          className="text-input"
          type="text"
          inputMode="text"
          autoComplete="off"
          aria-label="輸入台股代號"
          placeholder="輸入代號 (如 2317)"
          value={input}
          onChange={(e) => {
            setInput(e.target.value);
            if (error) onClearError?.();
          }}
          disabled={adding}
        />
        <button
          className="btn btn-primary"
          type="submit"
          disabled={adding || !input.trim()}
          aria-busy={adding}
          title="新增至監控清單"
        >
          {adding ? (
            <Loader2 size={15} className="spin" aria-hidden="true" />
          ) : (
            <Plus size={15} aria-hidden="true" />
          )}
          <span>{adding ? "新增中" : "新增"}</span>
        </button>
      </form>

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      <div className="watchlist-items">
        {loading && items.length === 0 && (
          <div className="skeleton-stack" aria-busy="true" aria-label="載入監控清單中">
            {[1, 2, 3, 4].map((idx) => (
              <div key={idx} className="skeleton-card">
                <div className="skeleton-row">
                  <div className="skeleton-line" style={{ width: "52%", height: 16 }} />
                  <div className="skeleton-line" style={{ width: 28, height: 16 }} />
                </div>
                <div className="skeleton-row">
                  <div className="skeleton-line" style={{ width: "42%", height: 18 }} />
                  <div className="skeleton-line" style={{ width: 64, height: 20, borderRadius: 999 }} />
                </div>
                <div className="skeleton-line" style={{ width: "75%", height: 12 }} />
              </div>
            ))}
          </div>
        )}

        {items.map((item) => {
          const isSelected = item.symbol === selectedSymbol;
          const isRemoving = removingSymbols.has(item.symbol);
          const pct = item.change_percent;
          const priceClass =
            pct === null
              ? "text-neutral"
              : pct > 0
              ? "text-up"
              : pct < 0
              ? "text-down"
              : "text-neutral";

          return (
            <div
              key={item.symbol}
              className={`watchlist-card ${isSelected ? "active" : ""} ${isRemoving ? "is-removing" : ""}`}
            >
              <button
                type="button"
                className="watchlist-card-select"
                aria-pressed={isSelected}
                disabled={isRemoving}
                onClick={() => onSelect(item.symbol)}
              >
                <div className="wl-row wl-row-header">
                  <div className="wl-title-group">
                    <span className="wl-symbol">{item.symbol}</span>
                    <span className="wl-name">{item.name}</span>
                  </div>
                </div>

                <div className="wl-row">
                  <div className={`wl-price ${priceClass}`}>
                    {item.price !== null ? item.price.toFixed(2) : "--"}
                    {pct !== null && (
                      <span className="wl-pct">
                        {pct > 0 ? "+" : ""}
                        {pct.toFixed(2)}%
                      </span>
                    )}
                  </div>

                  {item.decision ? (
                    <span className={decisionBadgeClass(item.decision)}>
                      {item.decision}
                    </span>
                  ) : (
                    <span className="badge badge-neutral">點擊分析</span>
                  )}
                </div>

                <div className="wl-row wl-meta-footer">
                  <span>{item.is_etf ? "ETF" : item.sector || "台股"}</span>
                  <div className="wl-meta-metrics">
                    {item.predicted_return_pct !== null && (
                      <span>
                        預測：
                        <strong
                          className={
                            item.predicted_return_pct > 0
                              ? "text-up"
                              : item.predicted_return_pct < 0
                              ? "text-down"
                              : "text-neutral"
                          }
                        >
                          {item.predicted_return_pct > 0 ? "+" : ""}
                          {item.predicted_return_pct.toFixed(1)}%
                        </strong>
                      </span>
                    )}
                    {item.sentiment_label && (
                      <span>
                        情緒：
                        <strong
                          className={
                            item.sentiment_label === "利多"
                              ? "text-up"
                              : item.sentiment_label === "利空"
                              ? "text-down"
                              : "text-neutral"
                          }
                        >
                          {item.sentiment_label}
                        </strong>
                      </span>
                    )}
                  </div>
                </div>
              </button>

              <button
                type="button"
                className="btn-icon-danger wl-remove-btn"
                title={`移除 ${item.symbol}`}
                aria-label={`移除 ${item.symbol} ${item.name}`}
                disabled={isRemoving}
                onClick={() => void onRemove(item.symbol)}
              >
                {isRemoving ? (
                  <Loader2 size={15} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={15} aria-hidden="true" />
                )}
              </button>
            </div>
          );
        })}

        {!loading && items.length === 0 && (
          <div className="empty-state-box">
            <Inbox size={28} color="#38bdf8" aria-hidden="true" />
            <div className="empty-state-title">監控清單目前為空</div>
            <p className="empty-state-desc">
              輸入台股代號加入 24 小時量化監控，或點擊下方熱門標的快速追蹤：
            </p>
            <div className="quick-add-row">
              {QUICK_ADD_SUGGESTIONS.map((s) => (
                <button
                  key={s.symbol}
                  type="button"
                  className="btn btn-sm"
                  disabled={adding}
                  onClick={() => void onAdd(s.symbol)}
                >
                  <Plus size={13} aria-hidden="true" />
                  {s.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
