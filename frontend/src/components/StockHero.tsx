import { RefreshCw } from "lucide-react";
import type { QuoteSnapshot } from "../types";

interface Props {
  quote: QuoteSnapshot;
  analyzing: boolean;
  onRefresh: () => void;
}

function MiniSparkline({
  data,
  isUp,
}: {
  data: { date: string; close: number }[];
  isUp: boolean;
}) {
  if (data.length < 2) return null;
  const values = data.map((d) => d.close);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 0.01);
  const w = 160;
  const h = 42;
  const points = data
    .map((d, idx) => {
      const x = (idx / (data.length - 1)) * w;
      const y = h - ((d.close - min) / span) * (h - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const stroke = isUp ? "#ef4444" : "#22c55e";

  return (
    <div className="sparkline-wrap">
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-label="近 30 日股價走勢">
        <polyline
          fill="none"
          stroke={stroke}
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={points}
        />
      </svg>
      <span className="sparkline-caption">
        近 {data.length} 交易日走勢（{data[0].date} ~ {data[data.length - 1].date}）
      </span>
    </div>
  );
}

function formatMarketCap(cap: number | null): string {
  if (cap === null || cap <= 0) return "N/A";
  const billion = cap / 1_000_000_000;
  if (billion >= 1000) {
    return `${(billion / 1000).toFixed(2)} 兆元`;
  }
  return `${Math.round(billion * 10).toLocaleString("zh-TW")} 億元`;
}

export function StockHero({ quote, analyzing, onRefresh }: Props) {
  const pct = quote.change_percent;
  const isUp = (pct ?? 0) >= 0;
  const colorClass =
    pct === null
      ? "text-neutral"
      : pct > 0
      ? "text-up"
      : pct < 0
      ? "text-down"
      : "text-neutral";

  return (
    <section className="panel">
      <div className="stock-hero">
        <div className="stock-hero-info">
          <div className="stock-hero-left">
            <h2 className="stock-hero-title">
              {quote.symbol} {quote.name}
            </h2>
            <span className="badge badge-accent">{quote.sector}</span>
            <span className="badge badge-neutral">{quote.market}</span>
            {quote.market_cap_tier && (
              <span className="badge badge-amber">{quote.market_cap_tier}</span>
            )}
          </div>

          <div className="stock-hero-left" style={{ marginTop: 8 }}>
            <span className={`stock-hero-price ${colorClass}`}>
              {quote.price !== null ? quote.price.toFixed(2) : "--"}
            </span>
            {quote.change !== null && pct !== null && (
              <span className={colorClass} style={{ fontSize: 16, fontWeight: 700 }}>
                {quote.change > 0 ? "+" : ""}
                {quote.change.toFixed(2)} ({pct > 0 ? "+" : ""}
                {pct.toFixed(2)}%)
              </span>
            )}
          </div>

          <div className="stock-meta-row">
            <span>市值：{formatMarketCap(quote.market_cap)}</span>
            <span>
              成交量：{quote.volume !== null ? quote.volume.toLocaleString("zh-TW") : "N/A"}
            </span>
            <span>
              52週區間：
              {quote.low_52w !== null && quote.high_52w !== null
                ? `${quote.low_52w.toFixed(1)} ~ ${quote.high_52w.toFixed(1)}`
                : "N/A"}
            </span>
            <span>
              殖利率：{quote.dividend_yield !== null ? `${quote.dividend_yield.toFixed(2)}%` : "N/A"}
            </span>
            <span>
              股價淨值比 (P/B)：{quote.pb_ratio !== null ? `${quote.pb_ratio.toFixed(2)}x` : "N/A"}
            </span>
            <span>資料來源：{quote.data_source}</span>
          </div>
        </div>

        <div className="stock-hero-right">
          <MiniSparkline data={quote.price_history} isUp={isUp} />
          <button
            type="button"
            className="btn btn-primary"
            onClick={onRefresh}
            disabled={analyzing}
            aria-busy={analyzing}
          >
            <RefreshCw size={15} className={analyzing ? "spin" : ""} aria-hidden="true" />
            <span>{analyzing ? "分析中..." : "即時重跑四步驟"}</span>
          </button>
        </div>
      </div>
    </section>
  );
}
