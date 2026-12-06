import { useMemo, useState } from "react";
import { ExternalLink, FileText, Newspaper, SearchX } from "lucide-react";
import type { EarningsBrief, NewsItem, SentimentLabel, SentimentSummary } from "../types";

interface Props {
  news: NewsItem[];
  earningsBrief: EarningsBrief;
  sentimentSummary: SentimentSummary;
}

type FilterOption = "全部" | SentimentLabel;

function sentimentBadgeClass(label: SentimentLabel): string {
  if (label === "利多") return "badge badge-up";
  if (label === "利空") return "badge badge-down";
  return "badge badge-neutral";
}

function isSafeHttpUrl(url: string | null | undefined): url is string {
  if (!url) return false;
  return /^https?:\/\//i.test(url.trim());
}

function formatPublished(iso: string): string {
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso || "--";
    return dt.toLocaleString("zh-TW", {
      timeZone: "Asia/Taipei",
      hour12: false,
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function NewsFeedPanel({ news, earningsBrief, sentimentSummary }: Props) {
  const [filter, setFilter] = useState<FilterOption>("全部");

  const filtered = useMemo(
    () => (filter === "全部" ? news : news.filter((item) => item.sentiment === filter)),
    [news, filter]
  );

  const countFor = (opt: FilterOption): number => {
    if (opt === "全部") return news.length;
    if (opt === "利多") return sentimentSummary.bullish_count;
    if (opt === "利空") return sentimentSummary.bearish_count;
    return sentimentSummary.neutral_count;
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">
          <Newspaper size={16} color="#38bdf8" aria-hidden="true" />
          即時資訊流 (News Feed) — 財經新聞與專家觀點
        </h2>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="badge badge-up">利多 {sentimentSummary.bullish_count}</span>
          <span className="badge badge-down">利空 {sentimentSummary.bearish_count}</span>
          <span className="badge badge-neutral">中立 {sentimentSummary.neutral_count}</span>
        </div>
      </div>

      {/* 法說會與季報摘要 */}
      {earningsBrief.headline && (
        <div className="earnings-brief-box">
          <div className="earnings-brief-head">
            <FileText size={14} aria-hidden="true" />
            <span>{earningsBrief.headline}</span>
          </div>
          {earningsBrief.highlights.length > 0 && (
            <ul>
              {earningsBrief.highlights.map((h, idx) => (
                <li key={idx}>{h}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Filter pills */}
      <div className="filter-pills" role="group" aria-label="新聞情緒篩選">
        {(["全部", "利多", "利空", "中立"] as FilterOption[]).map((opt) => (
          <button
            key={opt}
            type="button"
            className={`filter-pill ${filter === opt ? "active" : ""}`}
            aria-pressed={filter === opt}
            onClick={() => setFilter(opt)}
          >
            {opt} ({countFor(opt)})
          </button>
        ))}
      </div>

      <div className="news-list">
        {filtered.map((item) => (
          <article key={item.id} className="news-card">
            <div className="news-meta">
              <span className={sentimentBadgeClass(item.sentiment)}>
                {item.sentiment} ({item.sentiment_score >= 0 ? "+" : ""}
                {item.sentiment_score.toFixed(2)})
              </span>
              <span className="badge badge-accent">{item.category}</span>
              <span>{item.source}</span>
              <span aria-hidden="true">•</span>
              <span>{formatPublished(item.published_at)}</span>
            </div>

            <div className="news-title">
              {isSafeHttpUrl(item.url) ? (
                <a href={item.url} target="_blank" rel="noopener noreferrer">
                  {item.title}{" "}
                  <ExternalLink
                    size={12}
                    style={{ verticalAlign: "middle", marginLeft: 3 }}
                    aria-hidden="true"
                  />
                </a>
              ) : (
                item.title
              )}
            </div>

            {item.summary && <p className="news-summary">{item.summary}</p>}

            {item.matched_keywords.length > 0 && (
              <div className="kw-chips">
                {item.matched_keywords.map((kw, i) => (
                  <span key={`${kw}-${i}`} className="kw-chip">
                    {kw}
                  </span>
                ))}
              </div>
            )}
          </article>
        ))}

        {filtered.length === 0 && (
          <div className="empty-state-box">
            <SearchX size={26} color="#94a3b8" aria-hidden="true" />
            <div className="empty-state-title">
              {filter === "全部" ? "目前暫無相關財經新聞" : `「${filter}」分類下暫無新聞`}
            </div>
            <p className="empty-state-desc">
              {filter === "全部"
                ? "近期尚無抓取到此標的之公開新聞項目，可稍後重跑分析。"
                : "可切換回「全部」檢視所有近期新聞與專家觀點。"}
            </p>
            {filter !== "全部" && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setFilter("全部")}
              >
                顯示全部新聞 ({news.length})
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
