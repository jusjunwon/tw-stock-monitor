import type {
  PredictionRankingResponse,
  SchedulerStatus,
  StockAnalysisReport,
  WatchlistItem,
} from "./types";

const API_BASE = "/api";
const DEFAULT_TIMEOUT_MS = 30_000;
const SCAN_TIMEOUT_MS = 180_000;

function formatErrorDetail(detail: unknown): string {
  if (typeof detail === "string") return detail.trim() || "伺服器回傳未知錯誤";
  if (Array.isArray(detail)) {
    const msgs = detail
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object" && "msg" in item) {
          return String((item as { msg: unknown }).msg);
        }
        return JSON.stringify(item);
      })
      .filter(Boolean);
    if (msgs.length > 0) return msgs.join("；");
    return "伺服器參數驗證失敗";
  }
  if (detail && typeof detail === "object") {
    const serialized = JSON.stringify(detail);
    return serialized && serialized !== "{}" ? serialized : "伺服器回傳異常錯誤格式";
  }
  return detail == null ? "伺服器回傳未知錯誤" : String(detail);
}

async function request<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = DEFAULT_TIMEOUT_MS
): Promise<T> {
  if (typeof navigator !== "undefined" && navigator.onLine === false) {
    throw new Error("目前無網路連線，請確認連線狀態後再試。");
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const resp = await fetch(`${API_BASE}${path}`, {
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
      ...init,
      signal: init?.signal ?? controller.signal,
    });

    if (!resp.ok) {
      let message = `伺服器請求失敗 (${resp.status})`;
      try {
        const body = await resp.json();
        if (body?.detail) {
          message = formatErrorDetail(body.detail);
        }
      } catch {
        // ignore json parse error
      }
      throw new Error(message);
    }
    return (await resp.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("請求逾時，伺服器回應過慢，請稍後再試。");
    }
    if (err instanceof TypeError) {
      throw new Error("無法連線至後端 API 伺服器，請確認服務是否正常運行。");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export function fetchWatchlist(): Promise<WatchlistItem[]> {
  return request<WatchlistItem[]>("/watchlist");
}

export function addWatchlistSymbol(symbol: string): Promise<WatchlistItem> {
  return request<WatchlistItem>("/watchlist", {
    method: "POST",
    body: JSON.stringify({ symbol }),
  });
}

export function removeWatchlistSymbol(
  symbol: string
): Promise<{ removed: boolean; symbol: string }> {
  return request<{ removed: boolean; symbol: string }>(
    `/watchlist/${encodeURIComponent(symbol)}`,
    { method: "DELETE" }
  );
}

export function fetchStockAnalysis(
  symbol: string,
  refresh = false
): Promise<StockAnalysisReport> {
  return request<StockAnalysisReport>(
    `/stocks/${encodeURIComponent(symbol)}/analysis?refresh=${refresh ? "true" : "false"}`,
    undefined,
    refresh ? SCAN_TIMEOUT_MS : DEFAULT_TIMEOUT_MS
  );
}

export function runStockAnalysis(symbol: string): Promise<StockAnalysisReport> {
  return request<StockAnalysisReport>(
    `/stocks/${encodeURIComponent(symbol)}/analyze`,
    { method: "POST" },
    SCAN_TIMEOUT_MS
  );
}

export function fetchSchedulerStatus(): Promise<SchedulerStatus> {
  return request<SchedulerStatus>("/scheduler/status");
}

export function triggerScanAll(): Promise<SchedulerStatus> {
  return request<SchedulerStatus>(
    "/scheduler/scan-all",
    { method: "POST" },
    SCAN_TIMEOUT_MS
  );
}

export function updateSchedulerInterval(
  intervalSeconds: number
): Promise<SchedulerStatus> {
  return request<SchedulerStatus>("/scheduler/config", {
    method: "PUT",
    body: JSON.stringify({ interval_seconds: intervalSeconds }),
  });
}

export interface RankingQueryParams {
  minMarketCapBillion?: number;
  bullishOnly?: boolean;
  includeEtf?: boolean;
  limit?: number;
}

function buildRankingQuery(params: RankingQueryParams): string {
  const qs = new URLSearchParams();
  if (params.minMarketCapBillion !== undefined) {
    qs.set("min_market_cap_billion", String(params.minMarketCapBillion));
  }
  if (params.bullishOnly !== undefined) {
    qs.set("bullish_only", params.bullishOnly ? "true" : "false");
  }
  if (params.includeEtf !== undefined) {
    qs.set("include_etf", params.includeEtf ? "true" : "false");
  }
  if (params.limit !== undefined) {
    qs.set("limit", String(params.limit));
  }
  const str = qs.toString();
  return str ? `?${str}` : "";
}

export function fetchPredictionRanking(
  params: RankingQueryParams = {}
): Promise<PredictionRankingResponse> {
  return request<PredictionRankingResponse>(
    `/predictions/ranking${buildRankingQuery(params)}`
  );
}

export function scanLargeCapUniverse(
  params: RankingQueryParams = {}
): Promise<PredictionRankingResponse> {
  return request<PredictionRankingResponse>(
    `/predictions/scan-large-caps${buildRankingQuery(params)}`,
    { method: "POST" },
    SCAN_TIMEOUT_MS
  );
}
