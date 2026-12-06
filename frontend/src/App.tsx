import { useCallback, useEffect, useRef, useState } from "react";
import { BarChart2, Compass, Loader2, Trophy } from "lucide-react";
import {
  addWatchlistSymbol,
  fetchPredictionRanking,
  fetchSchedulerStatus,
  fetchStockAnalysis,
  fetchWatchlist,
  removeWatchlistSymbol,
  runStockAnalysis,
  scanLargeCapUniverse,
  triggerScanAll,
  updateSchedulerInterval,
} from "./api";
import { ActionableInsightsPanel } from "./components/ActionableInsightsPanel";
import { BullishRankingPanel } from "./components/BullishRankingPanel";
import { FinancialHealthPanel } from "./components/FinancialHealthPanel";
import { HeaderBar } from "./components/HeaderBar";
import { NewsFeedPanel } from "./components/NewsFeedPanel";
import { PipelineStepper } from "./components/PipelineStepper";
import { StockHero } from "./components/StockHero";
import { StockPredictionPanel } from "./components/StockPredictionPanel";
import {
  OfflineBanner,
  ToastContainer,
  type ToastMessage,
  type ToastType,
} from "./components/ToastContainer";
import { WatchlistPanel } from "./components/WatchlistPanel";
import type {
  PredictionRankingResponse,
  SchedulerStatus,
  StockAnalysisReport,
  WatchlistItem,
} from "./types";
import { readStorageJSON, writeStorageJSON } from "./utils/storage";

type ActiveTab = "ranking" | "analysis";

interface StoredPrefs {
  activeTab: ActiveTab;
  minCapBillion: number;
  bullishOnly: boolean;
  includeEtf: boolean;
}

const PREFS_KEY = "tw_stock_monitor_ui_prefs_v1";
const VALID_CAPS = new Set([50, 100, 300, 1000]);

function loadInitialPrefs(): StoredPrefs {
  const raw = readStorageJSON<Partial<StoredPrefs>>(PREFS_KEY, {});
  const obj = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
  return {
    activeTab: obj.activeTab === "analysis" ? "analysis" : "ranking",
    minCapBillion:
      typeof obj.minCapBillion === "number" && VALID_CAPS.has(obj.minCapBillion)
        ? obj.minCapBillion
        : 100,
    bullishOnly: typeof obj.bullishOnly === "boolean" ? obj.bullishOnly : true,
    includeEtf: typeof obj.includeEtf === "boolean" ? obj.includeEtf : false,
  };
}

export default function App() {
  const initialPrefs = useRef<StoredPrefs>(loadInitialPrefs()).current;

  const [activeTab, setActiveTab] = useState<ActiveTab>(initialPrefs.activeTab);
  const [watchlist, setWatchlist] = useState<WatchlistItem[]>([]);
  const [loadingWatchlist, setLoadingWatchlist] = useState<boolean>(true);
  const [selectedSymbol, setSelectedSymbol] = useState<string>("");
  const [report, setReport] = useState<StockAnalysisReport | null>(null);
  const [scheduler, setScheduler] = useState<SchedulerStatus | null>(null);

  // Network & Toast state
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true
  );
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastIdRef = useRef<number>(0);
  const toastTimersRef = useRef<Map<number, number>>(new Map());
  const mainContentRef = useRef<HTMLDivElement | null>(null);

  // Large-Cap Bullish Ranking state
  const [ranking, setRanking] = useState<PredictionRankingResponse | null>(null);
  const [minCapBillion, setMinCapBillion] = useState<number>(initialPrefs.minCapBillion);
  const [bullishOnly, setBullishOnly] = useState<boolean>(initialPrefs.bullishOnly);
  const [includeEtf, setIncludeEtf] = useState<boolean>(initialPrefs.includeEtf);
  const [loadingRanking, setLoadingRanking] = useState<boolean>(false);
  const [scanningLargeCaps, setScanningLargeCaps] = useState<boolean>(false);
  const [rankingError, setRankingError] = useState<string | null>(null);

  // Async action states (anti-double-click)
  const [loadingReport, setLoadingReport] = useState<boolean>(false);
  const [addingSymbol, setAddingSymbol] = useState<boolean>(false);
  const [removingSymbols, setRemovingSymbols] = useState<Set<string>>(() => new Set());
  const [addingFromRanking, setAddingFromRanking] = useState<Set<string>>(() => new Set());
  const [scanningAll, setScanningAll] = useState<boolean>(false);
  const [updatingInterval, setUpdatingInterval] = useState<boolean>(false);
  const [watchlistError, setWatchlistError] = useState<string | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);

  const reportRequestIdRef = useRef<number>(0);
  const rankingRequestIdRef = useRef<number>(0);
  const selectedSymbolRef = useRef<string>("");
  const reportGeneratedAtRef = useRef<string | null>(null);

  selectedSymbolRef.current = selectedSymbol;
  reportGeneratedAtRef.current = report?.generated_at ?? null;

  const dismissToast = useCallback((id: number) => {
    const timer = toastTimersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      toastTimersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (type: ToastType, text: string) => {
      const id = ++toastIdRef.current;
      setToasts((prev) => [...prev.slice(-3), { id, type, text }]);
      const timer = window.setTimeout(() => {
        toastTimersRef.current.delete(id);
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
      toastTimersRef.current.set(id, timer);
    },
    []
  );

  // Clean up any pending toast timers on unmount
  useEffect(() => {
    const timers = toastTimersRef.current;
    return () => {
      timers.forEach((timer) => window.clearTimeout(timer));
      timers.clear();
    };
  }, []);

  // Persist UI preferences safely
  useEffect(() => {
    writeStorageJSON<StoredPrefs>(PREFS_KEY, {
      activeTab,
      minCapBillion,
      bullishOnly,
      includeEtf,
    });
  }, [activeTab, minCapBillion, bullishOnly, includeEtf]);

  // Listen for browser online / offline events
  useEffect(() => {
    const handleOnline = () => {
      setIsOnline(true);
      pushToast("success", "網路連線已恢復");
    };
    const handleOffline = () => {
      setIsOnline(false);
      pushToast("error", "網路連線已中斷，目前為離線狀態");
    };
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, [pushToast]);

  const refreshWatchlistAndScheduler = useCallback(
    async (silent = true) => {
      try {
        const [wl, sched] = await Promise.all([
          fetchWatchlist(),
          fetchSchedulerStatus(),
        ]);
        setWatchlist(wl);
        setScheduler(sched);
        setWatchlistError(null);
        return wl;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "無法取得監控清單與排程狀態";
        if (!silent) {
          setWatchlistError(msg);
          pushToast("error", msg);
        }
        return null;
      }
    },
    [pushToast]
  );

  const loadRanking = useCallback(
    async (
      capBillion = minCapBillion,
      onlyBullish = bullishOnly,
      withEtf = includeEtf,
      silent = false
    ) => {
      const reqId = ++rankingRequestIdRef.current;
      if (!silent) {
        setLoadingRanking(true);
        setRankingError(null);
      }
      try {
        const res = await fetchPredictionRanking({
          minMarketCapBillion: capBillion,
          bullishOnly: onlyBullish,
          includeEtf: withEtf,
          limit: 25,
        });
        if (reqId !== rankingRequestIdRef.current) return;
        setRanking(res);
        setRankingError(null);
      } catch (err) {
        if (reqId !== rankingRequestIdRef.current) return;
        if (!silent) {
          const msg = err instanceof Error ? err.message : "載入看好股漲幅排行失敗";
          setRankingError(msg);
        }
      } finally {
        if (!silent && reqId === rankingRequestIdRef.current) {
          setLoadingRanking(false);
        }
      }
    },
    [minCapBillion, bullishOnly, includeEtf]
  );

  const loadStockReport = useCallback(
    async (symbol: string, forceRefresh = false) => {
      if (!symbol) return;
      const reqId = ++reportRequestIdRef.current;
      setLoadingReport(true);
      setReportError(null);
      try {
        const data = forceRefresh
          ? await runStockAnalysis(symbol)
          : await fetchStockAnalysis(symbol, false);
        if (reqId !== reportRequestIdRef.current) return;
        setReport(data);
        await refreshWatchlistAndScheduler(true);
        if (forceRefresh) {
          void loadRanking();
          pushToast("success", `已完成 ${symbol} ${data.quote.name} 四步驟即時分析`);
        }
      } catch (err) {
        if (reqId !== reportRequestIdRef.current) return;
        const msg = err instanceof Error ? err.message : "載入分析報告失敗";
        setReportError(msg);
        pushToast("error", msg);
      } finally {
        if (reqId === reportRequestIdRef.current) {
          setLoadingReport(false);
        }
      }
    },
    [refreshWatchlistAndScheduler, loadRanking, pushToast]
  );

  // Initial load
  useEffect(() => {
    let active = true;
    (async () => {
      setLoadingWatchlist(true);
      const wl = await refreshWatchlistAndScheduler(false);
      if (!active) return;
      setLoadingWatchlist(false);
      if (!wl || wl.length === 0) return;
      const first = wl[0].symbol;
      setSelectedSymbol(first);
      await loadStockReport(first, false);
    })();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Reload ranking whenever filter parameters change
  useEffect(() => {
    void loadRanking(minCapBillion, bullishOnly, includeEtf);
  }, [minCapBillion, bullishOnly, includeEtf, loadRanking]);

  // Periodic sync with 24h backend scheduler every 30s
  useEffect(() => {
    const id = setInterval(() => {
      if (typeof navigator !== "undefined" && !navigator.onLine) return;
      void (async () => {
        const wl = await refreshWatchlistAndScheduler(true);
        void loadRanking(minCapBillion, bullishOnly, includeEtf, true);
        const activeSym = selectedSymbolRef.current;
        if (!wl || !activeSym) return;
        const match = wl.find((item) => item.symbol === activeSym);
        if (
          match?.last_analyzed_at &&
          match.last_analyzed_at !== reportGeneratedAtRef.current
        ) {
          const reqId = ++reportRequestIdRef.current;
          try {
            const fresh = await fetchStockAnalysis(activeSym, false);
            if (
              reqId === reportRequestIdRef.current &&
              selectedSymbolRef.current === activeSym
            ) {
              setReport(fresh);
            }
          } catch {
            // Keep existing report on transient network glitch
          }
        }
      })();
    }, 30000);
    return () => clearInterval(id);
  }, [refreshWatchlistAndScheduler, loadRanking]);

  const handleSelectSymbol = (symbol: string) => {
    setSelectedSymbol(symbol);
    setActiveTab("analysis");
    void loadStockReport(symbol, false);
    if (typeof window !== "undefined" && window.innerWidth <= 1100) {
      window.requestAnimationFrame(() => {
        mainContentRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  };

  const handleAddSymbol = async (symbol: string): Promise<boolean> => {
    if (addingSymbol) return false;
    setAddingSymbol(true);
    setWatchlistError(null);
    try {
      const added = await addWatchlistSymbol(symbol);
      await refreshWatchlistAndScheduler(true);
      setSelectedSymbol(added.symbol);
      setActiveTab("analysis");
      pushToast("success", `已新增 ${added.symbol} ${added.name} 至監控清單`);
      await loadStockReport(added.symbol, true);
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "新增代號失敗";
      setWatchlistError(msg);
      pushToast("error", msg);
      return false;
    } finally {
      setAddingSymbol(false);
    }
  };

  const handleAddFromRanking = async (symbol: string) => {
    if (addingFromRanking.has(symbol)) return;
    setWatchlistError(null);
    setAddingFromRanking((prev) => new Set(prev).add(symbol));
    try {
      const added = await addWatchlistSymbol(symbol);
      await refreshWatchlistAndScheduler(true);
      await loadRanking();
      pushToast("success", `已將 ${added.symbol} ${added.name} 加入 24H 監控清單`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "加入監控失敗";
      setWatchlistError(msg);
      pushToast("error", msg);
    } finally {
      setAddingFromRanking((prev) => {
        const next = new Set(prev);
        next.delete(symbol);
        return next;
      });
    }
  };

  const handleRemoveSymbol = async (symbol: string) => {
    if (removingSymbols.has(symbol)) return;
    setWatchlistError(null);
    setRemovingSymbols((prev) => new Set(prev).add(symbol));
    try {
      await removeWatchlistSymbol(symbol);
      const wl = await refreshWatchlistAndScheduler(true);
      await loadRanking();
      pushToast("info", `已從監控清單移除 ${symbol}`);
      if (selectedSymbolRef.current === symbol) {
        const next = wl && wl.length > 0 ? wl[0].symbol : "";
        setSelectedSymbol(next);
        if (next) {
          await loadStockReport(next, false);
        } else {
          setReport(null);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "移除代號失敗";
      setWatchlistError(msg);
      pushToast("error", msg);
    } finally {
      setRemovingSymbols((prev) => {
        const next = new Set(prev);
        next.delete(symbol);
        return next;
      });
    }
  };

  const handleScanAll = async () => {
    if (scanningAll) return;
    setScanningAll(true);
    try {
      const status = await triggerScanAll();
      setScheduler(status);
      await refreshWatchlistAndScheduler(true);
      await loadRanking();
      const activeSym = selectedSymbolRef.current;
      if (activeSym) {
        const reqId = ++reportRequestIdRef.current;
        const fresh = await fetchStockAnalysis(activeSym, false);
        if (
          reqId === reportRequestIdRef.current &&
          selectedSymbolRef.current === activeSym
        ) {
          setReport(fresh);
        }
      }
      pushToast("success", "已完成監控清單全檔即時掃描與更新");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "全清單掃描失敗";
      setReportError(msg);
      pushToast("error", msg);
    } finally {
      setScanningAll(false);
    }
  };

  const handleScanLargeCaps = async () => {
    if (scanningLargeCaps) return;
    setScanningLargeCaps(true);
    setRankingError(null);
    try {
      const res = await scanLargeCapUniverse({
        minMarketCapBillion: minCapBillion,
        bullishOnly,
        includeEtf,
        limit: 25,
      });
      setRanking(res);
      await refreshWatchlistAndScheduler(true);
      pushToast(
        "success",
        `大型權值股掃描完成，共 ${res.qualified_count} 檔符合篩選條件`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "掃描大型權值股失敗";
      setRankingError(msg);
      pushToast("error", msg);
    } finally {
      setScanningLargeCaps(false);
    }
  };

  const handleChangeInterval = async (seconds: number) => {
    if (updatingInterval) return;
    setUpdatingInterval(true);
    try {
      const status = await updateSchedulerInterval(seconds);
      setScheduler(status);
      pushToast("success", `定時監控週期已更新為每 ${Math.round(seconds / 60)} 分鐘`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "更新定時監控週期失敗";
      pushToast("error", msg);
    } finally {
      setUpdatingInterval(false);
    }
  };

  const handleResetFilters = () => {
    setMinCapBillion(50);
    setBullishOnly(false);
    setIncludeEtf(true);
  };

  const handleRetryConnection = () => {
    setIsOnline(typeof navigator !== "undefined" ? navigator.onLine : true);
    void refreshWatchlistAndScheduler(false);
    void loadRanking();
    if (selectedSymbol) {
      void loadStockReport(selectedSymbol, false);
    }
  };

  const isSwitchingStock = Boolean(
    loadingReport && report && selectedSymbol && report.symbol !== selectedSymbol
  );

  return (
    <div className="app-shell">
      <HeaderBar
        scheduler={scheduler}
        scanningAll={scanningAll}
        updatingInterval={updatingInterval}
        isOnline={isOnline}
        onScanAll={handleScanAll}
        onChangeInterval={handleChangeInterval}
      />

      {!isOnline && <OfflineBanner onRetry={handleRetryConnection} />}

      <main className="dashboard-body">
        <WatchlistPanel
          items={watchlist}
          selectedSymbol={selectedSymbol}
          loading={loadingWatchlist}
          adding={addingSymbol}
          removingSymbols={removingSymbols}
          error={watchlistError}
          onSelect={handleSelectSymbol}
          onAdd={handleAddSymbol}
          onRemove={handleRemoveSymbol}
          onClearError={() => setWatchlistError(null)}
        />

        <div className="main-content" ref={mainContentRef}>
          {/* Primary Navigation Tabs */}
          <div className="view-tabs" role="tablist" aria-label="主檢視切換">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "ranking"}
              className={`view-tab-btn ${activeTab === "ranking" ? "active" : ""}`}
              onClick={() => setActiveTab("ranking")}
            >
              <Trophy size={16} aria-hidden="true" />
              <span>看好大型股漲幅排行</span>
              {ranking && (
                <span className="tab-count">{ranking.qualified_count}</span>
              )}
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "analysis"}
              className={`view-tab-btn ${activeTab === "analysis" ? "active" : ""}`}
              onClick={() => setActiveTab("analysis")}
            >
              <BarChart2 size={16} aria-hidden="true" />
              <span>
                個股深度分析與股價預測
                {selectedSymbol ? `（${selectedSymbol}）` : ""}
              </span>
            </button>
          </div>

          {activeTab === "ranking" && (
            <BullishRankingPanel
              ranking={ranking}
              loading={loadingRanking}
              scanning={scanningLargeCaps}
              addingSymbols={addingFromRanking}
              error={rankingError}
              minCapBillion={minCapBillion}
              bullishOnly={bullishOnly}
              includeEtf={includeEtf}
              onChangeMinCap={setMinCapBillion}
              onToggleBullishOnly={setBullishOnly}
              onToggleIncludeEtf={setIncludeEtf}
              onResetFilters={handleResetFilters}
              onScanLargeCaps={() => void handleScanLargeCaps()}
              onInspectStock={handleSelectSymbol}
              onAddWatchlist={handleAddFromRanking}
            />
          )}

          {activeTab === "analysis" && (
            <>
              {reportError && (
                <div className="error-banner" role="alert">
                  {reportError}
                </div>
              )}

              {isSwitchingStock && (
                <div className="inline-loading-bar" role="status">
                  <Loader2 size={15} className="spin" aria-hidden="true" />
                  <span>正在載入 {selectedSymbol} 四步驟量化分析報告...</span>
                </div>
              )}

              {loadingReport && !report && (
                <section className="panel skeleton-stack" aria-busy="true">
                  <div className="loading-state" style={{ padding: "24px 16px 8px" }}>
                    <Loader2 size={30} className="spin" color="#38bdf8" aria-hidden="true" />
                    <div>
                      正在執行 {selectedSymbol}{" "}
                      四步驟量化分析與 30 日股價預測（抓取即時行情、季報、法說會與 24 小時財經新聞）...
                    </div>
                  </div>
                  <div className="skeleton-card">
                    <div className="skeleton-line" style={{ width: "45%", height: 24 }} />
                    <div className="skeleton-line" style={{ width: "80%", height: 14 }} />
                  </div>
                  <div className="skeleton-card">
                    <div className="skeleton-line" style={{ width: "60%", height: 20 }} />
                    <div className="skeleton-line" style={{ width: "92%", height: 14 }} />
                    <div className="skeleton-line" style={{ width: "75%", height: 14 }} />
                  </div>
                </section>
              )}

              {report && (
                <div className={isSwitchingStock ? "content-dimmed" : ""}>
                  <div className="analysis-stack">
                    <StockHero
                      quote={report.quote}
                      analyzing={loadingReport}
                      onRefresh={() => void loadStockReport(report.symbol, true)}
                    />

                    {report.prediction && (
                      <StockPredictionPanel
                        symbol={report.symbol}
                        name={report.quote.name}
                        prediction={report.prediction}
                      />
                    )}

                    <PipelineStepper
                      steps={report.pipeline_steps}
                      generatedAt={report.generated_at}
                      trigger={report.trigger}
                    />

                    <ActionableInsightsPanel decision={report.decision} />

                    <FinancialHealthPanel metrics={report.financial_health} />

                    <NewsFeedPanel
                      key={report.symbol}
                      news={report.news}
                      earningsBrief={report.earnings_brief}
                      sentimentSummary={report.sentiment_summary}
                    />
                  </div>
                </div>
              )}

              {!loadingReport && !report && !reportError && (
                <section className="panel empty-state-box" style={{ padding: "48px 20px" }}>
                  <Compass size={32} color="#38bdf8" aria-hidden="true" />
                  <div className="empty-state-title">尚未選擇個股標的</div>
                  <p className="empty-state-desc">
                    請從左側股票監控清單點選一檔台股，或前往「看好大型股漲幅排行」挑選潛力藍籌股進行四步驟深度分析。
                  </p>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => setActiveTab("ranking")}
                  >
                    <Trophy size={15} aria-hidden="true" />
                    <span>前往大型藍籌看好股排行</span>
                  </button>
                </section>
              )}
            </>
          )}
        </div>
      </main>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
