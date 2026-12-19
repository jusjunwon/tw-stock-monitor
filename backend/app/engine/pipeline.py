from __future__ import annotations

import asyncio
import logging
import time
from typing import Literal

from app.database import MonitorDatabase, utc_now_iso
from app.engine.analyzer import analyze_financial_metrics
from app.engine.decision import generate_decision
from app.engine.kronos_model import KronosEngine, get_kronos_engine
from app.engine.predictor import generate_prediction
from app.engine.sentiment import aggregate_sentiment
from app.models import PipelineStepLog, StockAnalysisReport
from app.providers.market_data import MarketDataProvider, validate_tw_symbol
from app.providers.news_provider import NewsProvider

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    def __init__(
        self,
        db: MonitorDatabase,
        market_provider: MarketDataProvider | None = None,
        news_provider: NewsProvider | None = None,
        kronos_engine: KronosEngine | None = None,
    ) -> None:
        self.db = db
        self.market_provider = market_provider or MarketDataProvider()
        self.news_provider = news_provider or NewsProvider()
        self.kronos_engine = kronos_engine or get_kronos_engine()

    async def run(
        self,
        symbol: str,
        trigger: Literal["manual", "scheduled"] = "manual",
    ) -> StockAnalysisReport:
        sym = validate_tw_symbol(symbol)
        steps: list[PipelineStepLog] = []

        # ── Step 1: 資訊抓取（法說會摘要、季報與每月營收數據、央行總經與過去 24 小時財經新聞） ──
        t0 = time.perf_counter()
        quote, raw_metrics = await self.market_provider.fetch_market_and_financials(sym)
        try:
            news, earnings_brief = await self.news_provider.fetch_news_and_earnings(
                sym,
                quote.name,
                quote.is_etf,
                sector=quote.sector,
                raw_metrics=raw_metrics,
            )
        except TypeError:
            # Backward compatibility for custom 3-arg test mock NewsProviders
            news, earnings_brief = await self.news_provider.fetch_news_and_earnings(
                sym, quote.name, quote.is_etf
            )
        t1 = time.perf_counter()
        step1_ms = int((t1 - t0) * 1000)
        steps.append(
            PipelineStepLog(
                step=1,
                name="步驟一：資訊抓取",
                status="completed" if (quote.price is not None or news) else "partial",
                duration_ms=step1_ms,
                detail=(
                    f"已抓取 {quote.symbol} {quote.name} 即時行情（{quote.data_source}）、"
                    f"季報與法說相關摘要，以及 {len(news)} 則最新財經與專家觀點新聞。"
                ),
            )
        )

        # ── Step 2: 數據過濾（提取本益比、毛利率、EPS 與 YoY/QoQ 數據） ──
        t2 = time.perf_counter()
        extracted_fields = [
            f"EPS={raw_metrics.eps}" if raw_metrics.eps is not None else "EPS=N/A",
            f"毛利率={raw_metrics.gross_margin}%" if raw_metrics.gross_margin is not None else "毛利率=N/A",
            f"本益比={raw_metrics.pe_ratio}x" if raw_metrics.pe_ratio is not None else "本益比=N/A",
            f"YoY={raw_metrics.revenue_yoy}%" if raw_metrics.revenue_yoy is not None else "YoY=N/A",
            f"QoQ={raw_metrics.revenue_qoq}%" if raw_metrics.revenue_qoq is not None else "QoQ=N/A",
        ]
        sentiment_summary = aggregate_sentiment(news)
        t3 = time.perf_counter()
        steps.append(
            PipelineStepLog(
                step=2,
                name="步驟二：數據過濾",
                status="completed",
                duration_ms=int((t3 - t2) * 1000),
                detail=f"完成結構化財報指標提取：{', '.join(extracted_fields)}；完成 {len(news)} 則新聞情緒標記。",
            )
        )

        # ── Step 3: 嚴格分析規則（市場參考值 + 過高/過低意義 + 股價潛在影響） ──
        t4 = time.perf_counter()
        financial_health = analyze_financial_metrics(quote, raw_metrics)
        t5 = time.perf_counter()
        steps.append(
            PipelineStepLog(
                step=3,
                name="步驟三：嚴格分析規則",
                status="completed",
                duration_ms=int((t5 - t4) * 1000),
                detail=f"已對 {len(financial_health)} 項核心財報指標強制輸出「市場參考值」、「過高或過低代表的意義」及「對當前股價的潛在影響」。",
            )
        )

        # ── Step 4: 決策輸出與股價預測（60% 基本面 + 40% 情緒面 + 多因子與 Kronos K線AI 集成預測） ──
        t6 = time.perf_counter()
        decision = generate_decision(quote, financial_health, news, sentiment_summary)
        kronos_res = None
        if quote.ohlcv_history and len(quote.ohlcv_history) >= 20 and self.kronos_engine.is_enabled():
            try:
                kronos_res = await asyncio.to_thread(
                    self.kronos_engine.forecast_from_ohlcv_records,
                    sym,
                    quote.ohlcv_history,
                )
            except Exception as exc:
                logger.warning("Kronos inference skipped for %s: %s", sym, exc)
        prediction = generate_prediction(
            quote, raw_metrics, financial_health, decision, kronos_forecast=kronos_res, news=news
        )
        t7 = time.perf_counter()
        pred_sign = "+" if prediction.predicted_return_pct >= 0 else ""
        kronos_note = (
            f"；已融合 Kronos K線AI（1D {prediction.kronos.pred_1d_return_pct:+.2f}% / 5D {prediction.kronos.pred_5d_return_pct:+.2f}%）"
            if prediction.kronos is not None
            else ""
        )
        steps.append(
            PipelineStepLog(
                step=4,
                name="步驟四：決策與預測輸出",
                status="completed",
                duration_ms=int((t7 - t6) * 1000),
                detail=(
                    f"基本面 {decision.fundamental_score} 分 (60%) ＋ 情緒面 {decision.sentiment_score} 分 (40%) "
                    f"= 綜合 {decision.composite_score} 分 → 建議「{decision.action}」；"
                    f"30 日多因子預測 {pred_sign}{prediction.predicted_return_pct:.2f}%（{prediction.direction}）{kronos_note}。"
                ),
            )
        )

        report = StockAnalysisReport(
            symbol=sym,
            generated_at=utc_now_iso(),
            trigger=trigger,
            quote=quote,
            raw_metrics=raw_metrics,
            financial_health=financial_health,
            earnings_brief=earnings_brief,
            news=news,
            sentiment_summary=sentiment_summary,
            decision=decision,
            prediction=prediction,
            pipeline_steps=steps,
        )

        self.db.save_report(report)
        return report
