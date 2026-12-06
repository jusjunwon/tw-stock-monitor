from __future__ import annotations

from app.config import get_benchmarks_for_symbol
from app.models import MetricAnalysis, MetricStatus, QuoteSnapshot, RawFinancialMetrics


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, val)), 1)


def analyze_financial_metrics(
    quote: QuoteSnapshot, raw: RawFinancialMetrics
) -> list[MetricAnalysis]:
    """
    Step 3 (嚴格分析規則):
    For every financial metric, mandatorily output:
      1. market_reference (市場參考值)
      2. high_low_meaning (該數值過高或過低代表的意義)
      3. price_impact (該數據目前的表現對當前股價的潛在影響)
    """
    benchmarks = get_benchmarks_for_symbol(quote.symbol)
    results: list[MetricAnalysis] = [
        _analyze_eps(quote, raw, benchmarks["eps"]),
        _analyze_gross_margin(quote, raw, benchmarks["gross_margin"]),
        _analyze_pe_ratio(quote, raw, benchmarks["pe_ratio"]),
        _analyze_yoy(quote, raw, benchmarks["revenue_yoy"]),
        _analyze_qoq(quote, raw, benchmarks["revenue_qoq"]),
    ]
    return results


def _analyze_eps(
    quote: QuoteSnapshot, raw: RawFinancialMetrics, bm: dict
) -> MetricAnalysis:
    if quote.is_etf:
        dy_text = (
            f"目前殖利率約 {quote.dividend_yield:.2f}%"
            if quote.dividend_yield is not None
            else "目前未取得最新現金殖利率"
        )
        return MetricAnalysis(
            key="eps",
            label="每股盈餘 (EPS)",
            value=None,
            unit="元",
            reference_value=None,
            reference_low=None,
            reference_high=None,
            status="不適用",
            score=50.0,
            market_reference=bm["label"],
            high_low_meaning=(
                "對一般企業而言，EPS 過高代表本業獲利能力強或具一次性業外挹注；"
                "EPS 過低甚至為負代表獲利衰退或虧損。但 ETF 屬於一籃子成分股或期貨契約，並無單一公司 EPS 概念。"
            ),
            price_impact=(
                f"{quote.symbol} {quote.name} 為 ETF 標的，EPS 指標維持中性權重（{dy_text}），"
                "對當前股價的潛在影響改由追蹤標的估值（本益比）與中長期報酬動能主導。"
            ),
        )

    val = raw.eps
    ref, lo, hi = float(bm["ref"]), float(bm["low"]), float(bm["high"])
    market_ref = f"{bm['label']}（參考均值 {ref:.1f} 元，歷史區間 {lo:.1f}~{hi:.1f} 元）"
    high_low = (
        f"EPS 過高（高於 {hi:.1f} 元）代表公司每股獲利處於景氣高峰或市佔擴張期，但也須留意高基期後的成長放緩風險；"
        f"EPS 過低（低於 {lo:.1f} 元或轉負）代表獲利能力惡化、成本上升或需求萎縮，基本面支撐減弱。"
    )

    if val is None:
        return MetricAnalysis(
            key="eps",
            label="每股盈餘 (EPS)",
            value=None,
            unit="元",
            reference_value=ref,
            reference_low=lo,
            reference_high=hi,
            status="資料缺漏",
            score=50.0,
            market_reference=market_ref,
            high_low_meaning=high_low,
            price_impact="目前暫無最新 TTM EPS 數據，無法直接由單一 EPS 推論股價方向，需搭配本益比與營收成長綜合判斷。",
        )

    if val < 0:
        status: MetricStatus = "偏低"
        score = 18.0
        impact = (
            f"目前 EPS 為 {val:.2f} 元（虧損狀態），遠低於市場參考值 {ref:.1f} 元，"
            "反映獲利承壓，對當前股價具明顯下檔修正壓力，須嚴控風險。"
        )
    elif val >= hi:
        status = "偏高"
        score = 86.0
        impact = (
            f"目前 EPS 達 {val:.2f} 元，高於參考區間上緣 {hi:.1f} 元，"
            "強勁的實際獲利為當前股價提供堅實基本面支撐，有利估值維持高檔或上修。"
        )
    elif val >= ref:
        status = "合理"
        ratio = (val - ref) / max(hi - ref, 1.0)
        score = _clamp(64.0 + ratio * 18.0)
        impact = (
            f"目前 EPS 為 {val:.2f} 元，高於市場參考均值 {ref:.1f} 元並處於健康成長帶，"
            "對當前股價形成正向支撐，若後續季報續增將有利股價緩步墊高。"
        )
    elif val >= lo:
        status = "合理"
        ratio = (val - lo) / max(ref - lo, 1.0)
        score = _clamp(45.0 + ratio * 18.0)
        impact = (
            f"目前 EPS 為 {val:.2f} 元，雖仍在歷史區間內但略低於參考均值 {ref:.1f} 元，"
            "對當前股價屬中性偏保守影響，股價上攻需仰賴營收與毛利率回溫帶動。"
        )
    else:
        status = "偏低"
        score = _clamp(25.0 + (val / max(lo, 1.0)) * 18.0)
        impact = (
            f"目前 EPS 僅 {val:.2f} 元，低於參考區間下緣 {lo:.1f} 元，"
            "獲利動能落後歷史水準，對當前股價具壓抑效果，反彈空間受限。"
        )

    return MetricAnalysis(
        key="eps",
        label="每股盈餘 (EPS)",
        value=val,
        unit="元",
        reference_value=ref,
        reference_low=lo,
        reference_high=hi,
        status=status,
        score=score,
        market_reference=market_ref,
        high_low_meaning=high_low,
        price_impact=impact,
    )


def _analyze_gross_margin(
    quote: QuoteSnapshot, raw: RawFinancialMetrics, bm: dict
) -> MetricAnalysis:
    if quote.is_etf:
        return MetricAnalysis(
            key="gross_margin",
            label="毛利率 (Gross Margin)",
            value=None,
            unit="%",
            reference_value=None,
            reference_low=None,
            reference_high=None,
            status="不適用",
            score=50.0,
            market_reference=bm["label"],
            high_low_meaning=(
                "對企業而言，毛利率過高代表產品具備定價權與技術護城河；毛利率過低代表同業殺價競爭或原物料成本攀升。"
                "ETF 並無實體製造毛利率，應改以追蹤誤差、內扣費用與市場動能衡量。"
            ),
            price_impact=(
                f"{quote.symbol} {quote.name} 為 ETF，毛利率不直接參與計分（維持中性 50 分），"
                "股價波動主要受大盤資金流向與成分股整體獲利前景驅動。"
            ),
        )

    val = raw.gross_margin
    ref, lo, hi = float(bm["ref"]), float(bm["low"]), float(bm["high"])
    market_ref = f"{bm['label']}（參考均值 {ref:.1f}%，歷史區間 {lo:.1f}%~{hi:.1f}%）"
    high_low = (
        f"毛利率過高（高於 {hi:.1f}%）代表公司擁有高度技術領先、產品組合優化或強大定價權，但須留意競爭者切入或產能擴充折舊攤提的影響；"
        f"毛利率過低（低於 {lo:.1f}%）代表報價承壓、產能利用率下滑或成本結構惡化，將直接侵蝕營業利益。"
    )

    if val is None:
        return MetricAnalysis(
            key="gross_margin",
            label="毛利率 (Gross Margin)",
            value=None,
            unit="%",
            reference_value=ref,
            reference_low=lo,
            reference_high=hi,
            status="資料缺漏",
            score=50.0,
            market_reference=market_ref,
            high_low_meaning=high_low,
            price_impact="目前暫未取得最新季度毛利率，暫以中性評估，建議查閱最新法說會簡報確認毛利率財測指引。",
        )

    if val >= hi:
        status: MetricStatus = "偏高"
        score = 88.0
        impact = (
            f"最新毛利率達 {val:.2f}%，超越參考上緣 {hi:.1f}%，"
            "顯示產品組合與定價能力極具優勢，對當前股價屬強烈正面催化，有利法人上修獲利預估。"
        )
    elif val >= ref:
        status = "合理"
        ratio = (val - ref) / max(hi - ref, 1.0)
        score = _clamp(65.0 + ratio * 20.0)
        impact = (
            f"最新毛利率為 {val:.2f}%，優於市場參考值 {ref:.1f}%，"
            "獲利體質穩健，對當前股價提供正向支撐並降低大盤回檔時的下修幅度。"
        )
    elif val >= lo:
        status = "合理"
        ratio = (val - lo) / max(ref - lo, 1.0)
        score = _clamp(46.0 + ratio * 17.0)
        impact = (
            f"最新毛利率為 {val:.2f}%，位於歷史區間下緣至均值之間（參考值 {ref:.1f}%），"
            "顯示成本或產品組合略有壓力，對當前股價影響偏中性觀望。"
        )
    else:
        status = "偏低"
        score = _clamp(22.0 + max(0.0, val / max(lo, 1.0)) * 20.0)
        impact = (
            f"最新毛利率降至 {val:.2f}%，跌破參考下緣 {lo:.1f}%，"
            "反映獲利能力與競爭力受壓，對當前股價具明顯利空壓力，易引發法人下調評等。"
        )

    return MetricAnalysis(
        key="gross_margin",
        label="毛利率 (Gross Margin)",
        value=val,
        unit="%",
        reference_value=ref,
        reference_low=lo,
        reference_high=hi,
        status=status,
        score=score,
        market_reference=market_ref,
        high_low_meaning=high_low,
        price_impact=impact,
    )


def _analyze_pe_ratio(
    quote: QuoteSnapshot, raw: RawFinancialMetrics, bm: dict
) -> MetricAnalysis:
    val = raw.pe_ratio
    ref, lo, hi = float(bm["ref"]), float(bm["low"]), float(bm["high"])
    market_ref = f"{bm['label']}（合理中位數 {ref:.1f} 倍，歷史區間 {lo:.1f}~{hi:.1f} 倍）"
    high_low = (
        f"本益比過高（高於 {hi:.1f} 倍）代表市場已高度定價未來成長預期，估值溢價偏高，一旦財報或展望不如預期將面臨劇烈估值修正（殺估值）；"
        f"本益比過低（低於 {lo:.1f} 倍）可能代表股價遭市場低估具備安全邊際，但也可能是產業步入景氣反轉的「價值陷阱」。"
    )

    if val is None or val <= 0:
        extra = (
            "槓桿型/特定 ETF 常無公開本益比報價，建議以大盤位階與報酬動能綜合研判。"
            if quote.is_etf
            else "可能因公司近期虧損或資料尚未更新，無法以本益比衡量估值，須高度留意基本面風險。"
        )
        return MetricAnalysis(
            key="pe_ratio",
            label="本益比 (P/E Ratio)",
            value=val,
            unit="倍",
            reference_value=ref,
            reference_low=lo,
            reference_high=hi,
            status="資料缺漏" if val is None else "偏低",
            score=50.0 if quote.is_etf else (25.0 if (val is not None and val <= 0) else 50.0),
            market_reference=market_ref,
            high_low_meaning=high_low,
            price_impact=f"目前無有效正值本益比數據（{extra}），對當前股價的估值支撐判斷維持審慎。",
        )

    # For P/E, lower within healthy range = better valuation cushion; very high = valuation risk
    if val <= lo:
        status: MetricStatus = "偏低"
        score = 78.0
        impact = (
            f"目前本益比僅 {val:.2f} 倍，低於歷史區間下緣 {lo:.1f} 倍，"
            "估值處於相對便宜水位，具備下檔防禦與估值修復潛力，若營收無衰退則對股價偏正向。"
        )
    elif val <= ref:
        status = "合理"
        ratio = (ref - val) / max(ref - lo, 1.0)
        score = _clamp(64.0 + ratio * 14.0)
        impact = (
            f"目前本益比為 {val:.2f} 倍，略低於市場參考中位數 {ref:.1f} 倍，"
            "估值合理且具一定安全邊際，對當前股價屬於健康支撐區間。"
        )
    elif val <= hi:
        status = "合理"
        ratio = (hi - val) / max(hi - ref, 1.0)
        score = _clamp(44.0 + ratio * 18.0)
        impact = (
            f"目前本益比為 {val:.2f} 倍，高於歷史中位數 {ref:.1f} 倍但仍在 {hi:.1f} 倍區間內，"
            "反映市場給予成長溢價，股價續漲需仰賴未來獲利持續超預期來消化估值。"
        )
    else:
        status = "偏高"
        overshoot = min((val - hi) / max(hi, 1.0), 1.0)
        score = _clamp(38.0 - overshoot * 20.0)
        impact = (
            f"目前本益比達 {val:.2f} 倍，已明顯高於歷史區間上緣 {hi:.1f} 倍，"
            "短線估值過熱風險升高，對當前股價形成追高阻力，遇市場利空易出現較大震盪回檔。"
        )

    return MetricAnalysis(
        key="pe_ratio",
        label="本益比 (P/E Ratio)",
        value=val,
        unit="倍",
        reference_value=ref,
        reference_low=lo,
        reference_high=hi,
        status=status,
        score=score,
        market_reference=market_ref,
        high_low_meaning=high_low,
        price_impact=impact,
    )


def _analyze_yoy(
    quote: QuoteSnapshot, raw: RawFinancialMetrics, bm: dict
) -> MetricAnalysis:
    val = raw.revenue_yoy
    ref, lo, hi = float(bm["ref"]), float(bm["low"]), float(bm["high"])
    label = raw.yoy_label
    market_ref = f"{bm['label']}（基準值 {ref:.1f}%，觀察區間 {lo:.1f}%~{hi:.1f}%）"
    if quote.is_etf:
        high_low = (
            f"近一年報酬率過高（高於 {hi:.1f}%）代表大盤處於強勢多頭段，動能充沛但也須防範乖離過大後的獲利了結賣壓；"
            f"近一年報酬率過低（低於 {lo:.1f}%）代表市場處於空頭或整理循環，雖具長線布局價值但短線趨勢偏弱。"
        )
    else:
        high_low = (
            f"營收年增率 (YoY) 過高（高於 {hi:.1f}%）代表公司處於爆發成長或新產品放量循環，能有效推升估值；"
            f"營收年增率過低（低於 {lo:.1f}% 甚至負成長）代表終端需求降溫、市佔流失或庫存調整，容易引發獲利下修。"
        )

    if val is None:
        return MetricAnalysis(
            key="revenue_yoy",
            label=label,
            value=None,
            unit="%",
            reference_value=ref,
            reference_low=lo,
            reference_high=hi,
            status="資料缺漏",
            score=50.0,
            market_reference=market_ref,
            high_low_meaning=high_low,
            price_impact="目前暫無最新 YoY 數據，無法確認年度成長斜率，對股價影響暫列中性。",
        )

    if val >= hi:
        status: MetricStatus = "偏高"
        score = 88.0
        impact = (
            f"目前 {label} 達 {val:+.2f}%，大幅超越市場參考基準 {ref:.1f}%，"
            "顯示年度成長動能極為強勁，對當前股價具顯著推升效果。"
        )
    elif val >= ref:
        status = "合理"
        ratio = (val - ref) / max(hi - ref, 1.0)
        score = _clamp(66.0 + ratio * 18.0)
        impact = (
            f"目前 {label} 為 {val:+.2f}%，優於市場參考值 {ref:.1f}%，"
            "成長趨勢明確，對當前股價提供穩定正向動能。"
        )
    elif val >= lo:
        status = "合理"
        ratio = (val - lo) / max(ref - lo, 1.0)
        score = _clamp(45.0 + ratio * 19.0)
        impact = (
            f"目前 {label} 為 {val:+.2f}%，低於參考基準 {ref:.1f}% 但尚未跌破下緣 {lo:.1f}%，"
            "成長力度溫和偏緩，對當前股價影響偏向區間整理。"
        )
    else:
        status = "偏低"
        deficit = min((lo - val) / 25.0, 1.0)
        score = _clamp(35.0 - deficit * 22.0)
        impact = (
            f"目前 {label} 僅 {val:+.2f}%，跌破觀察下緣 {lo:.1f}%，"
            "反映年度動能明顯衰退，對當前股價構成實質下檔壓力。"
        )

    return MetricAnalysis(
        key="revenue_yoy",
        label=label,
        value=val,
        unit="%",
        reference_value=ref,
        reference_low=lo,
        reference_high=hi,
        status=status,
        score=score,
        market_reference=market_ref,
        high_low_meaning=high_low,
        price_impact=impact,
    )


def _analyze_qoq(
    quote: QuoteSnapshot, raw: RawFinancialMetrics, bm: dict
) -> MetricAnalysis:
    val = raw.revenue_qoq
    ref, lo, hi = float(bm["ref"]), float(bm["low"]), float(bm["high"])
    label = raw.qoq_label
    market_ref = f"{bm['label']}（基準值 {ref:.1f}%，觀察區間 {lo:.1f}%~{hi:.1f}%）"
    if quote.is_etf:
        high_low = (
            f"近一季報酬率過高（高於 {hi:.1f}%）代表短中期資金流入加速、趨勢強勁，但也伴隨短線技術面過熱與震盪放大；"
            f"近一季報酬率過低（低於 {lo:.1f}%）代表短期賣壓沉重、動能轉弱，須防範趨勢延續下跌。"
        )
    else:
        high_low = (
            f"營收季增率 (QoQ) 過高（高於 {hi:.1f}%）代表單季拉貨強勁或旺季效應顯著，短線易吸引動能買盤；"
            f"營收季增率過低（低於 {lo:.1f}%）代表營運步入淡季、急單消退或訂單遞延，短線股價易面臨回吐壓力。"
        )

    if val is None:
        return MetricAnalysis(
            key="revenue_qoq",
            label=label,
            value=None,
            unit="%",
            reference_value=ref,
            reference_low=lo,
            reference_high=hi,
            status="資料缺漏",
            score=50.0,
            market_reference=market_ref,
            high_low_meaning=high_low,
            price_impact="目前暫無最新季度 QoQ 數據，短期動能方向暫列中性。",
        )

    if val >= hi:
        status: MetricStatus = "偏高"
        score = 84.0
        impact = (
            f"目前 {label} 達 {val:+.2f}%，高於參考上緣 {hi:.1f}%，"
            "短期動能強勁加速，對當前股價具正向催化作用。"
        )
    elif val >= ref:
        status = "合理"
        ratio = (val - ref) / max(hi - ref, 1.0)
        score = _clamp(62.0 + ratio * 18.0)
        impact = (
            f"目前 {label} 為 {val:+.2f}%，優於季度基準 {ref:.1f}%，"
            "顯示營運呈現逐季升溫態勢，有利當前股價維持多頭結構。"
        )
    elif val >= lo:
        status = "合理"
        ratio = (val - lo) / max(ref - lo, 1.0)
        score = _clamp(44.0 + ratio * 17.0)
        impact = (
            f"目前 {label} 為 {val:+.2f}%，略低於基準 {ref:.1f}% 但仍在正常波動區間內，"
            "對當前股價影響中性，需觀察下季動能是否重拾成長。"
        )
    else:
        status = "偏低"
        deficit = min((lo - val) / 20.0, 1.0)
        score = _clamp(34.0 - deficit * 20.0)
        impact = (
            f"目前 {label} 滑落至 {val:+.2f}%，低於觀察下緣 {lo:.1f}%，"
            "顯示短期動能轉弱，對當前股價造成短線承壓與修正風險。"
        )

    return MetricAnalysis(
        key="revenue_qoq",
        label=label,
        value=val,
        unit="%",
        reference_value=ref,
        reference_low=lo,
        reference_high=hi,
        status=status,
        score=score,
        market_reference=market_ref,
        high_low_meaning=high_low,
        price_impact=impact,
    )
