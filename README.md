# 台股 24 小時量化監控儀表板 (TW Stock 24H Quant Monitor)

具備即時行情與財報健診、過去 24 小時財經新聞與法說會摘要情緒分析、嚴格三段式指標解讀，以及 60% 財報基本面 ＋ 40% 新聞情緒面加權決策引擎的全端網頁應用程式。

## 核心功能
1. **股票監控清單 (Watchlist)**：預設帶入 `2330`（台積電）、`2454`（聯發科）、`3008`（大立光）、`0050`（元大台灣50）、`00631L`（元大台灣50正2），支援隨時新增/刪除任何台股上市櫃代號與 ETF，並持久化於 SQLite。
2. **即時資訊流 (News Feed)**：整合 Google News RSS 與鉅亨網（cnyes）抓取過去 24 小時財經新聞、專家觀點與近 30 日法說會/季報摘要，自動標記情緒（`利多` / `利空` / `中立`）與關鍵詞。
3. **財報健診面板 (Financial Health)**：串接 TWSE OpenAPI 與 Yahoo Finance 提取最新 EPS、毛利率、本益比、YoY、QoQ，與歷史參考區間視覺化對比，並對每一項數據強制輸出：
   - **市場參考值**
   - **該數值過高或過低代表的意義**
   - **該數據目前的表現對當前股價的潛在影響**
4. **決策建議區 (Actionable Insights)**：以財報基本面 60% ＋ 新聞情緒面 40% 量化計分，輸出客觀建議（`強力買進`、`分批建倉`、`觀望`、`減碼`、`清倉`）與支撐此決策的**三個核心證據**。
5. **24 小時背景自動監控排程**：內建背景定時巡檢器（可調週期 1~60 分鐘）與手動即時重跑四步驟流程。

## 啟動方式

### 一鍵啟動（FastAPI 直接提供 API 與已編譯之 React 前端）
```powershell
cd C:\Users\ben99\tw-stock-monitor\backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
開啟瀏覽器前往 `http://127.0.0.1:8000`。

### 開發模式（前後端熱重載）
```powershell
# Terminal 1: Backend
cd C:\Users\ben99\tw-stock-monitor\backend
uv run uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend
cd C:\Users\ben99\tw-stock-monitor\frontend
npm run dev
```

## 測試指令
```powershell
# Backend 單元與 API 整合測試
cd C:\Users\ben99\tw-stock-monitor\backend
uv run pytest -v

# Frontend 型別檢查與建置
cd C:\Users\ben99\tw-stock-monitor\frontend
npm run build
```

## 免費雲端部署（筆電關機也能用手機開）

專案根目錄已內建多階段 `Dockerfile` 與 `render.yaml`，支援直接部署至 **Render（免費方案）** 或 **Google Cloud Run**：

### 方式 A：Render 免費方案（最簡單）
1. 將 `tw-stock-monitor` 資料夾上傳到你的 GitHub 儲存庫（公開或私人皆可）。
2. 前往 [https://render.com](https://render.com) 用 GitHub 登入 → 點選 **New + → Blueprint**（或 **Web Service**）。
3. 選擇你的 `tw-stock-monitor` 儲存庫 → 確認偵測到 `render.yaml` / `Dockerfile` 與 `Free` 方案 → 點選 **Deploy**。
4. 約 3～5 分鐘建置完成後，即會獲得一個永久的 `https://tw-stock-monitor-xxxx.onrender.com` 網址，手機與電腦皆可隨時開啟。

### 方式 B：Google Cloud Run
```powershell
gcloud run deploy tw-stock-monitor --source C:\Users\ben99\tw-stock-monitor --region asia-east1 --allow-unauthenticated
```
