# Luma-OCR

> 專為影片畫面文字打造的**輕量級邊緣偵測模型與資料訓練管線**——毫秒級區分影片內的**剪輯字卡／花字（`title_card`）**與**內嵌硬字幕（`burned_subtitle`）**，為 [Kuro](https://github.com/bryanlin16899/Kuro) 等影片翻譯播放器提供低成本、高精準的 Stage-1 畫面文字定位。

## 為什麼需要 Luma-OCR？

通用 OCR 或大型視覺模型（VLM）直接掃整部影片既慢又貴，而且難以區分「應該翻譯覆蓋的標題卡／步驟解說／綜藝花字」與「會跟語音軟字幕打架的畫面硬字幕」。

**Luma-OCR** 專注解決 **2-Class 影片編輯文字定位**：
- `0: title_card` — 標題卡、章節卡、重點提示、步驟解說、綜藝花字、螢幕標註。
- `1: burned_subtitle` — 創作者預先燒進畫面的口語硬字幕（預設可過濾，避免雙層字幕重疊；無聲 Vlog 則可選擇保留）。

匯出的 ONNX 模型僅 **10.17 MB**，在 Apple M2 Pro CPU 上單張推論僅 **~38.7 ms**，可當作 VLM 翻譯前的超快守門員。

---

## 實驗排行榜

統一以 `yolo_dataset_v2` 的 **20 個未見頻道（198 張純真實影格）** 為驗證基準：

| 實驗編號 | 日期 | 模型架構 | 輸入尺寸 | 訓練集 | `v2` Val `mAP@50` | `v2` Val `mAP@50-95` | `title_card` AP50 | `burned_subtitle` AP50 | ONNX CPU | 報告 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01_yolo11n_640_v1` | 2026-12-02 | YOLO11n | 640 | 398 張 | 0.415 | 0.213 | 0.463 | 0.367 | ~39 ms | [REPORT](./experiments/exp01_yolo11n_640_v1/REPORT.md) |
| **`exp02_yolo11n_640_v2`** | 2026-12-03 | YOLO11n | 640 | 1,400 張 | **0.532 (+28%)** | **0.334 (+57%)** | **0.476** | **0.587 (+60%)** | **38.7 ms** | [REPORT](./experiments/exp02_yolo11n_640_v2/REPORT.md) |

更多實驗細節與視覺化曲線見 [`experiments/README.md`](./experiments/README.md)。

---

## 專案結構

```text
Luma-OCR/
├── scripts/
│   ├── collect_clips.py          # 日期批次 yt-dlp 20 秒片段蒐集（跨批次頻道去重）
│   ├── filter_frames_ocr.swift   # macOS Apple Vision 原生 OCR 候選／負樣本分流
│   ├── prelabel_yolo.py          # Gemini Vision 兩類別自動預標註（支援斷點續跑）
│   ├── generate_synth_batch.py   # Pillow + macOS CJK/Latin 0 像素誤差合成字卡產生器
│   ├── review_server.py          # HTML5 <canvas> 互動標註修正與 v1/v2 對照檢視器
│   ├── build_yolo_dataset.py     # Video-level 嚴格防洩漏 80/20 Train/Val 打包腳本
│   ├── train_local_mps.py        # Apple Silicon MPS 本機訓練 + ONNX opset-17 匯出
│   ├── run_train_local.sh        # 一鍵建立 venv 並啟動本機 MPS 訓練
│   ├── compare_yolo_vs_gemini.py # 模型與預標註結果對照
│   ├── build_exp02_compare.py    # 跨實驗 Val 3-way 對照資料產生器
│   └── serve_onnx.py             # 本機 HTTP ONNX 推論服務（直接對接 Kuro）
├── experiments/                  # 歷次實驗設定、切分清單、評估指標、圖表與報告
├── batches/                      # (gitignored) 原始影片片段、抽幀與標註批次
├── exports/                      # (gitignored) 匯出資料集與模型權重
└── runs/                         # (gitignored) 訓練暫存日誌與檢查點
```

---

## 快速開始：啟動本機 ONNX 推論服務（對接 Kuro）

1. 建立 Python 3.12 虛擬環境並安裝依賴：
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. 啟動 HTTP 偵測服務（預設自動載入最新的 `exp02` `best.onnx`）：
   ```bash
   .venv/bin/python scripts/serve_onnx.py --port 8787
   # 或指定任意自訓練 ONNX / PT 權重：
   .venv/bin/python scripts/serve_onnx.py --model /path/to/best.onnx --port 8787
   ```
3. 測試端點：
   ```bash
   curl http://127.0.0.1:8787/health
   ```
4. 在 **Kuro** 中將 `screenText` 設定為：
   ```ts
   {
     detectorProvider: "custom-http",
     detectorEndpointUrl: "http://127.0.0.1:8787/detect",
     confidenceThreshold: 0.35,
     excludeBurnedSubtitles: true,
   }
   ```

### HTTP API 規格

- `GET /health` → `{ "ok": true, "service": "Luma-OCR", "model": "best.onnx", "classes": ["title_card", "burned_subtitle"] }`
- `POST /detect`
  - Request：`{ "imageBase64": "<jpeg/png base64>", "confidence": 0.35 }`
  - Response：`{ "model": "best.onnx", "inferenceMs": 38.4, "regions": [{ "label": "title_card", "confidence": 0.87, "ymin": 120.5, "xmin": 80.0, "ymax": 260.0, "xmax": 920.0 }] }`（座標為 `0..1000` 正規化）

---

## 資料與訓練管線

```bash
# 1. 蒐集多語系影片 20 秒片段並抽幀（自動跨批次去重頻道）
python3 scripts/collect_clips.py --batch 2026-12-03 --profile v2

# 2. 使用 macOS Apple Vision 初篩有字／無字影格
swift scripts/filter_frames_ocr.swift batches/2026-12-03

# 3. Gemini Vision 兩類別預標註（需設定 GEMINI_API_KEY）
GEMINI_API_KEY=... python3 scripts/prelabel_yolo.py --batch 2026-12-03

# 4. （選用）以真實無字背景合成 0 像素誤差字卡與硬字幕（僅注入 Train）
python3 scripts/generate_synth_batch.py --batch 2026-12-03_synth --count 600

# 5. 開啟瀏覽器互動式 Canvas 校對與微調標註框
python3 scripts/review_server.py --batch 2026-12-03 --port 8765

# 6. 打包嚴格按 video_id 防洩漏切分的 YOLO 資料集
python3 scripts/build_yolo_dataset.py --all --out yolo_dataset_v3

# 7. 在 Apple Silicon (MPS) 上一鍵訓練並匯出 ONNX
./scripts/run_train_local.sh yolo_dataset_v3 luma_yolo11n_v3 80 640 16
```

---

## 路線圖（Roadmap）

- [x] `exp01`：YOLO11n 640 基線（398 張真實資料）
- [x] `exp02`：擴充至 800 張真實資料 + 600 張真實背景合成字卡 + Dirty Negative 撈回（`mAP@50-95` +57%）
- [x] `serve_onnx.py`：標準 HTTP ONNX 推論端點，無縫對接 Kuro
- [ ] `exp03`：鎖定固定 Hold-out Benchmark Val，探索 **RF-DETR Nano（Apache-2.0）** 或更高解析度（960px）模型
- [ ] Rust `ort` 原生內嵌推論整合進 Kuro（零 Python 依賴）

## 授權說明

- 本儲存庫的資料管線、合成器、標註工具與推論服務程式碼採用 [MIT License](./LICENSE)。
- **模型權重注意事項**：`exp01` 與 `exp02` 係基於 Ultralytics YOLO11 訓練，依上游條款受 **AGPL-3.0** 規範；後續規劃引入 **RF-DETR / RT-DETR（Apache-2.0）** 以提供完全商用友善的權重選項。
