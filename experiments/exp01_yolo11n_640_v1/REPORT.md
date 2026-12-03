# 實驗紀錄：`exp01_yolo11n_640_v1`（初次基準線 Baseline）

- **實驗日期**：2026-12-02
- **實驗目標**：驗證以 50 支多樣化短片段（498 張圖）微調超輕量 2 類影片字卡偵測器（`0: title_card`、`1: burned_subtitle`）的可行性，建立後續架構與資料擴充的對照基準線。

---

## 1. 資料集組成（`yolo_dataset_v1`）
- **來源批次**：`datasets/batches/2026-12-02`（5 類各 10 支獨立頻道，每支 20 秒 720p，0.5fps 抽幀）
- **預標註流程**：Apple Vision OCR 初篩（336 候選 ＋ 162 無字負樣本）→ Gemini Vision 雙類預標註 → 人工 Canvas 微調修正
- **切分策略**：嚴格按 `video_id` 分層 80/20 切分（Train 與 Val **0 部影片重疊**，完整名單見 `config/split_manifest.json`）

| 切分 | 獨立頻道數 | 圖片數 | `0: title_card` 框數 | `1: burned_subtitle` 框數 | 空白負樣本 |
| --- | --- | --- | --- | --- | --- |
| **Train** | 40 | 398 | 265 | 122 | 168 |
| **Val（未見過頻道）** | 10 | 100 | 78 | 34 | 33 |

---

## 2. 模型與訓練設定
- **架構與權重**：`YOLO11n`（`yolo11n.pt`，2.60M 參數，6.4 GFLOPs，Ultralytics AGPL-3.0）
- **硬體環境**：Apple M2 Pro（16GB），PyTorch 2.15.0 MPS，Ultralytics 8.4.225
- **關鍵超參數**（完整參數見 `config/args.yaml`）：
  - `imgsz = 640`, `batch = 16`, `epochs = 80`, `patience = 20`
  - `fliplr = 0.0`, `flipud = 0.0`（關閉左右／上下翻轉以保留文字方向與底部字幕空間先驗）
  - `degrees = 5.0`, `mosaic = 0.8`
- **實際收斂**：第 **29 Epoch** 達最佳驗證權重，第 **49 Epoch** 觸發 Early Stopping 結束（每 epoch 約 15 秒）。

---

## 3. 驗證集指標與邊緣推論效能

| 類別 | Images | Instances | Precision | Recall | `mAP@50` | `mAP@50-95` |
| --- | --- | --- | --- | --- | --- | --- |
| **All** | 100 | 112 | **0.615** | **0.649** | **0.6313** | **0.3472** |
| `0: title_card` | 51 | 78 | 0.544 | 0.659 | 0.568 | 0.335 |
| `1: burned_subtitle` | 34 | 34 | 0.685 | 0.640 | 0.694 | 0.360 |

- **匯出體積**：`weights/best.pt`（**5.23 MB**）、`weights/best.onnx`（**10.17 MB**，opset 17 + onnxslim）
- **推論速度**：
  - M2 Pro PyTorch MPS：**3.7 ms / 張**（~270 FPS）
  - M2 Pro 純 CPU ONNX Runtime：**43.7 ms / 張**（498 張共 21.75 秒）

### ONNX 模型 vs. Gemini+人工標註（Val 100 張，IoU ≥ 0.45）

| 信心度門檻 | 完全吻合張數 | 框＆類皆對 | 類別不同 | YOLO 漏抓 | YOLO 多抓（FP） |
| --- | --- | --- | --- | --- | --- |
| `conf ≥ 0.30` | 41 / 100 | 79 | 7 | 26 | 66 |
| `conf ≥ 0.40` | 43 / 100 | 68 | 5 | 39 | 43 |
| `conf ≥ 0.50` | 44 / 100 | 60 | 2 | 50 | 27 |

*(對照 Train 398 張在 `conf ≥ 0.40` 時完全吻合達 317/398 = 80%，呈現典型的小樣本泛化落差。)*

---

## 4. 質化觀察與錯誤案例歸納

1. **意外驚喜（超越 Apple Vision OCR）**：
   - `kr_vlog_food__kpO62sE6YPI__f03.jpg` 當初因 Apple Vision 漏辨識而被歸入 `negatives/`（GT 為空），但 YOLO11n 在未見過該頻道的情況下成功偵測到底部字幕。代表 `negatives/` 內存在「髒負樣本」需清理。
2. **長條文字被重疊框成多塊（NMS 門檻問題）**：
   - 同上案例 `kpO62sE6YPI__f03.jpg`，同一條長字幕分別觸發左半框與右半框（IoU = `0.453 < 0.50`），標準 NMS 未抑制；可透過 `agnostic_nms=True` ＋ 同排重疊框合併（Union Merge）後處理改善，或改採免 NMS 的 Transformer 架構（RF-DETR）。
3. **不規則 L 型滿版巨字切掉邊角**：
   - `shorts_vertical__zdWw52k1BQM__f09.jpg` 佔滿全螢幕的三行左對齊大字（第二行較短、第三行凸出至右下角），模型把右邊界卡在第二行尾端，漏掉右下角「`ない`」。源於訓練集少見滿版巨字、多行 L 型單框標註不易回歸，以及小 CNN 局部感受野限制。
4. **商品瓶身／自然場景文字誤報**：
   - `val_batch0_pred.jpg` 中沐浴乳瓶身英文字被誤判成 `title_card (0.4)`，拉低 `title_card` Precision（`0.544`）。需要補充更多含商品、招牌、衣物文字的硬負樣本。
5. **類別混淆**：
   - 混淆矩陣顯示 26% 的 `burned_subtitle` 被誤判成 `title_card`（訓練集 `burned_subtitle` 僅 122 框，樣本偏少）。

---

## 5. 下一步實驗方向（`exp02+`）
1. **清理髒負樣本**：用 `exp01` 模型回掃 `2026-12-02/frames/negatives/`，把漏抓的真字卡移回 `candidates/` 補標。
2. **架構／解析度 A/B 對照**：在同一份乾淨 `v1` 資料集上測試 **`RF-DETR Nano`（Apache-2.0、免 NMS、DINOv2）** 與 **`YOLO11s @ imgsz=960`**。
3. **資料集升級 `v2`**：混入程式生成的 **HTML/CSS 像素級 0 誤差合成字卡**（補強 `mAP@50-95` 與滿版大字）＋ 追加新日期真實頻道（目標 100+ 獨立頻道、補齊硬字幕與場景雜字負樣本）。

---

## 6. 檔案索引
- 結構化指標：`metrics.json`
- 訓練設定與資料切分：`config/args.yaml`、`config/split_manifest.json`
- 訓練日誌與逐 Epoch 曲線數據：`logs/train.log`、`logs/results.csv`
- 圖表與驗證預測圖：`charts/`（`results.png`、`confusion_matrix_normalized.png`、`val_batch*_pred.jpg` 等）
- 全批 498 張 ONNX 對比明細：`compare/yolo_v1_compare.json`
- 模型權重：`weights/best.pt`、`weights/best.onnx`
