#!/usr/bin/env python3
"""
Step 2: Semi-automatic 2-class YOLO pre-labeling using Gemini Vision.
Classes:
  0: title_card       (on-screen title cards, corner headers, slides, labels, telops)
  1: burned_subtitle  (creator burned-in spoken-dialogue subtitles)

Also writes empty .txt files for negative frames and generates an interactive
local HTML gallery (`prelabels/review.html`) for Step 3 visual inspection.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import html
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODELS = [
    "gemini-3.6-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
]

CLASS_NAMES = ["title_card", "burned_subtitle"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

BATCH_SIZE = 6
MAX_WORKERS = 2
BATCH_PACING_SEC = 2.5

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "detections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "imageIndex": {"type": "INTEGER"},
                    "label": {"type": "STRING", "enum": ["title_card", "burned_subtitle"]},
                    "ymin": {"type": "INTEGER"},
                    "xmin": {"type": "INTEGER"},
                    "ymax": {"type": "INTEGER"},
                    "xmax": {"type": "INTEGER"},
                    "text": {"type": "STRING"},
                },
                "required": ["imageIndex", "label", "ymin", "xmin", "ymax", "xmax"],
            },
        }
    },
    "required": ["detections"],
}

SYSTEM_INSTRUCTION = """You are an expert computer-vision dataset annotator labeling video frames for a 2-class object detector.
Detect ONLY post-produced on-screen editorial text overlays and classify each box into exactly one of two classes:

1. "title_card":
   - Section/chapter title cards, top-left/top-right topic tags, corner badges with explanatory text
   - Presentation slide headings, bullet blocks, diagram/chart labels, callout boxes, code/spec boxes
   - Recipe ingredient lists, step headers, tutorial tips, expressive variety-show telops/reactions
   - Lower-third speaker name/title banners or informational callouts

2. "burned_subtitle":
   - Creator burned-in spoken-dialogue subtitles (typically bottom-center 1-2 lines synced to speech, or center-lower dynamic speech captions in vertical Shorts/Reels)

STRICT EXCLUSIONS (do NOT label these):
- Channel watermarks, channel logos, subscribe buttons, "@username" social handles
- Natural scene text in the real world (street signs, storefront signs, clothing text, skateboard/product brand logos, book spines, background posters)
- Tiny video player timestamps, UI chrome, or illegible background text

BOXING RULES:
- Group multi-line text belonging to the SAME title card, slide bullet block, or 2-line subtitle into ONE tight bounding box.
- Coordinates MUST be integers on a 0..1000 normalized scale (0=top/left, 1000=bottom/right), tightly wrapping the text (and card plate if boxed).
- If an image contains NO valid title_card or burned_subtitle, emit zero detections for that imageIndex.
- Output strictly matching the JSON schema.
"""


def resolve_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    secrets_env = os.environ.get("LUMA_SECRETS_FILE", "").strip()
    if secrets_env:
        secrets_path = Path(secrets_env).expanduser()
        if secrets_path.is_file():
            try:
                data = json.loads(secrets_path.read_text(encoding="utf-8"))
                key = str(data.get("gemini") or "").strip()
                if key:
                    return key
            except Exception:
                pass
    return ""


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    iy1 = max(a[0], b[0])
    ix1 = max(a[1], b[1])
    iy2 = min(a[2], b[2])
    ix2 = min(a[3], b[3])
    ih = max(0, iy2 - iy1)
    iw = max(0, ix2 - ix1)
    inter = ih * iw
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def call_gemini_batch(
    api_key: str,
    images: list[tuple[int, Path]],
) -> dict[int, list[dict[str, Any]]]:
    parts: list[dict[str, Any]] = [
        {
            "text": (
                f"Annotate the following {len(images)} video frames. "
                "Return detections with the exact matching imageIndex."
            )
        }
    ]
    valid_indices: set[int] = set()
    for idx, img_path in images:
        valid_indices.add(idx)
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        parts.append({"text": f"imageIndex={idx} ({img_path.name}):"})
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    body = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for model in GEMINI_MODELS:
        endpoint = f"{GEMINI_API_BASE}/{model}:generateContent"
        for attempt in range(2):
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                text = (
                    raw.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                parsed = json.loads(text)
                per_image: dict[int, list[dict[str, Any]]] = {i: [] for i in valid_indices}

                for item in parsed.get("detections") or []:
                    if not isinstance(item, dict):
                        continue
                    img_idx = item.get("imageIndex")
                    if not isinstance(img_idx, int) or img_idx not in valid_indices:
                        continue
                    label = item.get("label")
                    if label not in CLASS_TO_ID:
                        continue
                    try:
                        y1 = int(round(float(item["ymin"])))
                        x1 = int(round(float(item["xmin"])))
                        y2 = int(round(float(item["ymax"])))
                        x2 = int(round(float(item["xmax"])))
                    except Exception:
                        continue
                    ymin = max(0, min(1000, min(y1, y2)))
                    ymax = max(0, min(1000, max(y1, y2)))
                    xmin = max(0, min(1000, min(x1, x2)))
                    xmax = max(0, min(1000, max(x1, x2)))
                    if ymax - ymin < 12 or xmax - xmin < 15:
                        continue

                    box_tuple = (ymin, xmin, ymax, xmax)
                    dup = any(
                        d["label"] == label
                        and box_iou(
                            (d["ymin"], d["xmin"], d["ymax"], d["xmax"]), box_tuple
                        )
                        >= 0.65
                        for d in per_image[img_idx]
                    )
                    if dup:
                        continue

                    per_image[img_idx].append(
                        {
                            "label": label,
                            "class_id": CLASS_TO_ID[label],
                            "ymin": ymin,
                            "xmin": xmin,
                            "ymax": ymax,
                            "xmax": xmax,
                            "text": str(item.get("text") or "").strip()[:120],
                        }
                    )

                return per_image
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")[:220]
                last_err = RuntimeError(f"HTTP {e.code} ({model}): {err_body}")
                if e.code in (400, 403):
                    raise last_err
                if e.code == 404:
                    break
                if e.code == 429:
                    time.sleep(12.0 if attempt == 0 else 20.0)
                elif attempt == 0:
                    time.sleep(2.0)
            except Exception as e:
                last_err = e
                if attempt == 0:
                    time.sleep(1.5)

    raise last_err or RuntimeError("Gemini pre-labeling request failed")


def write_yolo_label_file(label_path: Path, detections: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for d in detections:
        cx = (d["xmin"] + d["xmax"]) / 2000.0
        cy = (d["ymin"] + d["ymax"]) / 2000.0
        w = (d["xmax"] - d["xmin"]) / 1000.0
        h = (d["ymax"] - d["ymin"]) / 1000.0
        lines.append(f"{d['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_yolo_label_file(label_path: Path) -> list[dict[str, Any]]:
    if not label_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        if cid < 0 or cid >= len(CLASS_NAMES):
            continue
        xmin = max(0, min(1000, int(round((cx - w / 2.0) * 1000))))
        xmax = max(0, min(1000, int(round((cx + w / 2.0) * 1000))))
        ymin = max(0, min(1000, int(round((cy - h / 2.0) * 1000))))
        ymax = max(0, min(1000, int(round((cy + h / 2.0) * 1000))))
        out.append(
            {
                "label": CLASS_NAMES[cid],
                "class_id": cid,
                "ymin": ymin,
                "xmin": xmin,
                "ymax": ymax,
                "xmax": xmax,
                "text": "",
            }
        )
    return out


def generate_review_html(batch_dir: Path, prelabels_dir: Path, meta_map: dict[str, list[dict[str, Any]]]) -> Path:
    candidates_dir = batch_dir / "frames" / "candidates"
    negatives_dir = batch_dir / "frames" / "negatives"
    labels_dir = prelabels_dir / "labels"

    items: list[dict[str, Any]] = []

    for img in sorted(candidates_dir.glob("*.jpg")):
        stem = img.stem
        boxes = meta_map.get(img.name)
        if boxes is None:
            boxes = load_yolo_label_file(labels_dir / f"{stem}.txt")
        cat = img.name.split("__")[0]
        items.append(
            {
                "filename": img.name,
                "src": f"../frames/candidates/{img.name}",
                "bucket": "candidates",
                "category": cat,
                "boxes": boxes,
            }
        )

    for img in sorted(negatives_dir.glob("*.jpg")):
        cat = img.name.split("__")[0]
        items.append(
            {
                "filename": img.name,
                "src": f"../frames/negatives/{img.name}",
                "bucket": "negatives",
                "category": cat,
                "boxes": [],
            }
        )

    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    batch_title = html.escape(batch_dir.name)

    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>YOLO 預標註檢視 — {batch_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", sans-serif;
    background: #09090b; color: #f4f4f5;
  }}
  header {{
    position: sticky; top: 0; z-index: 20; background: rgba(9, 9, 11, 0.94);
    backdrop-filter: blur(8px); border-bottom: 1px solid #27272a; padding: 14px 20px;
  }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 16px; font-weight: 600; }}
  .stats {{ font-size: 12px; color: #a1a1aa; display: flex; flex-wrap: wrap; gap: 14px; margin-top: 6px; }}
  .legend {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  .dot.tc {{ background: #22c55e; }}
  .dot.bs {{ background: #f59e0b; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  select, input {{
    background: #18181b; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 10px; font-size: 12px; outline: none;
  }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 14px; padding: 18px 20px 40px;
  }}
  .card {{
    background: #18181b; border: 1px solid #27272a; border-radius: 10px; overflow: hidden;
    cursor: pointer; transition: border-color .15s;
  }}
  .card:hover {{ border-color: #6366f1; }}
  .stage {{ position: relative; width: 100%; background: #000; line-height: 0; }}
  .stage img {{ width: 100%; height: auto; display: block; }}
  .stage svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .meta {{ padding: 8px 10px; font-size: 11px; color: #a1a1aa; display: flex; justify-content: space-between; gap: 8px; }}
  .fname {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #e4e4e7; }}
  .badges {{ display: flex; gap: 5px; flex-shrink: 0; }}
  .badge {{ padding: 1px 6px; border-radius: 4px; font-weight: 600; font-size: 10px; }}
  .badge.tc {{ background: rgba(34,197,94,.18); color: #86efac; }}
  .badge.bs {{ background: rgba(245,158,11,.2); color: #fcd34d; }}
  .badge.none {{ background: #27272a; color: #a1a1aa; }}
  .lightbox {{
    position: fixed; inset: 0; z-index: 50; background: rgba(0,0,0,.9);
    display: none; flex-direction: column; align-items: center; justify-content: center; padding: 20px;
  }}
  .lightbox.open {{ display: flex; }}
  .lb-stage {{ position: relative; max-width: 92vw; max-height: 76vh; line-height: 0; }}
  .lb-stage img {{ max-width: 92vw; max-height: 76vh; display: block; border-radius: 8px; }}
  .lb-stage svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .lb-bar {{
    margin-top: 12px; display: flex; align-items: center; gap: 12px; font-size: 13px; color: #d4d4d8;
    flex-wrap: wrap; justify-content: center;
  }}
  .lb-bar button {{
    background: #27272a; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 12px; cursor: pointer; font-size: 12px;
  }}
  .lb-bar button:hover {{ background: #3f3f46; }}
  .lb-list {{
    margin-top: 8px; max-width: 92vw; max-height: 12vh; overflow-y: auto;
    display: flex; flex-wrap: wrap; gap: 6px; justify-content: center; font-size: 11px;
  }}
</style>
</head>
<body>
<header>
  <div class="row">
    <h1>YOLO 雙類預標註檢視（批次：{batch_title}）</h1>
    <div style="display:flex;gap:14px;font-size:12px;">
      <span class="legend"><span class="dot tc"></span>0: title_card（字卡）</span>
      <span class="legend"><span class="dot bs"></span>1: burned_subtitle（口播硬字幕）</span>
    </div>
  </div>
  <div class="stats" id="stats"></div>
  <div class="filters">
    <select id="fBucket">
      <option value="candidates">候選有字圖（candidates）</option>
      <option value="all">全部圖片（含無字負樣本）</option>
      <option value="negatives">僅無字負樣本（negatives）</option>
    </select>
    <select id="fCat">
      <option value="all">全部類別</option>
      <option value="jp_variety_vlog">jp_variety_vlog</option>
      <option value="jp_howto_sports">jp_howto_sports</option>
      <option value="kr_vlog_food">kr_vlog_food</option>
      <option value="en_explainer_slides">en_explainer_slides</option>
      <option value="shorts_vertical">shorts_vertical</option>
    </select>
    <select id="fClass">
      <option value="all">全部標註狀態</option>
      <option value="has_tc">含 title_card</option>
      <option value="has_bs">含 burned_subtitle</option>
      <option value="both">同時含兩類</option>
      <option value="empty">0 框（無字卡/已濾掉雜字）</option>
    </select>
    <input id="fSearch" type="search" placeholder="搜尋檔名或影片 ID..." />
  </div>
</header>

<main class="grid" id="grid"></main>

<div class="lightbox" id="lb">
  <div class="lb-stage" id="lbStage"></div>
  <div class="lb-bar">
    <button id="lbPrev">← 上一張</button>
    <span id="lbTitle"></span>
    <button id="lbNext">下一張 →</button>
    <button id="lbClose">關閉（Esc）</button>
  </div>
  <div class="lb-list" id="lbList"></div>
</div>

<script>
const ITEMS = {data_json};
let filtered = [];
let activeIdx = -1;

function countByClass(boxes) {{
  let tc = 0, bs = 0;
  for (const b of boxes) {{
    if (b.label === "title_card") tc++;
    else if (b.label === "burned_subtitle") bs++;
  }}
  return {{ tc, bs }};
}}

function renderSvgOverlay(boxes, strokeW = 4) {{
  if (!boxes.length) return "";
  const rects = boxes.map((b) => {{
    const color = b.label === "title_card" ? "#22c55e" : "#f59e0b";
    const fill = b.label === "title_card" ? "rgba(34,197,94,0.14)" : "rgba(245,158,11,0.16)";
    const x = b.xmin, y = b.ymin, w = b.xmax - b.xmin, h = b.ymax - b.ymin;
    const tag = b.label === "title_card" ? "TC" : "SUB";
    return `
      <rect x="${{x}}" y="${{y}}" width="${{w}}" height="${{h}}" fill="${{fill}}" stroke="${{color}}" stroke-width="${{strokeW}}" />
      <rect x="${{x}}" y="${{Math.max(0, y - 28)}}" width="66" height="26" fill="${{color}}" rx="4" />
      <text x="${{x + 6}}" y="${{Math.max(19, y - 8)}}" fill="#09090b" font-size="18" font-weight="700" font-family="sans-serif">${{tag}}</text>
    `;
  }}).join("");
  return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${{rects}}</svg>`;
}}

function updateStats() {{
  let totalTc = 0, totalBs = 0, imgWithTc = 0, imgWithBs = 0, imgEmptyCand = 0;
  for (const it of ITEMS) {{
    const {{ tc, bs }} = countByClass(it.boxes);
    totalTc += tc; totalBs += bs;
    if (tc > 0) imgWithTc++;
    if (bs > 0) imgWithBs++;
    if (it.bucket === "candidates" && tc === 0 && bs === 0) imgEmptyCand++;
  }}
  document.getElementById("stats").innerHTML = `
    <span>目前顯示：<b>${{filtered.length}}</b> 張</span>
    <span>title_card 總框數：<b>${{totalTc}}</b>（${{imgWithTc}} 張圖）</span>
    <span>burned_subtitle 總框數：<b>${{totalBs}}</b>（${{imgWithBs}} 張圖）</span>
    <span>候選圖 0 框（已濾掉雜字/浮水印）：<b>${{imgEmptyCand}}</b> 張</span>
  `;
}}

function applyFilters() {{
  const bucket = document.getElementById("fBucket").value;
  const cat = document.getElementById("fCat").value;
  const cls = document.getElementById("fClass").value;
  const q = document.getElementById("fSearch").value.trim().toLowerCase();

  filtered = ITEMS.filter((it) => {{
    if (bucket !== "all" && it.bucket !== bucket) return false;
    if (cat !== "all" && it.category !== cat) return false;
    const {{ tc, bs }} = countByClass(it.boxes);
    if (cls === "has_tc" && tc === 0) return false;
    if (cls === "has_bs" && bs === 0) return false;
    if (cls === "both" && (tc === 0 || bs === 0)) return false;
    if (cls === "empty" && (tc > 0 || bs > 0)) return false;
    if (q && !it.filename.toLowerCase().includes(q)) return false;
    return true;
  }});

  updateStats();
  const grid = document.getElementById("grid");
  grid.innerHTML = filtered.map((it, idx) => {{
    const {{ tc, bs }} = countByClass(it.boxes);
    const badges = [];
    if (tc) badges.push(`<span class="badge tc">TC ${{tc}}</span>`);
    if (bs) badges.push(`<span class="badge bs">SUB ${{bs}}</span>`);
    if (!tc && !bs) badges.push(`<span class="badge none">0 框</span>`);
    return `
      <div class="card" onclick="openLb(${{idx}})">
        <div class="stage">
          <img src="${{it.src}}" loading="lazy" alt="${{it.filename}}" />
          ${{renderSvgOverlay(it.boxes, 5)}}
        </div>
        <div class="meta">
          <span class="fname" title="${{it.filename}}">${{it.filename}}</span>
          <span class="badges">${{badges.join("")}}</span>
        </div>
      </div>
    `;
  }}).join("");
}}

function openLb(idx) {{
  if (idx < 0 || idx >= filtered.length) return;
  activeIdx = idx;
  const it = filtered[idx];
  document.getElementById("lbStage").innerHTML = `
    <img src="${{it.src}}" alt="${{it.filename}}" />
    ${{renderSvgOverlay(it.boxes, 3)}}
  `;
  document.getElementById("lbTitle").textContent = `${{idx + 1}} / ${{filtered.length}} — ${{it.filename}}`;
  document.getElementById("lbList").innerHTML = it.boxes.length
    ? it.boxes.map((b) => {{
        const cls = b.label === "title_card" ? "tc" : "bs";
        const txt = b.text ? `: ${{b.text}}` : "";
        return `<span class="badge ${{cls}}">${{b.label}}${{txt}}</span>`;
      }}).join("")
    : `<span class="badge none">無標註框（背景/負樣本）</span>`;
  document.getElementById("lb").classList.add("open");
}}

function closeLb() {{
  document.getElementById("lb").classList.remove("open");
  activeIdx = -1;
}}

document.getElementById("lbPrev").onclick = () => openLb((activeIdx - 1 + filtered.length) % filtered.length);
document.getElementById("lbNext").onclick = () => openLb((activeIdx + 1) % filtered.length);
document.getElementById("lbClose").onclick = closeLb;
document.getElementById("lb").onclick = (e) => {{ if (e.target.id === "lb") closeLb(); }};
window.addEventListener("keydown", (e) => {{
  if (activeIdx < 0) return;
  if (e.key === "Escape") closeLb();
  else if (e.key === "ArrowLeft") openLb((activeIdx - 1 + filtered.length) % filtered.length);
  else if (e.key === "ArrowRight") openLb((activeIdx + 1) % filtered.length);
}});

for (const id of ["fBucket", "fCat", "fClass", "fSearch"]) {{
  document.getElementById(id).addEventListener("input", applyFilters);
}}
applyFilters();
</script>
</body>
</html>
"""
    out_path = prelabels_dir / "review.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini 2-class YOLO pre-labeling for a date batch.")
    parser.add_argument(
        "--batch",
        required=True,
        help="Batch name (e.g. 2026-12-02) or path to batch directory",
    )
    args = parser.parse_args()

    batch_dir = Path(args.batch)
    if not batch_dir.is_dir():
        batch_dir = BATCHES_DIR / args.batch
    if not batch_dir.is_dir():
        print(f"ERROR: batch directory not found: {args.batch}", file=sys.stderr)
        return 1

    api_key = resolve_gemini_api_key()
    if not api_key:
        print(
            "ERROR: Gemini API key not found. Set GEMINI_API_KEY env var (or LUMA_SECRETS_FILE).",
            file=sys.stderr,
        )
        return 1

    candidates_dir = batch_dir / "frames" / "candidates"
    negatives_dir = batch_dir / "frames" / "negatives"
    prelabels_dir = batch_dir / "prelabels"
    labels_dir = prelabels_dir / "labels"
    meta_path = prelabels_dir / "prelabels_meta.jsonl"

    labels_dir.mkdir(parents=True, exist_ok=True)
    (prelabels_dir / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    # Load already-saved meta for resumability
    meta_map: dict[str, list[dict[str, Any]]] = {}
    if meta_path.is_file():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                meta_map[rec["filename"]] = rec.get("boxes", [])
            except Exception:
                continue

    candidate_imgs = sorted(candidates_dir.glob("*.jpg"))
    negative_imgs = sorted(negatives_dir.glob("*.jpg"))

    # Write empty .txt labels for all negative frames immediately
    for neg in negative_imgs:
        lbl = labels_dir / f"{neg.stem}.txt"
        if not lbl.exists():
            lbl.write_text("", encoding="utf-8")

    pending = [
        img
        for img in candidate_imgs
        if not (labels_dir / f"{img.stem}.txt").is_file() or img.name not in meta_map
    ]

    print(f"Batch: {batch_dir}")
    print(f"Candidates: {len(candidate_imgs)} total, {len(pending)} pending | Negatives: {len(negative_imgs)}")

    if pending:
        batches: list[list[Path]] = [
            pending[i : i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)
        ]
        total_batches = len(batches)
        lock = threading.Lock()
        done_batches = 0
        failed_batches = 0
        total_boxes = 0

        def process_batch(b_idx: int, img_paths: list[Path]) -> tuple[int, list[tuple[Path, list[dict[str, Any]]]]]:
            if b_idx > 0:
                time.sleep(BATCH_PACING_SEC)
            indexed = [(i, p) for i, p in enumerate(img_paths)]
            res = call_gemini_batch(api_key, indexed)
            return b_idx, [(img_paths[i], res.get(i, [])) for i in range(len(img_paths))]

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {
                ex.submit(process_batch, b_idx, b_imgs): (b_idx, b_imgs)
                for b_idx, b_imgs in enumerate(batches)
            }
            for fut in concurrent.futures.as_completed(futs):
                b_idx, b_imgs = futs[fut]
                try:
                    _, results = fut.result()
                except Exception as e:
                    with lock:
                        failed_batches += 1
                        done_batches += 1
                        print(f"  [WARN] Batch {b_idx + 1}/{total_batches} failed: {e}")
                    continue

                with lock:
                    done_batches += 1
                    batch_box_count = 0
                    with meta_path.open("a", encoding="utf-8") as mf:
                        for img_path, dets in results:
                            write_yolo_label_file(labels_dir / f"{img_path.stem}.txt", dets)
                            meta_map[img_path.name] = dets
                            batch_box_count += len(dets)
                            mf.write(
                                json.dumps(
                                    {"filename": img_path.name, "boxes": dets},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    total_boxes += batch_box_count
                    if done_batches % 5 == 0 or done_batches == total_batches:
                        print(
                            f"  Progress: {done_batches}/{total_batches} batches "
                            f"(+{batch_box_count} boxes this batch, {total_boxes} new boxes total)"
                        )

        if failed_batches > 0:
            print(f"Finished with {failed_batches} failed batches (re-run script to retry only failed images).")

    # Compute final stats & generate interactive HTML review gallery
    tc_boxes = 0
    bs_boxes = 0
    imgs_tc = 0
    imgs_bs = 0
    imgs_both = 0
    imgs_empty = 0

    for img in candidate_imgs:
        dets = meta_map.get(img.name)
        if dets is None:
            dets = load_yolo_label_file(labels_dir / f"{img.stem}.txt")
        tc = sum(1 for d in dets if d["label"] == "title_card")
        bs = sum(1 for d in dets if d["label"] == "burned_subtitle")
        tc_boxes += tc
        bs_boxes += bs
        if tc > 0:
            imgs_tc += 1
        if bs > 0:
            imgs_bs += 1
        if tc > 0 and bs > 0:
            imgs_both += 1
        if tc == 0 and bs == 0:
            imgs_empty += 1

    review_path = generate_review_html(batch_dir, prelabels_dir, meta_map)

    print("\n=== Pre-labeling Summary ===")
    print(f"  title_card boxes:      {tc_boxes} (across {imgs_tc} candidate frames)")
    print(f"  burned_subtitle boxes: {bs_boxes} (across {imgs_bs} candidate frames)")
    print(f"  frames with BOTH:      {imgs_both}")
    print(f"  candidates with 0 box: {imgs_empty} (filtered out as noise/watermarks)")
    print(f"  negative empty labels: {len(negative_imgs)}")
    print(f"  YOLO labels dir:       {labels_dir}")
    print(f"  Visual review page:    {review_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
