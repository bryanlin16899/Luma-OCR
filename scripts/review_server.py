#!/usr/bin/env python3
"""
Lightweight local Canvas-based YOLO Bounding Box Reviewer & Editor.
Zero external dependencies (Python stdlib only).

Usage:
  python3 scripts/review_server.py --batch 2026-12-02 --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"
CLASS_NAMES = ["title_card", "burned_subtitle"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_yolo_labels(label_path: Path) -> list[dict[str, Any]]:
    if not label_path.is_file():
        return []
    boxes: list[dict[str, Any]] = []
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
        xmin = max(0.0, min(1000.0, (cx - w / 2.0) * 1000.0))
        xmax = max(0.0, min(1000.0, (cx + w / 2.0) * 1000.0))
        ymin = max(0.0, min(1000.0, (cy - h / 2.0) * 1000.0))
        ymax = max(0.0, min(1000.0, (cy + h / 2.0) * 1000.0))
        boxes.append(
            {
                "label": CLASS_NAMES[cid],
                "class_id": cid,
                "ymin": round(ymin, 1),
                "xmin": round(xmin, 1),
                "ymax": round(ymax, 1),
                "xmax": round(xmax, 1),
            }
        )
    return boxes


def save_yolo_labels(label_path: Path, boxes: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for b in boxes:
        label = b.get("label")
        if label not in CLASS_TO_ID:
            continue
        cid = CLASS_TO_ID[label]
        xmin = max(0.0, min(1000.0, float(b["xmin"])))
        xmax = max(0.0, min(1000.0, float(b["xmax"])))
        ymin = max(0.0, min(1000.0, float(b["ymin"])))
        ymax = max(0.0, min(1000.0, float(b["ymax"])))
        x1, x2 = min(xmin, xmax), max(xmin, xmax)
        y1, y2 = min(ymin, ymax), max(ymin, ymax)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        cx = (x1 + x2) / 2000.0
        cy = (y1 + y2) / 2000.0
        w = (x2 - x1) / 1000.0
        h = (y2 - y1) / 1000.0
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


HTML_APP = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>YOLO 字卡 Canvas 標註檢視與微調工具</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", sans-serif;
    background: #09090b; color: #f4f4f5; height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 18px; border-bottom: 1px solid #27272a; background: #111114; flex-shrink: 0;
  }
  h1 { margin: 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #27272a; color: #d4d4d8; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, input, button {
    background: #18181b; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 10px; font-size: 12px; outline: none;
  }
  button { cursor: pointer; transition: background .15s, border-color .15s; }
  button:hover { background: #27272a; }
  button.primary { background: #4f46e5; border-color: #6366f1; color: #fff; font-weight: 600; }
  button.primary:hover { background: #4338ca; }
  button.tc-active { background: rgba(34,197,94,.22); border-color: #22c55e; color: #86efac; font-weight: 600; }
  button.bs-active { background: rgba(245,158,11,.22); border-color: #f59e0b; color: #fcd34d; font-weight: 600; }
  button.danger { border-color: #7f1d1d; color: #fca5a5; }
  button.danger:hover { background: rgba(239,68,68,.2); }

  .stats-bar {
    display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between;
    padding: 7px 18px; font-size: 12px; color: #a1a1aa; border-bottom: 1px solid #1f1f23; background: #0c0c0f; flex-shrink: 0;
  }
  .stats-left { display: flex; flex-wrap: wrap; gap: 14px; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 5px; vertical-align: middle; }
  .dot.tc { background: #22c55e; }
  .dot.bs { background: #f59e0b; }

  /* Grid view */
  #gridView {
    flex: 1; overflow-y: auto; padding: 16px 18px 40px;
    display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; align-content: start;
  }
  .card {
    background: #18181b; border: 1px solid #27272a; border-radius: 10px; overflow: hidden;
    cursor: pointer; transition: border-color .15s, transform .1s;
  }
  .card:hover { border-color: #6366f1; transform: translateY(-1px); }
  .thumb-wrap { position: relative; width: 100%; background: #000; line-height: 0; }
  .thumb-wrap img { width: 100%; height: auto; display: block; }
  .thumb-wrap svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .card-meta { padding: 8px 10px; font-size: 11px; display: flex; justify-content: space-between; gap: 8px; align-items: center; }
  .fname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #e4e4e7; }
  .badges { display: flex; gap: 4px; flex-shrink: 0; }
  .badge { padding: 1px 6px; border-radius: 4px; font-weight: 600; font-size: 10px; }
  .badge.tc { background: rgba(34,197,94,.2); color: #86efac; }
  .badge.bs { background: rgba(245,158,11,.2); color: #fcd34d; }
  .badge.none { background: #27272a; color: #a1a1aa; }

  /* Interactive Canvas Editor View */
  #editorView { display: none; flex: 1; min-height: 0; }
  #editorView.active { display: flex; }
  .canvas-stage {
    flex: 1; min-width: 0; background: #050507; display: flex; flex-direction: column;
    align-items: center; justify-content: center; padding: 16px; position: relative; overflow: hidden;
  }
  #editCanvas {
    max-width: 100%; max-height: 100%; border-radius: 6px; box-shadow: 0 12px 40px rgba(0,0,0,.7);
    cursor: crosshair; user-select: none; touch-action: none;
  }
  .sidebar {
    width: 320px; flex-shrink: 0; border-left: 1px solid #27272a; background: #111114;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .sb-section { padding: 12px 14px; border-bottom: 1px solid #27272a; }
  .sb-title { font-size: 11px; font-weight: 600; color: #a1a1aa; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 8px; }
  .box-list { flex: 1; overflow-y: auto; padding: 10px 14px; display: flex; flex-direction: column; gap: 8px; }
  .box-item {
    background: #18181b; border: 1px solid #27272a; border-radius: 8px; padding: 8px 10px;
    font-size: 12px; display: flex; align-items: center; justify-content: space-between; gap: 8px; cursor: pointer;
  }
  .box-item.selected { border-color: #818cf8; background: #1e1b4b; }
  .kbd {
    font-size: 10px; padding: 1px 5px; border-radius: 4px; background: #27272a; border: 1px solid #3f3f46;
    color: #d4d4d8; font-family: ui-monospace, monospace;
  }
  .help { font-size: 11px; color: #a1a1aa; line-height: 1.65; }
  #toast {
    position: fixed; bottom: 18px; right: 18px; z-index: 60; padding: 8px 14px; border-radius: 8px;
    background: #18181b; border: 1px solid #22c55e; color: #bbf7d0; font-size: 12px;
    opacity: 0; pointer-events: none; transition: opacity .2s;
  }
  #toast.show { opacity: 1; }
</style>
</head>
<body>

<header>
  <h1>
    <span>YOLO 字卡 Canvas 檢視器</span>
    <span class="pill" id="batchLabel">...</span>
  </h1>
  <div class="controls" id="gridControls">
    <select id="fBucket">
      <option value="candidates">候選有字圖（candidates）</option>
      <option value="all">全部圖片（含負樣本）</option>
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
      <option value="empty">0 框（無字卡/濾掉雜字）</option>
    </select>
    <input id="fSearch" type="search" placeholder="搜尋檔名 / video_id..." />
  </div>
  <div class="controls" id="editorControls" style="display:none;">
    <button id="btnBack">← 返回縮圖總覽</button>
    <button id="btnPrev">← 上一張</button>
    <span id="editorCounter" style="font-size:12px;color:#d4d4d8;"></span>
    <button id="btnNext">下一張 →</button>
    <button id="btnSave" class="primary">儲存 .txt（S）</button>
  </div>
</header>

<div class="stats-bar">
  <div class="stats-left" id="statsText">載入中...</div>
  <div>
    <span><span class="dot tc"></span>0: title_card（字卡）</span>
    <span style="margin-left:12px;"><span class="dot bs"></span>1: burned_subtitle（口播硬字幕）</span>
  </div>
</div>

<main id="gridView"></main>

<section id="editorView">
  <div class="canvas-stage" id="canvasStage">
    <canvas id="editCanvas"></canvas>
  </div>
  <aside class="sidebar">
    <div class="sb-section">
      <div class="sb-title">目前圖片</div>
      <div id="curFilename" style="font-size:12px;word-break:break-all;color:#e4e4e7;"></div>
      <div id="saveBadge" style="margin-top:6px;font-size:11px;color:#86efac;">已同步至磁碟 .txt</div>
    </div>
    <div class="sb-section">
      <div class="sb-title">拖曳新增方框的預設類別</div>
      <div style="display:flex;gap:8px;">
        <button id="btnModeTc" class="tc-active" style="flex:1;">1: title_card</button>
        <button id="btnModeBs" style="flex:1;">2: burned_subtitle</button>
      </div>
    </div>
    <div class="box-list" id="boxList"></div>
    <div class="sb-section help">
      <div><span class="kbd">拖曳空白處</span> 新增方框　<span class="kbd">點擊框</span> 選取並拖曳移動／縮放</div>
      <div><span class="kbd">1</span> / <span class="kbd">2</span> 切換類別　<span class="kbd">Tab</span> 切換選取框類別</div>
      <div><span class="kbd">Delete</span> 刪除選取框　<span class="kbd">←</span> <span class="kbd">→</span> 換圖（自動存檔）</div>
    </div>
  </aside>
</section>

<div id="toast"></div>

<script>
let ALL_ITEMS = [];
let FILTERED = [];
let CURRENT_IDX = -1;
let SELECTED_BOX = -1;
let DRAW_CLASS = "title_card";
let DIRTY = false;

const canvas = document.getElementById("editCanvas");
const ctx = canvas.getContext("2d");
let loadedImg = null;
let dragState = null; // { mode: 'draw'|'move'|'resize', handle?, startX, startY, origBox }

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.remove("show"), 1800);
}

function countByClass(boxes) {
  let tc = 0, bs = 0;
  for (const b of boxes) {
    if (b.label === "title_card") tc++;
    else if (b.label === "burned_subtitle") bs++;
  }
  return { tc, bs };
}

function renderSvgOverlay(boxes) {
  if (!boxes.length) return "";
  return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${boxes.map((b) => {
    const color = b.label === "title_card" ? "#22c55e" : "#f59e0b";
    const fill = b.label === "title_card" ? "rgba(34,197,94,0.14)" : "rgba(245,158,11,0.16)";
    const tag = b.label === "title_card" ? "TC" : "SUB";
    return `<rect x="${b.xmin}" y="${b.ymin}" width="${b.xmax - b.xmin}" height="${b.ymax - b.ymin}" fill="${fill}" stroke="${color}" stroke-width="5"/>` +
           `<rect x="${b.xmin}" y="${Math.max(0, b.ymin - 30)}" width="68" height="28" fill="${color}" rx="4"/>` +
           `<text x="${b.xmin + 6}" y="${Math.max(20, b.ymin - 9)}" fill="#09090b" font-size="19" font-weight="700" font-family="sans-serif">${tag}</text>`;
  }).join("")}</svg>`;
}

function updateStats() {
  let tcTotal = 0, bsTotal = 0, tcImgs = 0, bsImgs = 0;
  for (const it of ALL_ITEMS) {
    const { tc, bs } = countByClass(it.boxes);
    tcTotal += tc; bsTotal += bs;
    if (tc) tcImgs++;
    if (bs) bsImgs++;
  }
  document.getElementById("statsText").innerHTML = `
    <span>顯示：<b>${FILTERED.length}</b> / ${ALL_ITEMS.length} 張</span>
    <span>title_card：<b>${tcTotal}</b> 框（${tcImgs} 張）</span>
    <span>burned_subtitle：<b>${bsTotal}</b> 框（${bsImgs} 張）</span>
  `;
}

function renderGrid() {
  const bucket = document.getElementById("fBucket").value;
  const cat = document.getElementById("fCat").value;
  const cls = document.getElementById("fClass").value;
  const q = document.getElementById("fSearch").value.trim().toLowerCase();

  FILTERED = ALL_ITEMS.filter((it) => {
    if (bucket !== "all" && it.bucket !== bucket) return false;
    if (cat !== "all" && it.category !== cat) return false;
    const { tc, bs } = countByClass(it.boxes);
    if (cls === "has_tc" && tc === 0) return false;
    if (cls === "has_bs" && bs === 0) return false;
    if (cls === "both" && (tc === 0 || bs === 0)) return false;
    if (cls === "empty" && (tc > 0 || bs > 0)) return false;
    if (q && !it.filename.toLowerCase().includes(q)) return false;
    return true;
  });

  updateStats();
  const grid = document.getElementById("gridView");
  grid.innerHTML = FILTERED.map((it, idx) => {
    const { tc, bs } = countByClass(it.boxes);
    const badges = [];
    if (tc) badges.push(`<span class="badge tc">TC ${tc}</span>`);
    if (bs) badges.push(`<span class="badge bs">SUB ${bs}</span>`);
    if (!tc && !bs) badges.push(`<span class="badge none">0 框</span>`);
    return `
      <div class="card" onclick="openEditor(${idx})">
        <div class="thumb-wrap">
          <img src="${it.src}" loading="lazy" alt="${it.filename}" />
          ${renderSvgOverlay(it.boxes)}
        </div>
        <div class="card-meta">
          <span class="fname" title="${it.filename}">${it.filename}</span>
          <span class="badges">${badges.join("")}</span>
        </div>
      </div>
    `;
  }).join("");
}

function setDirty(val) {
  DIRTY = val;
  const badge = document.getElementById("saveBadge");
  badge.textContent = val ? "有尚未儲存的修改（按 S 或換圖自動儲存）" : "已同步至磁碟 .txt";
  badge.style.color = val ? "#fbbf24" : "#86efac";
}

async function saveCurrent(silent = false) {
  if (CURRENT_IDX < 0 || !DIRTY) return;
  const it = FILTERED[CURRENT_IDX];
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: it.filename, boxes: it.boxes }),
  });
  if (resp.ok) {
    setDirty(false);
    updateStats();
    if (!silent) showToast(`已儲存 ${it.filename}（${it.boxes.length} 框）`);
  } else {
    showToast("儲存失敗！");
  }
}

async function openEditor(idx) {
  if (idx < 0 || idx >= FILTERED.length) return;
  if (DIRTY) await saveCurrent(true);
  CURRENT_IDX = idx;
  SELECTED_BOX = -1;
  setDirty(false);

  document.getElementById("gridView").style.display = "none";
  document.getElementById("gridControls").style.display = "none";
  document.getElementById("editorView").classList.add("active");
  document.getElementById("editorControls").style.display = "flex";

  const it = FILTERED[idx];
  document.getElementById("editorCounter").textContent = `${idx + 1} / ${FILTERED.length}`;
  document.getElementById("curFilename").textContent = it.filename;

  const img = new Image();
  img.onload = () => {
    loadedImg = img;
    fitCanvasToStage();
    redrawCanvas();
  };
  img.src = it.src;
  renderBoxList();
}

async function closeEditor() {
  if (DIRTY) await saveCurrent(true);
  CURRENT_IDX = -1;
  SELECTED_BOX = -1;
  document.getElementById("editorView").classList.remove("active");
  document.getElementById("editorControls").style.display = "none";
  document.getElementById("gridView").style.display = "grid";
  document.getElementById("gridControls").style.display = "flex";
  renderGrid();
}

function fitCanvasToStage() {
  if (!loadedImg) return;
  const stage = document.getElementById("canvasStage");
  const maxW = stage.clientWidth - 32;
  const maxH = stage.clientHeight - 32;
  const scale = Math.min(maxW / loadedImg.naturalWidth, maxH / loadedImg.naturalHeight, 1.2);
  canvas.width = Math.max(200, Math.round(loadedImg.naturalWidth * scale));
  canvas.height = Math.max(200, Math.round(loadedImg.naturalHeight * scale));
}

function redrawCanvas() {
  if (!loadedImg || CURRENT_IDX < 0) return;
  const it = FILTERED[CURRENT_IDX];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);

  const sx = canvas.width / 1000;
  const sy = canvas.height / 1000;

  it.boxes.forEach((b, i) => {
    const isSel = i === SELECTED_BOX;
    const isTc = b.label === "title_card";
    const color = isTc ? "#22c55e" : "#f59e0b";
    const fill = isSel
      ? (isTc ? "rgba(34,197,94,0.28)" : "rgba(245,158,11,0.30)")
      : (isTc ? "rgba(34,197,94,0.14)" : "rgba(245,158,11,0.16)");

    const x = b.xmin * sx, y = b.ymin * sy, w = (b.xmax - b.xmin) * sx, h = (b.ymax - b.ymin) * sy;
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    ctx.lineWidth = isSel ? 3 : 2;
    ctx.strokeStyle = isSel ? "#ffffff" : color;
    ctx.strokeRect(x, y, w, h);

    // Label tag
    const tag = `${i + 1}:${isTc ? "TC" : "SUB"}`;
    ctx.font = "bold 12px -apple-system, sans-serif";
    const tw = ctx.measureText(tag).width + 10;
    const ty = Math.max(0, y - 20);
    ctx.fillStyle = color;
    ctx.fillRect(x, ty, tw, 19);
    ctx.fillStyle = "#09090b";
    ctx.fillText(tag, x + 5, ty + 14);

    if (isSel) {
      const hs = 8;
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#4f46e5";
      ctx.lineWidth = 1.5;
      for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
        ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
        ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
      }
    }
  });
}

function renderBoxList() {
  if (CURRENT_IDX < 0) return;
  const it = FILTERED[CURRENT_IDX];
  const el = document.getElementById("boxList");
  if (!it.boxes.length) {
    el.innerHTML = `<div style="font-size:12px;color:#71717a;text-align:center;padding:20px 0;">目前無標註框（可在左側 Canvas 拖曳新增）</div>`;
    return;
  }
  el.innerHTML = it.boxes.map((b, i) => {
    const cls = b.label === "title_card" ? "tc" : "bs";
    return `
      <div class="box-item ${i === SELECTED_BOX ? "selected" : ""}" onclick="selectBox(${i})">
        <div style="display:flex;align-items:center;gap:6px;min-width:0;">
          <span class="badge ${cls}">#${i + 1} ${b.label}</span>
        </div>
        <div style="display:flex;gap:4px;flex-shrink:0;">
          <button onclick="event.stopPropagation(); toggleBoxClass(${i})" title="切換類別">切換</button>
          <button class="danger" onclick="event.stopPropagation(); deleteBox(${i})" title="刪除">刪</button>
        </div>
      </div>
    `;
  }).join("");
}

function selectBox(i) { SELECTED_BOX = i; renderBoxList(); redrawCanvas(); }
function toggleBoxClass(i) {
  const it = FILTERED[CURRENT_IDX];
  if (!it || !it.boxes[i]) return;
  it.boxes[i].label = it.boxes[i].label === "title_card" ? "burned_subtitle" : "title_card";
  it.boxes[i].class_id = it.boxes[i].label === "title_card" ? 0 : 1;
  setDirty(true);
  renderBoxList();
  redrawCanvas();
}
function deleteBox(i) {
  const it = FILTERED[CURRENT_IDX];
  if (!it || !it.boxes[i]) return;
  it.boxes.splice(i, 1);
  if (SELECTED_BOX === i) SELECTED_BOX = -1;
  else if (SELECTED_BOX > i) SELECTED_BOX--;
  setDirty(true);
  renderBoxList();
  redrawCanvas();
}

function setDrawClass(cls) {
  DRAW_CLASS = cls;
  document.getElementById("btnModeTc").className = cls === "title_card" ? "tc-active" : "";
  document.getElementById("btnModeBs").className = cls === "burned_subtitle" ? "bs-active" : "";
}

function canvasNormPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(1000, ((e.clientX - rect.left) / rect.width) * 1000)),
    y: Math.max(0, Math.min(1000, ((e.clientY - rect.top) / rect.height) * 1000)),
  };
}

function hitCorner(b, x, y) {
  const tolX = 18 * (1000 / Math.max(1, canvas.width));
  const tolY = 18 * (1000 / Math.max(1, canvas.height));
  if (Math.abs(x - b.xmin) < tolX && Math.abs(y - b.ymin) < tolY) return "nw";
  if (Math.abs(x - b.xmax) < tolX && Math.abs(y - b.ymin) < tolY) return "ne";
  if (Math.abs(x - b.xmin) < tolX && Math.abs(y - b.ymax) < tolY) return "sw";
  if (Math.abs(x - b.xmax) < tolX && Math.abs(y - b.ymax) < tolY) return "se";
  return null;
}

canvas.addEventListener("pointerdown", (e) => {
  if (CURRENT_IDX < 0) return;
  canvas.setPointerCapture(e.pointerId);
  const it = FILTERED[CURRENT_IDX];
  const { x, y } = canvasNormPos(e);

  // Check resize handle of selected box first
  if (SELECTED_BOX >= 0 && it.boxes[SELECTED_BOX]) {
    const corner = hitCorner(it.boxes[SELECTED_BOX], x, y);
    if (corner) {
      dragState = { mode: "resize", handle: corner, startX: x, startY: y, origBox: { ...it.boxes[SELECTED_BOX] } };
      return;
    }
  }

  // Check hit inside any existing box (topmost first)
  for (let i = it.boxes.length - 1; i >= 0; i--) {
    const b = it.boxes[i];
    if (x >= b.xmin && x <= b.xmax && y >= b.ymin && y <= b.ymax) {
      SELECTED_BOX = i;
      renderBoxList();
      redrawCanvas();
      dragState = { mode: "move", startX: x, startY: y, origBox: { ...b } };
      return;
    }
  }

  // Otherwise start drawing a new box
  const newBox = { label: DRAW_CLASS, class_id: DRAW_CLASS === "title_card" ? 0 : 1, xmin: x, ymin: y, xmax: x, ymax: y };
  it.boxes.push(newBox);
  SELECTED_BOX = it.boxes.length - 1;
  dragState = { mode: "draw", startX: x, startY: y };
  renderBoxList();
  redrawCanvas();
});

canvas.addEventListener("pointermove", (e) => {
  if (!dragState || CURRENT_IDX < 0) return;
  const it = FILTERED[CURRENT_IDX];
  const b = it.boxes[SELECTED_BOX];
  if (!b) return;
  const { x, y } = canvasNormPos(e);

  if (dragState.mode === "draw") {
    b.xmin = Math.min(dragState.startX, x);
    b.xmax = Math.max(dragState.startX, x);
    b.ymin = Math.min(dragState.startY, y);
    b.ymax = Math.max(dragState.startY, y);
    setDirty(true);
  } else if (dragState.mode === "move") {
    const dx = x - dragState.startX;
    const dy = y - dragState.startY;
    const w = dragState.origBox.xmax - dragState.origBox.xmin;
    const h = dragState.origBox.ymax - dragState.origBox.ymin;
    b.xmin = Math.max(0, Math.min(1000 - w, dragState.origBox.xmin + dx));
    b.ymin = Math.max(0, Math.min(1000 - h, dragState.origBox.ymin + dy));
    b.xmax = b.xmin + w;
    b.ymax = b.ymin + h;
    setDirty(true);
  } else if (dragState.mode === "resize") {
    const o = dragState.origBox;
    let x1 = o.xmin, y1 = o.ymin, x2 = o.xmax, y2 = o.ymax;
    if (dragState.handle.includes("w")) x1 = x;
    if (dragState.handle.includes("e")) x2 = x;
    if (dragState.handle.includes("n")) y1 = y;
    if (dragState.handle.includes("s")) y2 = y;
    b.xmin = Math.min(x1, x2);
    b.xmax = Math.max(x1, x2);
    b.ymin = Math.min(y1, y2);
    b.ymax = Math.max(y1, y2);
    setDirty(true);
  }
  redrawCanvas();
});

canvas.addEventListener("pointerup", () => {
  if (!dragState || CURRENT_IDX < 0) return;
  const it = FILTERED[CURRENT_IDX];
  const b = it.boxes[SELECTED_BOX];
  if (dragState.mode === "draw" && b && (b.xmax - b.xmin < 10 || b.ymax - b.ymin < 10)) {
    it.boxes.splice(SELECTED_BOX, 1);
    SELECTED_BOX = -1;
    renderBoxList();
  }
  dragState = null;
  redrawCanvas();
});

window.addEventListener("resize", () => {
  if (CURRENT_IDX >= 0 && loadedImg) { fitCanvasToStage(); redrawCanvas(); }
});

window.addEventListener("keydown", (e) => {
  if (CURRENT_IDX < 0) return;
  if (e.key === "Escape") void closeEditor();
  else if (e.key === "ArrowLeft") void openEditor((CURRENT_IDX - 1 + FILTERED.length) % FILTERED.length);
  else if (e.key === "ArrowRight") void openEditor((CURRENT_IDX + 1) % FILTERED.length);
  else if (e.key === "1") setDrawClass("title_card");
  else if (e.key === "2") setDrawClass("burned_subtitle");
  else if (e.key === "Tab" && SELECTED_BOX >= 0) { e.preventDefault(); toggleBoxClass(SELECTED_BOX); }
  else if ((e.key === "Delete" || e.key === "Backspace") && SELECTED_BOX >= 0) { e.preventDefault(); deleteBox(SELECTED_BOX); }
  else if (e.key === "s" || e.key === "S") { e.preventDefault(); void saveCurrent(); }
});

document.getElementById("btnBack").onclick = () => void closeEditor();
document.getElementById("btnPrev").onclick = () => void openEditor((CURRENT_IDX - 1 + FILTERED.length) % FILTERED.length);
document.getElementById("btnNext").onclick = () => void openEditor((CURRENT_IDX + 1) % FILTERED.length);
document.getElementById("btnSave").onclick = () => void saveCurrent();
document.getElementById("btnModeTc").onclick = () => setDrawClass("title_card");
document.getElementById("btnModeBs").onclick = () => setDrawClass("burned_subtitle");

for (const id of ["fBucket", "fCat", "fClass", "fSearch"]) {
  document.getElementById(id).addEventListener("input", renderGrid);
}

async function init() {
  const resp = await fetch("/api/items");
  const data = await resp.json();
  document.getElementById("batchLabel").textContent = data.batch;
  ALL_ITEMS = data.items;
  renderGrid();
}
void init();
</script>
</body>
</html>
"""


HTML_COMPARE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Gemini 標註 vs YOLO11n ONNX 並排對比</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", sans-serif;
    background: #09090b; color: #f4f4f5; min-height: 100vh;
  }
  header {
    position: sticky; top: 0; z-index: 20; background: rgba(12,12,15,.95); backdrop-filter: blur(8px);
    border-bottom: 1px solid #27272a; padding: 12px 18px;
  }
  .top-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  h1 { margin: 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #27272a; color: #d4d4d8; }
  .pill.val { background: rgba(99,102,241,.22); color: #c7d2fe; }
  a.nav-btn {
    text-decoration: none; font-size: 12px; color: #d4d4d8; background: #18181b;
    border: 1px solid #3f3f46; border-radius: 8px; padding: 5px 10px;
  }
  a.nav-btn:hover { background: #27272a; }
  .filters { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
  select, input[type="search"] {
    background: #18181b; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 10px; font-size: 12px; outline: none;
  }
  .slider-wrap {
    display: inline-flex; align-items: center; gap: 8px; background: #18181b;
    border: 1px solid #3f3f46; border-radius: 8px; padding: 4px 10px; font-size: 12px;
  }
  .stats {
    display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; font-size: 12px; color: #a1a1aa;
  }
  .stats b { color: #f4f4f5; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; vertical-align: middle; }
  .dot.tc { background: #22c55e; }
  .dot.bs { background: #f59e0b; }

  .list { display: flex; flex-direction: column; gap: 14px; padding: 16px 18px 40px; max-width: 1500px; margin: 0 auto; }
  .pair-card {
    background: #141418; border: 1px solid #27272a; border-radius: 12px; overflow: hidden;
    cursor: pointer; transition: border-color .15s;
  }
  .pair-card:hover { border-color: #6366f1; }
  .pair-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 12px; border-bottom: 1px solid #232329; font-size: 12px;
  }
  .pair-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: #27272a; }
  .pane { background: #000; position: relative; }
  .pane-label {
    position: absolute; top: 8px; left: 8px; z-index: 4; padding: 2px 8px; border-radius: 6px;
    font-size: 11px; font-weight: 600; background: rgba(9,9,11,.82); border: 1px solid #3f3f46;
  }
  .pane-label.gt { color: #93c5fd; border-color: rgba(59,130,246,.5); }
  .pane-label.yolo { color: #86efac; border-color: rgba(34,197,94,.5); }
  .stage { position: relative; width: 100%; line-height: 0; }
  .stage img { width: 100%; height: auto; display: block; }
  .stage svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }

  .badges { display: flex; flex-wrap: wrap; gap: 5px; }
  .b { font-size: 11px; padding: 2px 7px; border-radius: 5px; font-weight: 600; }
  .b.ok { background: rgba(34,197,94,.18); color: #86efac; }
  .b.miss { background: rgba(239,68,68,.2); color: #fca5a5; }
  .b.extra { background: rgba(168,85,247,.22); color: #d8b4fe; }
  .b.cls { background: rgba(245,158,11,.22); color: #fcd34d; }
  .b.split-val { background: rgba(99,102,241,.22); color: #c7d2fe; }
  .b.split-train { background: #27272a; color: #a1a1aa; }

  .lb {
    position: fixed; inset: 0; z-index: 50; background: rgba(0,0,0,.92); display: none;
    flex-direction: column; align-items: center; justify-content: center; padding: 18px;
  }
  .lb.open { display: flex; }
  .lb-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; width: 95vw; max-width: 1600px;
    max-height: 80vh; align-items: center;
  }
  .lb-pane { position: relative; background: #000; border-radius: 8px; overflow: hidden; line-height: 0; }
  .lb-pane img { width: 100%; max-height: 76vh; object-fit: contain; display: block; }
  .lb-pane svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .lb-bar { margin-top: 12px; display: flex; align-items: center; gap: 12px; font-size: 13px; }
  .lb-bar button {
    background: #27272a; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 12px; cursor: pointer; font-size: 12px;
  }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1>
      <span>Gemini 標註 vs. YOLO11n ONNX 並排對比</span>
      <span class="pill" id="modelPill">載入中...</span>
    </h1>
    <div style="display:flex;align-items:center;gap:10px;font-size:12px;">
      <span><span class="dot tc"></span>title_card</span>
      <span><span class="dot bs"></span>burned_subtitle</span>
      <a class="nav-btn" href="/">← 回到標註編輯器</a>
    </div>
  </div>
  <div class="filters">
    <select id="fSplit">
      <option value="val">僅看 Val 驗證集（沒看過的新頻道 — 最真實）</option>
      <option value="all">全部圖片（Val + Train）</option>
      <option value="train">僅看 Train 訓練集</option>
    </select>
    <select id="fDiff">
      <option value="all">全部結果</option>
      <option value="diff">只看有差異（漏抓／多抓／類別不同）</option>
      <option value="missed">YOLO 漏抓（Missed）</option>
      <option value="extra">YOLO 多抓（Extra / FP）</option>
      <option value="cls">類別不同（TC ↔ SUB）</option>
      <option value="perfect">完全吻合</option>
    </select>
    <select id="fCat">
      <option value="all">全部類別</option>
      <option value="jp_variety_vlog">jp_variety_vlog</option>
      <option value="jp_howto_sports">jp_howto_sports</option>
      <option value="kr_vlog_food">kr_vlog_food</option>
      <option value="en_explainer_slides">en_explainer_slides</option>
      <option value="shorts_vertical">shorts_vertical</option>
    </select>
    <div class="slider-wrap">
      <span>YOLO 信心門檻：</span>
      <input id="fConf" type="range" min="0.15" max="0.80" step="0.05" value="0.35" />
      <b id="confVal">0.35</b>
    </div>
    <input id="fSearch" type="search" placeholder="搜尋檔名 / video_id..." />
  </div>
  <div class="stats" id="stats"></div>
</header>

<main class="list" id="list"></main>

<div class="lb" id="lb">
  <div class="lb-grid" id="lbGrid"></div>
  <div class="lb-bar">
    <button id="lbPrev">← 上一張</button>
    <span id="lbTitle"></span>
    <button id="lbNext">下一張 →</button>
    <button id="lbClose">關閉（Esc）</button>
  </div>
</div>

<script>
let DATA = null;
let FILTERED = [];
let LB_IDX = -1;

function boxIoU(a, b) {
  const iy1 = Math.max(a.ymin, b.ymin), ix1 = Math.max(a.xmin, b.xmin);
  const iy2 = Math.min(a.ymax, b.ymax), ix2 = Math.min(a.xmax, b.xmax);
  const inter = Math.max(0, iy2 - iy1) * Math.max(0, ix2 - ix1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.ymax - a.ymin) * Math.max(0, a.xmax - a.xmin);
  const areaB = Math.max(0, b.ymax - b.ymin) * Math.max(0, b.xmax - b.xmin);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function compareOne(rec, confThresh) {
  const gt = rec.gt || [];
  const preds = (rec.preds || []).filter((p) => p.conf >= confThresh);
  const used = new Set();
  let exact = 0, clsDiff = 0, missed = 0;

  for (const g of gt) {
    let bestJ = -1, bestIou = 0;
    preds.forEach((p, j) => {
      if (used.has(j)) return;
      const iou = boxIoU(g, p);
      if (iou >= 0.45 && iou > bestIou) { bestIou = iou; bestJ = j; }
    });
    if (bestJ >= 0) {
      used.add(bestJ);
      if (preds[bestJ].label === g.label) exact++;
      else clsDiff++;
    } else {
      missed++;
    }
  }
  const extra = preds.length - used.size;
  const isPerfect = clsDiff === 0 && missed === 0 && extra === 0;
  return { gt, preds, exact, clsDiff, missed, extra, isPerfect };
}

function renderSvg(boxes, showConf) {
  if (!boxes.length) return "";
  return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${boxes.map((b) => {
    const isTc = b.label === "title_card";
    const color = isTc ? "#22c55e" : "#f59e0b";
    const fill = isTc ? "rgba(34,197,94,0.14)" : "rgba(245,158,11,0.16)";
    const tag = (isTc ? "TC" : "SUB") + (showConf && b.conf != null ? ` ${b.conf.toFixed(2)}` : "");
    const tagW = showConf ? 116 : 64;
    return `<rect x="${b.xmin}" y="${b.ymin}" width="${b.xmax - b.xmin}" height="${b.ymax - b.ymin}" fill="${fill}" stroke="${color}" stroke-width="5"/>` +
           `<rect x="${b.xmin}" y="${Math.max(0, b.ymin - 32)}" width="${tagW}" height="30" fill="${color}" rx="4"/>` +
           `<text x="${b.xmin + 6}" y="${Math.max(22, b.ymin - 9)}" fill="#09090b" font-size="20" font-weight="700" font-family="sans-serif">${tag}</text>`;
  }).join("")}</svg>`;
}

function render() {
  if (!DATA) return;
  const split = document.getElementById("fSplit").value;
  const diff = document.getElementById("fDiff").value;
  const cat = document.getElementById("fCat").value;
  const conf = parseFloat(document.getElementById("fConf").value);
  const q = document.getElementById("fSearch").value.trim().toLowerCase();
  document.getElementById("confVal").textContent = conf.toFixed(2);

  let totImgs = 0, totPerfect = 0, totExact = 0, totCls = 0, totMiss = 0, totExtra = 0;
  FILTERED = [];

  for (const rec of DATA.records) {
    if (split !== "all" && rec.split !== split) continue;
    if (cat !== "all" && rec.category !== cat) continue;
    if (q && !rec.filename.toLowerCase().includes(q)) continue;

    const c = compareOne(rec, conf);
    totImgs++;
    if (c.isPerfect) totPerfect++;
    totExact += c.exact; totCls += c.clsDiff; totMiss += c.missed; totExtra += c.extra;

    if (diff === "diff" && c.isPerfect) continue;
    if (diff === "missed" && c.missed === 0) continue;
    if (diff === "extra" && c.extra === 0) continue;
    if (diff === "cls" && c.clsDiff === 0) continue;
    if (diff === "perfect" && !c.isPerfect) continue;

    FILTERED.push({ rec, cmp: c });
  }

  document.getElementById("stats").innerHTML = `
    <span>篩選區間共 <b>${totImgs}</b> 張（目前顯示 <b>${FILTERED.length}</b> 張）</span>
    <span>完全吻合：<b>${totPerfect}/${totImgs}</b>（${totImgs ? Math.round(totPerfect * 100 / totImgs) : 0}%）</span>
    <span>框＆類皆對：<b>${totExact}</b></span>
    <span>類別不同：<b>${totCls}</b></span>
    <span>YOLO 漏抓：<b>${totMiss}</b></span>
    <span>YOLO 多抓：<b>${totExtra}</b></span>
  `;

  const list = document.getElementById("list");
  list.innerHTML = FILTERED.map(({ rec, cmp }, idx) => {
    const badges = [
      `<span class="b split-${rec.split}">${rec.split.toUpperCase()}</span>`,
    ];
    if (cmp.isPerfect) badges.push(`<span class="b ok">完全吻合</span>`);
    if (cmp.clsDiff) badges.push(`<span class="b cls">類別不同 ×${cmp.clsDiff}</span>`);
    if (cmp.missed) badges.push(`<span class="b miss">YOLO 漏抓 ×${cmp.missed}</span>`);
    if (cmp.extra) badges.push(`<span class="b extra">YOLO 多抓 ×${cmp.extra}</span>`);

    const imgSrc = `/img/${rec.bucket}/${encodeURIComponent(rec.filename)}`;
    return `
      <div class="pair-card" onclick="openLb(${idx})">
        <div class="pair-head">
          <span style="font-weight:600;color:#e4e4e7;">${rec.filename}</span>
          <div class="badges">${badges.join("")}</div>
        </div>
        <div class="pair-grid">
          <div class="pane">
            <span class="pane-label gt">左：Gemini＋人工微調（${cmp.gt.length} 框）</span>
            <div class="stage">
              <img src="${imgSrc}" loading="lazy" />
              ${renderSvg(cmp.gt, false)}
            </div>
          </div>
          <div class="pane">
            <span class="pane-label yolo">右：YOLO11n ONNX（${cmp.preds.length} 框）</span>
            <div class="stage">
              <img src="${imgSrc}" loading="lazy" />
              ${renderSvg(cmp.preds, true)}
            </div>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function openLb(idx) {
  if (idx < 0 || idx >= FILTERED.length) return;
  LB_IDX = idx;
  const { rec, cmp } = FILTERED[idx];
  const imgSrc = `/img/${rec.bucket}/${encodeURIComponent(rec.filename)}`;
  document.getElementById("lbGrid").innerHTML = `
    <div class="lb-pane">
      <span class="pane-label gt">Gemini＋人工微調（${cmp.gt.length} 框）</span>
      <img src="${imgSrc}" />
      ${renderSvg(cmp.gt, false)}
    </div>
    <div class="lb-pane">
      <span class="pane-label yolo">YOLO11n ONNX（${cmp.preds.length} 框）</span>
      <img src="${imgSrc}" />
      ${renderSvg(cmp.preds, true)}
    </div>
  `;
  document.getElementById("lbTitle").textContent = `${idx + 1} / ${FILTERED.length} — ${rec.filename} (${rec.split.toUpperCase()})`;
  document.getElementById("lb").classList.add("open");
}

function closeLb() { document.getElementById("lb").classList.remove("open"); LB_IDX = -1; }
document.getElementById("lbPrev").onclick = () => openLb((LB_IDX - 1 + FILTERED.length) % FILTERED.length);
document.getElementById("lbNext").onclick = () => openLb((LB_IDX + 1) % FILTERED.length);
document.getElementById("lbClose").onclick = closeLb;
document.getElementById("lb").onclick = (e) => { if (e.target.id === "lb") closeLb(); };
window.addEventListener("keydown", (e) => {
  if (LB_IDX < 0) return;
  if (e.key === "Escape") closeLb();
  else if (e.key === "ArrowLeft") openLb((LB_IDX - 1 + FILTERED.length) % FILTERED.length);
  else if (e.key === "ArrowRight") openLb((LB_IDX + 1) % FILTERED.length);
});

for (const id of ["fSplit", "fDiff", "fCat", "fConf", "fSearch"]) {
  document.getElementById(id).addEventListener("input", render);
}

async function init() {
  const resp = await fetch("/api/compare");
  if (!resp.ok) {
    document.getElementById("stats").textContent = "尚未產出 YOLO 對比資料，請先執行 compare_yolo_vs_gemini.py";
    return;
  }
  DATA = await resp.json();
  document.getElementById("modelPill").textContent = `${DATA.model} · ${DATA.ms_per_image} ms/張 (ONNX CPU)`;
  render();
}
void init();
</script>
</body>
</html>
"""


HTML_COMPARE_V2 = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>三欄視覺對比：標準答案 vs exp01 vs exp02（20 未見頻道 Val）</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Noto Sans TC", sans-serif;
    background: #09090b; color: #f4f4f5; min-height: 100vh;
  }
  header {
    position: sticky; top: 0; z-index: 20; background: rgba(12,12,15,.95); backdrop-filter: blur(8px);
    border-bottom: 1px solid #27272a; padding: 12px 18px;
  }
  .top-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  h1 { margin: 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(99,102,241,.22); color: #c7d2fe; }
  a.nav-btn {
    text-decoration: none; font-size: 12px; color: #d4d4d8; background: #18181b;
    border: 1px solid #3f3f46; border-radius: 8px; padding: 5px 10px;
  }
  a.nav-btn:hover { background: #27272a; }
  .filters { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
  select, input[type="search"] {
    background: #18181b; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 10px; font-size: 12px; outline: none;
  }
  .slider-wrap {
    display: inline-flex; align-items: center; gap: 8px; background: #18181b;
    border: 1px solid #3f3f46; border-radius: 8px; padding: 4px 10px; font-size: 12px;
  }
  .stats { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 8px; font-size: 12px; color: #a1a1aa; }
  .stats b { color: #f4f4f5; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; vertical-align: middle; }
  .dot.tc { background: #22c55e; }
  .dot.bs { background: #f59e0b; }

  .list { display: flex; flex-direction: column; gap: 14px; padding: 16px 18px 40px; max-width: 1700px; margin: 0 auto; }
  .row-card {
    background: #141418; border: 1px solid #27272a; border-radius: 12px; overflow: hidden;
    cursor: pointer; transition: border-color .15s;
  }
  .row-card:hover { border-color: #6366f1; }
  .row-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 12px; border-bottom: 1px solid #232329; font-size: 12px;
  }
  .tri-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 2px; background: #27272a; }
  .pane { background: #000; position: relative; }
  .pane-label {
    position: absolute; top: 6px; left: 6px; z-index: 4; padding: 2px 7px; border-radius: 6px;
    font-size: 11px; font-weight: 600; background: rgba(9,9,11,.84); border: 1px solid #3f3f46;
  }
  .pane-label.gt { color: #93c5fd; border-color: rgba(59,130,246,.5); }
  .pane-label.e1 { color: #fda4af; border-color: rgba(244,63,94,.45); }
  .pane-label.e2 { color: #86efac; border-color: rgba(34,197,94,.55); }
  .stage { position: relative; width: 100%; line-height: 0; }
  .stage img { width: 100%; height: auto; display: block; }
  .stage svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }

  .badges { display: flex; flex-wrap: wrap; gap: 5px; }
  .b { font-size: 11px; padding: 2px 7px; border-radius: 5px; font-weight: 600; }
  .b.better { background: rgba(34,197,94,.22); color: #86efac; }
  .b.worse { background: rgba(239,68,68,.22); color: #fca5a5; }
  .b.ok { background: rgba(59,130,246,.2); color: #93c5fd; }
  .b.diff { background: rgba(245,158,11,.2); color: #fcd34d; }

  .lb {
    position: fixed; inset: 0; z-index: 50; background: rgba(0,0,0,.94); display: none;
    flex-direction: column; align-items: center; justify-content: center; padding: 16px;
  }
  .lb.open { display: flex; }
  .lb-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; width: 97vw; max-height: 82vh; align-items: center; }
  .lb-pane { position: relative; background: #000; border-radius: 8px; overflow: hidden; line-height: 0; }
  .lb-pane img { width: 100%; max-height: 76vh; object-fit: contain; display: block; }
  .lb-pane svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .lb-bar { margin-top: 12px; display: flex; align-items: center; gap: 12px; font-size: 13px; }
  .lb-bar button {
    background: #27272a; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 8px;
    padding: 6px 12px; cursor: pointer; font-size: 12px;
  }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1>
      <span>三欄對比：標準答案 vs. exp01 (v1) vs. exp02 (v2)</span>
      <span class="pill" id="metaPill">載入中...</span>
    </h1>
    <div style="display:flex;align-items:center;gap:10px;font-size:12px;">
      <span><span class="dot tc"></span>title_card</span>
      <span><span class="dot bs"></span>burned_subtitle</span>
      <a class="nav-btn" href="/compare">v1 舊對比</a>
      <a class="nav-btn" href="/">標註編輯器</a>
    </div>
  </div>
  <div class="filters">
    <select id="fFilter">
      <option value="all">全部 198 張 Val（20 未見頻道）</option>
      <option value="exp02_better">🔥 exp02 明顯進步（誤差比 exp01 少）</option>
      <option value="exp02_err">⚠️ exp02 仍有誤差（漏抓／多抓／類別不同）</option>
      <option value="exp02_worse">exp02 退步（誤差比 exp01 多）</option>
      <option value="exp02_perfect">✅ exp02 完全吻合</option>
    </select>
    <select id="fCat">
      <option value="all">全部類別</option>
      <option value="jp_variety_vlog">jp_variety_vlog</option>
      <option value="jp_howto_sports">jp_howto_sports</option>
      <option value="kr_vlog_food">kr_vlog_food</option>
      <option value="en_explainer_slides">en_explainer_slides</option>
      <option value="shorts_vertical">shorts_vertical</option>
    </select>
    <div class="slider-wrap">
      <span>信心度門檻：</span>
      <input id="fConf" type="range" min="0.15" max="0.80" step="0.05" value="0.35" />
      <b id="confVal">0.35</b>
    </div>
    <input id="fSearch" type="search" placeholder="搜尋檔名 / video_id..." />
  </div>
  <div class="stats" id="stats"></div>
</header>

<main class="list" id="list"></main>

<div class="lb" id="lb">
  <div class="lb-grid" id="lbGrid"></div>
  <div class="lb-bar">
    <button id="lbPrev">← 上一張</button>
    <span id="lbTitle"></span>
    <button id="lbNext">下一張 →</button>
    <button id="lbClose">關閉（Esc）</button>
  </div>
</div>

<script>
let DATA = null;
let FILTERED = [];
let LB_IDX = -1;

function boxIoU(a, b) {
  const iy1 = Math.max(a.ymin, b.ymin), ix1 = Math.max(a.xmin, b.xmin);
  const iy2 = Math.min(a.ymax, b.ymax), ix2 = Math.min(a.xmax, b.xmax);
  const inter = Math.max(0, iy2 - iy1) * Math.max(0, ix2 - ix1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.ymax - a.ymin) * Math.max(0, a.xmax - a.xmin);
  const areaB = Math.max(0, b.ymax - b.ymin) * Math.max(0, b.xmax - b.xmin);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function evalPreds(gt, rawPreds, conf) {
  const preds = (rawPreds || []).filter((p) => p.conf >= conf);
  const used = new Set();
  let exact = 0, clsDiff = 0, missed = 0;
  for (const g of gt) {
    let bestJ = -1, bestIou = 0;
    preds.forEach((p, j) => {
      if (used.has(j)) return;
      const iou = boxIoU(g, p);
      if (iou >= 0.45 && iou > bestIou) { bestIou = iou; bestJ = j; }
    });
    if (bestJ >= 0) {
      used.add(bestJ);
      if (preds[bestJ].label === g.label) exact++;
      else clsDiff++;
    } else missed++;
  }
  const extra = preds.length - used.size;
  const errors = clsDiff + missed + extra;
  return { preds, exact, clsDiff, missed, extra, errors, perfect: errors === 0 };
}

function renderSvg(boxes, showConf) {
  if (!boxes.length) return "";
  return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${boxes.map((b) => {
    const isTc = b.label === "title_card";
    const color = isTc ? "#22c55e" : "#f59e0b";
    const fill = isTc ? "rgba(34,197,94,0.14)" : "rgba(245,158,11,0.16)";
    const tag = (isTc ? "TC" : "SUB") + (showConf && b.conf != null ? ` ${b.conf.toFixed(2)}` : "");
    const tagW = showConf ? 124 : 64;
    return `<rect x="${b.xmin}" y="${b.ymin}" width="${b.xmax - b.xmin}" height="${b.ymax - b.ymin}" fill="${fill}" stroke="${color}" stroke-width="5"/>` +
           `<rect x="${b.xmin}" y="${Math.max(0, b.ymin - 34)}" width="${tagW}" height="32" fill="${color}" rx="4"/>` +
           `<text x="${b.xmin + 6}" y="${Math.max(24, b.ymin - 10)}" fill="#09090b" font-size="22" font-weight="700" font-family="sans-serif">${tag}</text>`;
  }).join("")}</svg>`;
}

function render() {
  if (!DATA) return;
  const mode = document.getElementById("fFilter").value;
  const cat = document.getElementById("fCat").value;
  const conf = parseFloat(document.getElementById("fConf").value);
  const q = document.getElementById("fSearch").value.trim().toLowerCase();
  document.getElementById("confVal").textContent = conf.toFixed(2);

  let e1Perf = 0, e2Perf = 0, e1Err = 0, e2Err = 0, e2BetterCnt = 0, e2WorseCnt = 0, tot = 0;
  FILTERED = [];

  for (const rec of DATA.records) {
    if (cat !== "all" && rec.category !== cat) continue;
    if (q && !rec.filename.toLowerCase().includes(q)) continue;
    const c1 = evalPreds(rec.gt, rec.exp01, conf);
    const c2 = evalPreds(rec.gt, rec.exp02, conf);
    tot++;
    if (c1.perfect) e1Perf++;
    if (c2.perfect) e2Perf++;
    e1Err += c1.errors; e2Err += c2.errors;
    if (c2.errors < c1.errors) e2BetterCnt++;
    if (c2.errors > c1.errors) e2WorseCnt++;

    if (mode === "exp02_better" && !(c2.errors < c1.errors)) continue;
    if (mode === "exp02_worse" && !(c2.errors > c1.errors)) continue;
    if (mode === "exp02_err" && c2.perfect) continue;
    if (mode === "exp02_perfect" && !c2.perfect) continue;
    FILTERED.push({ rec, c1, c2 });
  }

  document.getElementById("stats").innerHTML = `
    <span>顯示：<b>${FILTERED.length}</b> / ${tot} 張</span>
    <span>exp01 完全吻合：<b>${e1Perf}/${tot}</b>（總誤差 ${e1Err}）</span>
    <span style="color:#86efac;">exp02 完全吻合：<b>${e2Perf}/${tot}</b>（總誤差 ${e2Err}）</span>
    <span>exp02 勝出：<b>${e2BetterCnt}</b> 張 ｜ exp01 勝出：<b>${e2WorseCnt}</b> 張</span>
  `;

  document.getElementById("list").innerHTML = FILTERED.map(({ rec, c1, c2 }, idx) => {
    const badges = [];
    if (c2.errors < c1.errors) badges.push(`<span class="b better">🔥 exp02 進步（誤差 ${c1.errors} → ${c2.errors}）</span>`);
    else if (c2.errors > c1.errors) badges.push(`<span class="b worse">exp02 退步（誤差 ${c1.errors} → ${c2.errors}）</span>`);
    else if (c2.perfect) badges.push(`<span class="b ok">兩版皆完全吻合</span>`);
    else badges.push(`<span class="b diff">exp02 誤差：漏 ${c2.missed} / 多 ${c2.extra} / 類異 ${c2.clsDiff}</span>`);

    const src = `/img_v2_val/${encodeURIComponent(rec.filename)}`;
    return `
      <div class="row-card" onclick="openLb(${idx})">
        <div class="row-head">
          <span style="font-weight:600;color:#e4e4e7;">${rec.filename}</span>
          <div class="badges">${badges.join("")}</div>
        </div>
        <div class="tri-grid">
          <div class="pane">
            <span class="pane-label gt">標準答案（${rec.gt.length} 框）</span>
            <div class="stage"><img src="${src}" loading="lazy" />${renderSvg(rec.gt, false)}</div>
          </div>
          <div class="pane">
            <span class="pane-label e1">exp01 / v1（${c1.preds.length} 框｜誤差 ${c1.errors}）</span>
            <div class="stage"><img src="${src}" loading="lazy" />${renderSvg(c1.preds, true)}</div>
          </div>
          <div class="pane">
            <span class="pane-label e2">exp02 / v2（${c2.preds.length} 框｜誤差 ${c2.errors}）</span>
            <div class="stage"><img src="${src}" loading="lazy" />${renderSvg(c2.preds, true)}</div>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function openLb(idx) {
  if (idx < 0 || idx >= FILTERED.length) return;
  LB_IDX = idx;
  const { rec, c1, c2 } = FILTERED[idx];
  const src = `/img_v2_val/${encodeURIComponent(rec.filename)}`;
  document.getElementById("lbGrid").innerHTML = `
    <div class="lb-pane"><span class="pane-label gt">標準答案（${rec.gt.length} 框）</span><img src="${src}" />${renderSvg(rec.gt, false)}</div>
    <div class="lb-pane"><span class="pane-label e1">exp01 / v1（${c1.preds.length} 框）</span><img src="${src}" />${renderSvg(c1.preds, true)}</div>
    <div class="lb-pane"><span class="pane-label e2">exp02 / v2（${c2.preds.length} 框）</span><img src="${src}" />${renderSvg(c2.preds, true)}</div>
  `;
  document.getElementById("lbTitle").textContent = `${idx + 1} / ${FILTERED.length} — ${rec.filename}`;
  document.getElementById("lb").classList.add("open");
}

function closeLb() { document.getElementById("lb").classList.remove("open"); LB_IDX = -1; }
document.getElementById("lbPrev").onclick = () => openLb((LB_IDX - 1 + FILTERED.length) % FILTERED.length);
document.getElementById("lbNext").onclick = () => openLb((LB_IDX + 1) % FILTERED.length);
document.getElementById("lbClose").onclick = closeLb;
document.getElementById("lb").onclick = (e) => { if (e.target.id === "lb") closeLb(); };
window.addEventListener("keydown", (e) => {
  if (LB_IDX < 0) return;
  if (e.key === "Escape") closeLb();
  else if (e.key === "ArrowLeft") openLb((LB_IDX - 1 + FILTERED.length) % FILTERED.length);
  else if (e.key === "ArrowRight") openLb((LB_IDX + 1) % FILTERED.length);
});
for (const id of ["fFilter", "fCat", "fConf", "fSearch"]) {
  document.getElementById(id).addEventListener("input", render);
}

async function init() {
  const resp = await fetch("/api/compare_v2");
  if (!resp.ok) {
    document.getElementById("stats").textContent = "尚未產出 compare_v2_val.json";
    return;
  }
  DATA = await resp.json();
  document.getElementById("metaPill").textContent = `${DATA.dataset} · exp02 ${DATA.exp02_ms} ms/張 (ONNX CPU)`;
  render();
}
void init();
</script>
</body>
</html>
"""


def make_handler(batch_dir: Path):
    candidates_dir = batch_dir / "frames" / "candidates"
    negatives_dir = batch_dir / "frames" / "negatives"
    labels_dir = batch_dir / "prelabels" / "labels"
    compare_json = batch_dir / "prelabels" / "yolo_v1_compare.json"
    compare_v2_json = ROOT / "experiments" / "exp02_yolo11n_640_v2" / "compare_v2_val.json"
    v2_val_img_dir = ROOT / "exports" / "yolo_dataset_v2" / "images" / "val"
    labels_dir.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_bytes(HTML_APP.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/compare":
                self._send_bytes(HTML_COMPARE.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/compare":
                if not compare_json.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(compare_json.read_bytes(), "application/json; charset=utf-8")
                return

            if path == "/compare_v2":
                self._send_bytes(HTML_COMPARE_V2.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/compare_v2":
                if not compare_v2_json.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(compare_v2_json.read_bytes(), "application/json; charset=utf-8")
                return

            if path.startswith("/img_v2_val/"):
                fname = urllib.parse.unquote(path[len("/img_v2_val/"):])
                if "/" in fname or "\\" in fname or ".." in fname:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                target = v2_val_img_dir / fname
                if target.is_file():
                    mime = mimetypes.guess_type(target.name)[0] or "image/jpeg"
                    self._send_bytes(target.read_bytes(), mime)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if path == "/api/items":
                items: list[dict[str, Any]] = []
                for bucket, folder in [("candidates", candidates_dir), ("negatives", negatives_dir)]:
                    if not folder.is_dir():
                        continue
                    for img in sorted(folder.glob("*.jpg")):
                        boxes = load_yolo_labels(labels_dir / f"{img.stem}.txt")
                        items.append(
                            {
                                "filename": img.name,
                                "src": f"/img/{bucket}/{urllib.parse.quote(img.name)}",
                                "bucket": bucket,
                                "category": img.name.split("__")[0],
                                "boxes": boxes,
                            }
                        )
                payload = json.dumps(
                    {"batch": batch_dir.name, "items": items}, ensure_ascii=False
                ).encode("utf-8")
                self._send_bytes(payload, "application/json; charset=utf-8")
                return

            if path.startswith("/img/"):
                parts = path.split("/", 3)
                if len(parts) == 4:
                    bucket = parts[2]
                    fname = urllib.parse.unquote(parts[3])
                    if "/" in fname or "\\" in fname or ".." in fname:
                        self.send_error(HTTPStatus.BAD_REQUEST)
                        return
                    folder = candidates_dir if bucket == "candidates" else negatives_dir
                    target = folder / fname
                    if target.is_file():
                        mime = mimetypes.guess_type(target.name)[0] or "image/jpeg"
                        self._send_bytes(target.read_bytes(), mime)
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                filename = str(data.get("filename", ""))
                boxes = data.get("boxes", [])
                if not filename or "/" in filename or "\\" in filename or ".." in filename:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                stem = Path(filename).stem
                save_yolo_labels(labels_dir / f"{stem}.txt", boxes)
                self._send_bytes(b'{"ok":true}', "application/json")
            except Exception as e:
                self._send_bytes(
                    json.dumps({"ok": False, "error": str(e)}).encode("utf-8"),
                    "application/json",
                    status=400,
                )

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Start local Canvas YOLO review/edit server.")
    parser.add_argument("--batch", default="2026-12-02")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    batch_dir = Path(args.batch)
    if not batch_dir.is_dir():
        batch_dir = BATCHES_DIR / args.batch
    if not batch_dir.is_dir():
        print(f"ERROR: batch directory not found: {args.batch}", file=sys.stderr)
        return 1

    server = ThreadingHTTPServer((args.host, args.port), make_handler(batch_dir))
    print(
        f"Canvas YOLO reviewer ready at: http://{args.host}:{args.port}/ (batch: {batch_dir.name})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
