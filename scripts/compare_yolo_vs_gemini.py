#!/usr/bin/env python3
"""
Run trained YOLO11n ONNX model on a batch's frames and compare predictions against
Gemini+User ground-truth labels, saving detailed JSON for side-by-side visual inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"
EXPORTS_DIR = ROOT / "exports"
CLASS_NAMES = ["title_card", "burned_subtitle"]


def load_gt_boxes(label_path: Path) -> list[dict[str, Any]]:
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
        boxes.append(
            {
                "label": CLASS_NAMES[cid],
                "class_id": cid,
                "xmin": round(max(0.0, min(1000.0, (cx - w / 2.0) * 1000.0)), 1),
                "ymin": round(max(0.0, min(1000.0, (cy - h / 2.0) * 1000.0)), 1),
                "xmax": round(max(0.0, min(1000.0, (cx + w / 2.0) * 1000.0)), 1),
                "ymax": round(max(0.0, min(1000.0, (cy + h / 2.0) * 1000.0)), 1),
            }
        )
    return boxes


def box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    iy1 = max(a["ymin"], b["ymin"])
    ix1 = max(a["xmin"], b["xmin"])
    iy2 = min(a["ymax"], b["ymax"])
    ix2 = min(a["xmax"], b["xmax"])
    inter = max(0.0, iy2 - iy1) * max(0.0, ix2 - ix1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a["ymax"] - a["ymin"]) * max(0.0, a["xmax"] - a["xmin"])
    area_b = max(0.0, b["ymax"] - b["ymin"]) * max(0.0, b["xmax"] - b["xmin"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_at_conf(
    records: list[dict[str, Any]],
    split_filter: str,
    conf_thresh: float,
    iou_thresh: float = 0.45,
) -> dict[str, int]:
    exact = cls_mismatch = missed = extra = imgs_perfect = imgs_total = 0
    for rec in records:
        if split_filter != "all" and rec["split"] != split_filter:
            continue
        imgs_total += 1
        gt = rec["gt"]
        preds = [p for p in rec["preds"] if p["conf"] >= conf_thresh]
        used_preds: set[int] = set()
        img_err = False

        for g in gt:
            best_j = -1
            best_iou = 0.0
            for j, p in enumerate(preds):
                if j in used_preds:
                    continue
                iou = box_iou(g, p)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_preds.add(best_j)
                if preds[best_j]["label"] == g["label"]:
                    exact += 1
                else:
                    cls_mismatch += 1
                    img_err = True
            else:
                missed += 1
                img_err = True

        unmatched = len(preds) - len(used_preds)
        if unmatched > 0:
            extra += unmatched
            img_err = True

        if not img_err:
            imgs_perfect += 1

    return {
        "images": imgs_total,
        "perfect_images": imgs_perfect,
        "exact_matches": exact,
        "class_mismatches": cls_mismatch,
        "missed_gt": missed,
        "extra_fp": extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare YOLO11n ONNX predictions vs Gemini labels.")
    parser.add_argument("--batch", default="2026-12-02")
    parser.add_argument("--dataset", default="yolo_dataset_v1")
    parser.add_argument("--model", default=str(EXPORTS_DIR / "models" / "yolo11n_cards_v1_best.onnx"))
    parser.add_argument("--min-conf", type=float, default=0.15)
    args = parser.parse_args()

    batch_dir = BATCHES_DIR / args.batch
    model_path = Path(args.model)
    split_manifest_path = EXPORTS_DIR / args.dataset / "split_manifest.json"

    if not batch_dir.is_dir():
        print(f"ERROR: batch dir not found: {batch_dir}", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        return 1

    val_videos: set[str] = set()
    if split_manifest_path.is_file():
        sm = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        for cat_info in (sm.get("split", {}).get("per_category_videos") or {}).values():
            val_videos.update(cat_info.get("val") or [])

    candidates_dir = batch_dir / "frames" / "candidates"
    negatives_dir = batch_dir / "frames" / "negatives"
    labels_dir = batch_dir / "prelabels" / "labels"

    all_images: list[tuple[str, Path]] = []
    for bucket, folder in [("candidates", candidates_dir), ("negatives", negatives_dir)]:
        if folder.is_dir():
            for p in sorted(folder.glob("*.jpg")):
                all_images.append((bucket, p))

    print(f"Loading ONNX model: {model_path} ({model_path.stat().st_size / 1024 / 1024:.2f} MB)")
    model = YOLO(str(model_path), task="detect")

    t0 = time.perf_counter()
    paths = [str(p) for _, p in all_images]
    results = model.predict(source=paths, imgsz=640, conf=args.min_conf, iou=0.5, verbose=False)
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(1, len(all_images))) * 1000.0
    print(f"Inferred {len(all_images)} images in {elapsed:.2f}s ({ms_per_img:.1f} ms/img on ONNX CPU)")

    records: list[dict[str, Any]] = []
    for (bucket, img_path), res in zip(all_images, results):
        parts = img_path.stem.split("__")
        cat = parts[0] if len(parts) >= 1 else "unknown"
        vid = parts[1] if len(parts) >= 2 else img_path.stem
        split = "val" if vid in val_videos else "train"
        gt_boxes = load_gt_boxes(labels_dir / f"{img_path.stem}.txt")

        h, w = res.orig_shape
        preds: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list = res.boxes.xyxy.cpu().tolist()
            cls_list = res.boxes.cls.cpu().tolist()
            conf_list = res.boxes.conf.cpu().tolist()
            for xyxy, c_raw, conf in zip(xyxy_list, cls_list, conf_list):
                cid = int(c_raw)
                if cid < 0 or cid >= len(CLASS_NAMES):
                    continue
                x1, y1, x2, y2 = xyxy
                preds.append(
                    {
                        "label": CLASS_NAMES[cid],
                        "class_id": cid,
                        "conf": round(float(conf), 3),
                        "xmin": round(max(0.0, min(1000.0, (x1 / w) * 1000.0)), 1),
                        "ymin": round(max(0.0, min(1000.0, (y1 / h) * 1000.0)), 1),
                        "xmax": round(max(0.0, min(1000.0, (x2 / w) * 1000.0)), 1),
                        "ymax": round(max(0.0, min(1000.0, (y2 / h) * 1000.0)), 1),
                    }
                )

        records.append(
            {
                "filename": img_path.name,
                "bucket": bucket,
                "category": cat,
                "video_id": vid,
                "split": split,
                "gt": gt_boxes,
                "preds": preds,
            }
        )

    out_path = batch_dir / "prelabels" / "yolo_v1_compare.json"
    out_path.write_text(
        json.dumps(
            {
                "batch": args.batch,
                "model": model_path.name,
                "ms_per_image": round(ms_per_img, 1),
                "records": records,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for split_name in ("val", "train"):
        print(f"\n=== Comparison on [{split_name.upper()}] ===")
        for conf in (0.30, 0.40, 0.50):
            s = evaluate_at_conf(records, split_name, conf)
            print(
                f"  conf>={conf:.2f} | perfect_imgs={s['perfect_images']}/{s['images']} | "
                f"exact={s['exact_matches']} | cls_diff={s['class_mismatches']} | "
                f"missed={s['missed_gt']} | extra_fp={s['extra_fp']}"
            )

    print(f"\nSaved comparison payload to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
