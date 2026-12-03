#!/usr/bin/env python3
"""
Run BOTH exp01 and exp02 ONNX models on the exact same 198-image (20 unseen channels)
yolo_dataset_v2 Val set and save a 3-way comparison JSON for visual inspection.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VAL_IMG_DIR = ROOT / "exports" / "yolo_dataset_v2" / "images" / "val"
VAL_LBL_DIR = ROOT / "exports" / "yolo_dataset_v2" / "labels" / "val"
EXP01_ONNX = ROOT / "experiments" / "exp01_yolo11n_640_v1" / "weights" / "best.onnx"
EXP02_ONNX = ROOT / "experiments" / "exp02_yolo11n_640_v2" / "weights" / "best.onnx"
OUT_JSON = ROOT / "experiments" / "exp02_yolo11n_640_v2" / "compare_v2_val.json"

CLASS_NAMES = ["title_card", "burned_subtitle"]


def load_gt(label_path: Path) -> list[dict[str, Any]]:
    if not label_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        if 0 <= cid < len(CLASS_NAMES):
            out.append(
                {
                    "label": CLASS_NAMES[cid],
                    "class_id": cid,
                    "xmin": round(max(0.0, min(1000.0, (cx - w / 2.0) * 1000.0)), 1),
                    "ymin": round(max(0.0, min(1000.0, (cy - h / 2.0) * 1000.0)), 1),
                    "xmax": round(max(0.0, min(1000.0, (cx + w / 2.0) * 1000.0)), 1),
                    "ymax": round(max(0.0, min(1000.0, (cy + h / 2.0) * 1000.0)), 1),
                }
            )
    return out


def infer_onnx(model_path: Path, img_paths: list[Path], min_conf: float = 0.15) -> tuple[list[list[dict[str, Any]]], float]:
    model = YOLO(str(model_path), task="detect")
    t0 = time.perf_counter()
    results = model.predict(
        source=[str(p) for p in img_paths],
        imgsz=640,
        conf=min_conf,
        iou=0.45,
        agnostic_nms=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    ms = (elapsed / max(1, len(img_paths))) * 1000.0

    all_preds: list[list[dict[str, Any]]] = []
    for res in results:
        h, w = res.orig_shape
        preds: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, c_raw, conf in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
            ):
                cid = int(c_raw)
                if 0 <= cid < len(CLASS_NAMES):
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
        all_preds.append(preds)
    return all_preds, round(ms, 1)


def main() -> int:
    imgs = sorted(VAL_IMG_DIR.glob("*.jpg"))
    print(f"Running exp01 & exp02 ONNX on {len(imgs)} unseen Val images...")
    p1, ms1 = infer_onnx(EXP01_ONNX, imgs)
    p2, ms2 = infer_onnx(EXP02_ONNX, imgs)
    print(f"Done! exp01={ms1} ms/img, exp02={ms2} ms/img (ONNX CPU, agnostic_nms=True)")

    records: list[dict[str, Any]] = []
    for img, preds1, preds2 in zip(imgs, p1, p2):
        cat = img.stem.split("__")[0]
        gt = load_gt(VAL_LBL_DIR / f"{img.stem}.txt")
        records.append(
            {
                "filename": img.name,
                "category": cat,
                "gt": gt,
                "exp01": preds1,
                "exp02": preds2,
            }
        )

    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "yolo_dataset_v2 (Val: 20 unseen channels, 198 images)",
                "exp01_ms": ms1,
                "exp02_ms": ms2,
                "records": records,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
