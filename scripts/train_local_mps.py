#!/usr/bin/env python3
"""
Local Apple Silicon (MPS) YOLO11n training, evaluation, and ONNX export script.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = ROOT / "exports"
RUNS_DIR = ROOT / "runs"
MODELS_DIR = EXPORTS_DIR / "models"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11n title-card detector locally on MPS.")
    parser.add_argument("--dataset", default="yolo_dataset_v1")
    parser.add_argument("--name", default="yolo11n_cards_v1")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    dataset_dir = (EXPORTS_DIR / args.dataset).resolve()
    if not dataset_dir.is_dir():
        print(f"ERROR: dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"PyTorch: {torch.__version__} | Selected device: {device}", flush=True)

    # Write local absolute-path data_local.yaml without touching Colab's data.yaml
    local_yaml = dataset_dir / "data_local.yaml"
    local_yaml.write_text(
        f"path: {dataset_dir}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: title_card\n"
        "  1: burned_subtitle\n",
        encoding="utf-8",
    )

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(RUNS_DIR / "yolo11n.pt"))
    model.train(
        data=str(local_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=20,
        device=device,
        workers=4,
        # Title-card specific augmentation settings
        fliplr=0.0,
        flipud=0.0,
        degrees=5.0,
        mosaic=0.8,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
    )

    run_out = RUNS_DIR / args.name
    best_pt = run_out / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"ERROR: best.pt not found at {best_pt}", file=sys.stderr)
        return 1

    print("\n=== Running Validation on Best Weights ===", flush=True)
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(
        data=str(local_yaml),
        imgsz=args.imgsz,
        device=device,
        project=str(RUNS_DIR),
        name=f"{args.name}_val",
        exist_ok=True,
    )

    print("\n=== Validation Summary ===")
    print(f"mAP@50:      {metrics.box.map50:.4f}")
    print(f"mAP@50-95:   {metrics.box.map:.4f}")
    for cls_id, cls_name in best_model.names.items():
        p, r, ap50, ap = metrics.box.class_result(cls_id)
        print(
            f"  [{cls_id}] {cls_name:16s} | P={p:.3f}  R={r:.3f}  mAP50={ap50:.3f}  mAP50-95={ap:.3f}"
        )

    print("\n=== Exporting Edge ONNX Model ===", flush=True)
    # Export on CPU for maximum ONNX graph compatibility
    onnx_model = YOLO(str(best_pt))
    exported_onnx = Path(
        onnx_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, device="cpu")
    )

    dest_pt = MODELS_DIR / f"{args.name}_best.pt"
    dest_onnx = MODELS_DIR / f"{args.name}_best.onnx"
    shutil.copy2(best_pt, dest_pt)
    shutil.copy2(exported_onnx, dest_onnx)

    print(f"\nDONE!")
    print(f"  PyTorch weights: {dest_pt} ({dest_pt.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  ONNX edge model: {dest_onnx} ({dest_onnx.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  Charts & preds:  {run_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
