#!/usr/bin/env python3
"""
Step 4: Build a clean, leakage-free YOLO11 dataset from one or more date batches.
- Merges selected date batches (or --all batches under batches/)
- Strictly splits Train / Val by video_id (stratified per category) to prevent data leakage
- Validates and normalizes all YOLO .txt labels
- Exports standard YOLO directory + ready-to-upload .zip archive for Google Drive / Colab
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"
EXPORTS_DIR = ROOT / "exports"

CLASS_NAMES = ["title_card", "burned_subtitle"]


def parse_frame_identity(filename: str) -> tuple[str, str]:
    """
    Extracts (category, video_id) from `<category>__<video_id>__f<nn>.jpg`.
    """
    stem = Path(filename).stem
    parts = stem.split("__")
    if len(parts) >= 3:
        return parts[0], parts[1]
    if len(parts) == 2:
        return parts[0], parts[1]
    return "unknown", stem


def sanitize_yolo_label_lines(label_path: Path) -> list[str]:
    if not label_path.is_file():
        return []
    cleaned: list[str] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        if cid < 0 or cid >= len(CLASS_NAMES):
            continue
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        if w < 0.005 or h < 0.005:
            continue
        cleaned.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return cleaned


def collect_batch_samples(batch_dirs: list[Path]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen_stems: set[str] = set()

    for bdir in batch_dirs:
        labels_dir = bdir / "prelabels" / "labels"
        if not labels_dir.is_dir():
            print(f"[SKIP] {bdir.name}: missing prelabels/labels/", file=sys.stderr)
            continue

        for bucket in ("candidates", "negatives"):
            img_dir = bdir / "frames" / bucket
            if not img_dir.is_dir():
                continue
            for img_path in sorted(img_dir.glob("*.jpg")):
                # Prefix with batch name only if stem collides across batches
                stem = img_path.stem
                unique_stem = stem if stem not in seen_stems else f"{bdir.name}__{stem}"
                seen_stems.add(unique_stem)

                cat, vid = parse_frame_identity(img_path.name)
                lbl_path = labels_dir / f"{stem}.txt"
                label_lines = sanitize_yolo_label_lines(lbl_path)
                samples.append(
                    {
                        "batch": bdir.name,
                        "bucket": bucket,
                        "category": cat,
                        "video_id": vid,
                        "unique_stem": unique_stem,
                        "image_path": img_path,
                        "label_lines": label_lines,
                    }
                )

    return samples


def stratified_group_split(
    samples: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Splits REAL samples into train and val strictly by video_id, stratified by category.
    Any synthetic batch (`'synth'` in batch name or category) is ALWAYS placed in train only,
    keeping Val 100% pure real unseen YouTube channels!
    """
    rng = random.Random(seed)
    real_samples = [
        s for s in samples if "synth" not in s["batch"].lower() and "synth" not in s["category"].lower()
    ]
    synth_samples = [
        s for s in samples if "synth" in s["batch"].lower() or "synth" in s["category"].lower()
    ]

    cat_to_videos: dict[str, set[str]] = defaultdict(set)
    for s in real_samples:
        cat_to_videos[s["category"]].add(s["video_id"])

    val_videos: set[str] = set()
    train_videos: set[str] = set()
    per_cat_videos: dict[str, dict[str, list[str]]] = {}

    for cat in sorted(cat_to_videos.keys()):
        vids = sorted(cat_to_videos[cat])
        rng.shuffle(vids)
        if len(vids) >= 2:
            n_val = max(1, int(round(len(vids) * val_ratio)))
            n_val = min(n_val, len(vids) - 1)
        else:
            n_val = 0
        v_val = sorted(vids[:n_val])
        v_train = sorted(vids[n_val:])
        val_videos.update(v_val)
        train_videos.update(v_train)
        per_cat_videos[cat] = {"train": v_train, "val": v_val}

    # Guarantee strict disjointness even if same video_id somehow appeared under 2 categories
    overlap = train_videos & val_videos
    train_videos -= overlap

    train_samples = [s for s in real_samples if s["video_id"] not in val_videos] + synth_samples
    val_samples = [s for s in real_samples if s["video_id"] in val_videos]

    meta = {
        "seed": seed,
        "val_ratio": val_ratio,
        "train_real_video_count": len(train_videos),
        "val_real_video_count": len(val_videos),
        "train_synth_image_count": len(synth_samples),
        "overlap_video_count": len(
            set(s["video_id"] for s in train_samples) & set(s["video_id"] for s in val_samples)
        ),
        "per_category_videos": per_cat_videos,
    }
    return train_samples, val_samples, meta


def summarize_split(samples: list[dict[str, Any]]) -> dict[str, Any]:
    class_boxes = Counter()
    class_imgs = Counter()
    cat_imgs = Counter()
    empty_imgs = 0

    for s in samples:
        cat_imgs[s["category"]] += 1
        lines = s["label_lines"]
        if not lines:
            empty_imgs += 1
            continue
        present = set()
        for line in lines:
            cid = int(line.split()[0])
            cname = CLASS_NAMES[cid]
            class_boxes[cname] += 1
            present.add(cname)
        for cname in present:
            class_imgs[cname] += 1

    return {
        "images": len(samples),
        "videos": len(set(s["video_id"] for s in samples)),
        "empty_negative_images": empty_imgs,
        "boxes_by_class": {c: class_boxes[c] for c in CLASS_NAMES},
        "images_with_class": {c: class_imgs[c] for c in CLASS_NAMES},
        "images_by_category": dict(sorted(cat_imgs.items())),
    }


def write_dataset(
    out_dir: Path,
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    split_meta: dict[str, Any],
    batches_used: list[str],
) -> tuple[Path, Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split_name, split_samples in [("train", train_samples), ("val", val_samples)]:
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for s in split_samples:
            stem = s["unique_stem"]
            shutil.copy2(s["image_path"], img_out / f"{stem}.jpg")
            lines = s["label_lines"]
            (lbl_out / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

    dataset_name = out_dir.name
    data_yaml = "\n".join(
        [
            f"path: /content/{dataset_name}",
            "train: images/train",
            "val: images/val",
            "",
            "names:",
            "  0: title_card",
            "  1: burned_subtitle",
            "",
        ]
    )
    (out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    manifest = {
        "dataset_name": dataset_name,
        "batches": batches_used,
        "classes": CLASS_NAMES,
        "split": split_meta,
        "stats": {
            "train": summarize_split(train_samples),
            "val": summarize_split(val_samples),
        },
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    zip_path = out_dir.parent / f"{dataset_name}.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(out_dir.parent)
                zf.write(file_path, arcname)

    return out_dir, zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-free YOLO11 dataset & zip archive.")
    parser.add_argument(
        "--batches",
        nargs="*",
        default=[],
        help="Specific batch folder names under batches/ (e.g. 2026-12-02)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include all date batches under batches/ that have prelabels/labels/",
    )
    parser.add_argument("--name", default="yolo_dataset_v1", help="Output dataset name")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio by video_id (default 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split")
    args = parser.parse_args()

    batch_dirs: list[Path] = []
    if args.all or not args.batches:
        if BATCHES_DIR.is_dir():
            batch_dirs = sorted(
                p for p in BATCHES_DIR.iterdir() if p.is_dir() and (p / "prelabels" / "labels").is_dir()
            )
    else:
        for b in args.batches:
            p = Path(b)
            if not p.is_dir():
                p = BATCHES_DIR / b
            if not p.is_dir():
                print(f"ERROR: batch not found: {b}", file=sys.stderr)
                return 1
            batch_dirs.append(p)

    if not batch_dirs:
        print("ERROR: no labeled batches found.", file=sys.stderr)
        return 1

    samples = collect_batch_samples(batch_dirs)
    if not samples:
        print("ERROR: no images found in selected batches.", file=sys.stderr)
        return 1

    train_samples, val_samples, split_meta = stratified_group_split(
        samples, val_ratio=args.val_ratio, seed=args.seed
    )

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir, zip_path = write_dataset(
        EXPORTS_DIR / args.name,
        train_samples,
        val_samples,
        split_meta,
        [b.name for b in batch_dirs],
    )

    train_stats = summarize_split(train_samples)
    val_stats = summarize_split(val_samples)
    zip_mb = zip_path.stat().st_size / (1024 * 1024)

    print(f"=== Built {args.name} ===")
    print(f"Batches merged:       {[b.name for b in batch_dirs]}")
    print(f"Video ID overlap:     {split_meta['overlap_video_count']} (strictly leakage-free)")
    print(
        f"Train split:          {train_stats['images']} images ({train_stats['videos']} videos) | "
        f"title_card={train_stats['boxes_by_class']['title_card']} boxes, "
        f"burned_subtitle={train_stats['boxes_by_class']['burned_subtitle']} boxes, "
        f"empty={train_stats['empty_negative_images']}"
    )
    print(
        f"Val split:            {val_stats['images']} images ({val_stats['videos']} videos) | "
        f"title_card={val_stats['boxes_by_class']['title_card']} boxes, "
        f"burned_subtitle={val_stats['boxes_by_class']['burned_subtitle']} boxes, "
        f"empty={val_stats['empty_negative_images']}"
    )
    print(f"Output directory:     {out_dir}")
    print(f"Google Drive zip:     {zip_path} ({zip_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
