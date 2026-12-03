#!/usr/bin/env python3
"""
Collect diverse 20-second 720p video-only clips across high title-card density categories
using yt-dlp + ffmpeg, ensuring 1 unique channel per clip, then extract 0.5 fps frames.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"


def resolve_working_binary(name: str) -> str:
    candidates: list[str] = []
    custom_bin_dir = os.environ.get("LUMA_BIN_DIR", "").strip()
    if custom_bin_dir:
        candidates.append(str(Path(custom_bin_dir).expanduser() / name))
    which_path = shutil.which(name)
    if which_path and which_path not in candidates:
        candidates.append(which_path)
    for cand in candidates:
        if not Path(cand).is_file():
            continue
        try:
            res = subprocess.run(
                [cand, "-version" if name == "ffmpeg" else "--version"],
                capture_output=True,
                timeout=8,
                check=False,
            )
            if res.returncode == 0:
                return cand
        except Exception:
            continue
    return candidates[0] if candidates else name


YT_DLP = resolve_working_binary("yt-dlp")
FFMPEG = resolve_working_binary("ffmpeg")

TARGET_PER_CATEGORY = 10
CLIP_DURATION_SEC = 20
FRAME_FPS = "0.5"  # 1 frame every 2 seconds => ~10 frames per 20s clip
MAX_WORKERS = 4

CATEGORIES: list[dict[str, Any]] = [
    {
        "name": "jp_variety_vlog",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "日本 Vlog テロップ 編集",
            "簡単 レシピ 料理 作り方 テロップ",
            "日本 ランキング 解説 まとめ",
            "旅行 Vlog 日本 グルメ",
        ],
    },
    {
        "name": "jp_howto_sports",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "スケボー ハウツー コツ 解説",
            "筋トレ 初心者 フォーム 解説",
            "カメラ 初心者 撮影 テクニック",
            "動画編集 テロップ 解説 初心者",
        ],
    },
    {
        "name": "kr_vlog_food",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "한국 일상 브이로그 자막",
            "간단 자취 요리 레시피",
            "서울 맛집 투어 브이로그",
            "일본 여행 브이로그 한국어",
        ],
    },
    {
        "name": "en_explainer_slides",
        "min_dur": 60,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "system design explained diagram",
            "tech comparison review benchmark chart",
            "how it works explained animation",
            "productivity tips presentation tutorial",
        ],
    },
    {
        "name": "shorts_vertical",
        "min_dur": 12,
        "max_dur": 65,
        "is_short": True,
        "queries": [
            "#shorts 豆知識 解説",
            "#shorts 簡単 レシピ",
            "#shorts 日常 雑学",
            "#shorts cooking hack",
            "#shorts tech tips",
            "#shorts 한국어 꿀팁",
        ],
    },
]


CATEGORIES_V2: list[dict[str, Any]] = [
    {
        "name": "jp_variety_vlog",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "日本 街頭インタビュー フルテロップ",
            "一人暮らし 料理 Vlog 字幕あり",
            "大食い グルメ レビュー テロップ",
            "バラエティ 企画 ドッキリ 字幕",
        ],
    },
    {
        "name": "jp_howto_sports",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "ゲーム実況 解説 フルテロップ 立ち回り",
            "ガジェット 開封 レビュー 比較",
            "スノボ 初心者 滑り方 コツ 解説",
            "英語 勉強法 解説 字幕",
        ],
    },
    {
        "name": "kr_vlog_food",
        "min_dur": 50,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "한국 요리 브이로그 한영자막",
            "자취생 일주일 식단 브이로그 자막",
            "편의점 신상 리뷰 먹방 자막",
            "올리브영 추천템 리뷰 브이로그",
        ],
    },
    {
        "name": "en_explainer_slides",
        "min_dur": 60,
        "max_dur": 1200,
        "is_short": False,
        "queries": [
            "video essay documentary analysis graphics",
            "unboxing review street camera test",
            "finance economics explained charts",
            "coding tutorial architecture walkthrough",
        ],
    },
    {
        "name": "shorts_vertical",
        "min_dur": 12,
        "max_dur": 65,
        "is_short": True,
        "queries": [
            "#shorts ゲーム 解説 豆知識",
            "#shorts 英語 フレーズ 解説",
            "#shorts 한국 요리 레시피",
            "#shorts street interview captions",
            "#shorts gadget review",
            "#shorts 雑学 まとめ",
        ],
    },
]


def load_manifests(
    current_batch_manifest: Path,
) -> tuple[set[str], set[str], dict[str, int]]:
    """
    Loads seen video_ids & channels across ALL batches (global dedupe),
    while counting per-category progress only for `current_batch_manifest`.
    """
    seen_ids: set[str] = set()
    seen_channels: set[str] = set()
    batch_cat_counts: dict[str, int] = {}

    manifest_files = sorted(BATCHES_DIR.glob("*/manifest.jsonl")) if BATCHES_DIR.exists() else []
    for mf in manifest_files:
        is_current = mf.resolve() == current_batch_manifest.resolve()
        for line in mf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = rec.get("video_id")
            ch = rec.get("channel_key")
            cat = rec.get("category")
            if vid:
                seen_ids.add(vid)
            if ch:
                seen_channels.add(ch)
            if is_current and cat:
                batch_cat_counts[cat] = batch_cat_counts.get(cat, 0) + 1

    return seen_ids, seen_channels, batch_cat_counts


def search_candidates(query: str, limit: int = 22) -> list[dict[str, Any]]:
    cmd = [
        YT_DLP,
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
        "--ignore-errors",
        f"ytsearch{limit}:{query}",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=35,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return []

    results: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        results.append(item)
    return results


def download_and_extract_clip(
    candidate: dict[str, Any],
    category: str,
    is_short: bool,
    batch_dir: Path,
) -> dict[str, Any] | None:
    vid = candidate["id"]
    url = candidate.get("url") or f"https://www.youtube.com/watch?v={vid}"
    if not url.startswith("http"):
        url = f"https://www.youtube.com/watch?v={vid}"

    dur = float(candidate.get("duration") or 0)
    if is_short or dur < 46:
        start_sec = max(2, int(min(5, max(0, dur - CLIP_DURATION_SEC))))
    else:
        start_sec = 20
    end_sec = start_sec + CLIP_DURATION_SEC
    if dur > 0 and end_sec > dur:
        end_sec = int(dur)
        start_sec = max(0, end_sec - CLIP_DURATION_SEC)

    clips_dir = batch_dir / "clips"
    raw_frames_dir = batch_dir / "frames" / "raw"
    cat_dir = clips_dir / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    # Download 20s video-only 720p slice
    fmt = "bestvideo[vcodec^=avc1][height<=720]/bestvideo[height<=720]/best[height<=720]"
    dl_cmd = [
        YT_DLP,
        "--no-playlist",
        "--no-warnings",
        "--no-part",
        "--ffmpeg-location",
        FFMPEG,
        "-f",
        fmt,
        "--download-sections",
        f"*{start_sec}-{end_sec}",
        "-o",
        str(cat_dir / f"{category}_{vid}.%(ext)s"),
        url,
    ]
    try:
        dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=75, check=False)
    except subprocess.TimeoutExpired:
        for leftover in cat_dir.glob(f"{category}_{vid}.*"):
            leftover.unlink(missing_ok=True)
        return None

    matched_clips = [
        p
        for p in cat_dir.glob(f"{category}_{vid}.*")
        if p.is_file() and not p.name.endswith(".part")
    ]
    if dl.returncode != 0 or not matched_clips:
        for leftover in cat_dir.glob(f"{category}_{vid}.*"):
            leftover.unlink(missing_ok=True)
        return None

    actual_clip = matched_clips[0]
    if actual_clip.stat().st_size < 10_000:
        actual_clip.unlink(missing_ok=True)
        return None

    # Normalize filename to .mp4 if already mp4, else keep actual extension
    clip_path = actual_clip

    # Extract 1 frame every 2 seconds (max 10 frames) into <batch>/frames/raw/
    raw_frames_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = raw_frames_dir / f"{category}__{vid}__f%02d.jpg"
    ff_cmd = [
        FFMPEG,
        "-y",
        "-v",
        "error",
        "-i",
        str(clip_path),
        "-t",
        str(CLIP_DURATION_SEC),
        "-vf",
        f"fps={FRAME_FPS},scale='min(1280,iw)':-2",
        "-q:v",
        "3",
        "-frames:v",
        "10",
        str(frame_pattern),
    ]
    try:
        ff = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired:
        clip_path.unlink(missing_ok=True)
        return None

    if ff.returncode != 0:
        clip_path.unlink(missing_ok=True)
        return None

    extracted = sorted(raw_frames_dir.glob(f"{category}__{vid}__f*.jpg"))
    if not extracted:
        clip_path.unlink(missing_ok=True)
        return None

    return {
        "batch": batch_dir.name,
        "video_id": vid,
        "category": category,
        "title": candidate.get("title") or "",
        "channel": candidate.get("channel") or candidate.get("uploader") or "",
        "channel_key": candidate["channel_key"],
        "source_url": url,
        "original_duration_sec": dur,
        "clip_start_sec": start_sec,
        "clip_end_sec": end_sec,
        "clip_path": str(clip_path.relative_to(batch_dir)),
        "clip_bytes": clip_path.stat().st_size,
        "frames": [p.name for p in extracted],
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect date-batched video title-card clips.")
    parser.add_argument(
        "--batch",
        default=time.strftime("%Y-%m-%d"),
        help="Batch folder name under batches/ (default: today YYYY-MM-DD)",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=TARGET_PER_CATEGORY,
        help="Target clips per category in this batch (default: 10)",
    )
    parser.add_argument(
        "--profile",
        choices=["v1", "v2"],
        default="v1",
        help="Search query profile (v1 or v2)",
    )
    args = parser.parse_args()

    active_categories = CATEGORIES_V2 if args.profile == "v2" else CATEGORIES

    if not Path(YT_DLP).is_file():
        print(f"ERROR: yt-dlp not found at {YT_DLP}", file=sys.stderr)
        return 1
    if not Path(FFMPEG).is_file():
        print(f"ERROR: ffmpeg not found at {FFMPEG}", file=sys.stderr)
        return 1

    batch_dir = BATCHES_DIR / args.batch
    clips_dir = batch_dir / "clips"
    raw_frames_dir = batch_dir / "frames" / "raw"
    manifest_path = batch_dir / "manifest.jsonl"
    target_per_cat = max(1, args.per_category)

    clips_dir.mkdir(parents=True, exist_ok=True)
    raw_frames_dir.mkdir(parents=True, exist_ok=True)

    seen_ids, seen_channels, cat_counts = load_manifests(manifest_path)
    print(f"Batch folder: {batch_dir}")
    print(f"Using yt-dlp: {YT_DLP}")
    print(f"Using ffmpeg: {FFMPEG}")
    print(
        f"Global dedupe loaded: {len(seen_ids)} videos / {len(seen_channels)} channels "
        f"(this batch already has {sum(cat_counts.values())} clips)"
    )

    total_new = 0
    for cat in active_categories:
        cat_name = cat["name"]
        already = cat_counts.get(cat_name, 0)
        needed = max(0, target_per_cat - already)
        if needed == 0:
            print(f"\n[{cat_name}] already has {already}/{target_per_cat} in batch {args.batch}, skipping.")
            continue

        print(f"\n=== [{cat_name}] need {needed} unique-channel clips ===")
        pool: list[dict[str, Any]] = []
        local_channels: set[str] = set()
        local_ids: set[str] = set()

        for q in cat["queries"]:
            if len(pool) >= needed * 3:
                break
            print(f"  Searching: {q}")
            items = search_candidates(q, limit=25)
            for item in items:
                vid = item.get("id")
                if not vid or vid in seen_ids or vid in local_ids:
                    continue
                if item.get("live_status") in ("is_live", "is_upcoming") or item.get("is_live"):
                    continue
                dur = item.get("duration")
                if not isinstance(dur, (int, float)):
                    continue
                if dur < cat["min_dur"] or dur > cat["max_dur"]:
                    continue
                ch_key = (
                    item.get("channel_id")
                    or item.get("uploader_id")
                    or item.get("channel")
                    or item.get("uploader")
                    or vid
                )
                ch_key_norm = str(ch_key).strip().lower()
                if ch_key_norm in seen_channels or ch_key_norm in local_channels:
                    continue
                local_ids.add(vid)
                local_channels.add(ch_key_norm)
                item["channel_key"] = ch_key_norm
                pool.append(item)

        print(f"  Found {len(pool)} filtered unique-channel candidates; downloading up to {needed}...")

        collected_here = 0
        idx = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            while collected_here < needed and idx < len(pool):
                batch_size = min(needed - collected_here, MAX_WORKERS, len(pool) - idx)
                batch = pool[idx : idx + batch_size]
                idx += batch_size

                futs = {
                    ex.submit(download_and_extract_clip, c, cat_name, cat["is_short"], batch_dir): c
                    for c in batch
                }
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        continue
                    seen_ids.add(rec["video_id"])
                    seen_channels.add(rec["channel_key"])
                    with manifest_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    collected_here += 1
                    total_new += 1
                    mb = rec["clip_bytes"] / (1024 * 1024)
                    print(
                        f"  [{cat_name}] ({already + collected_here}/{target_per_cat}) "
                        f"{rec['video_id']} | {mb:.1f} MB | {len(rec['frames'])} frames | "
                        f"{rec['title'][:45]}"
                    )

        cat_counts[cat_name] = already + collected_here

    print(f"\n=== Batch {args.batch} Complete ===")
    print(f"New clips downloaded: {total_new}")
    for cat in active_categories:
        c = cat["name"]
        print(f"  - {c}: {cat_counts.get(c, 0)}/{target_per_cat}")
    print(f"\nNext step (OCR filter): swift scripts/filter_frames_ocr.swift {batch_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
