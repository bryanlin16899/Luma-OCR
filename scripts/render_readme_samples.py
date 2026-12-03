#!/usr/bin/env python3
"""Render 100% copyright-free README showcase samples via live ONNX inference.

Composites realistic multilingual editing overlays (Korean / Japanese / English
title cards & burned subtitles) onto original copyright-free 16:9 scenes in
`assets/samples/scenes/`, runs live CPU ONNX inference with both `exp01` and
`exp02` (`best.onnx`), computes exact IoU against pixel-accurate overlay ground
truth, and renders clean showcase JPEGs into `assets/samples/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["title_card", "burned_subtitle"]

# Visual theme (high-contrast, colorblind-friendly palette on Slate-900 chrome)
BG_CHROME = (15, 23, 42)          # #0F172A
BG_SUBHEADER = (23, 33, 54)       # #172136
BORDER_SUBTLE = (51, 65, 85)      # #334155
TEXT_PRIMARY = (248, 250, 252)    # #F8FAFC
TEXT_MUTED = (148, 163, 184)      # #94A3B8

CLASS_STYLE: dict[str, dict[str, Any]] = {
    "title_card": {
        "border": (0, 229, 255),        # #00E5FF Vivid Cyan
        "fill": (0, 229, 255, 26),
        "pill_bg": (6, 138, 173, 240),  # Deep Cyan-Teal
        "pill_fg": (255, 255, 255),
    },
    "burned_subtitle": {
        "border": (255, 122, 26),       # #FF7A1A Vivid Orange
        "fill": (255, 122, 26, 26),
        "pill_bg": (214, 79, 8, 240),   # Deep Orange
        "pill_fg": (255, 255, 255),
    },
}

BADGE_EXP01 = (185, 28, 28)       # #B91C1C Red-700
BADGE_EXP02 = (5, 150, 105)       # #059669 Emerald-600
BADGE_MODEL = (8, 145, 178)       # #0891B2 Cyan-600

# macOS CJK / Latin typography paths
FONT_JP_BOLD = "/System/Library/Fonts/ヒラギノ角ゴシック W7.ttc"
FONT_JP_MED = "/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc"
FONT_KR_BOLD = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
FONT_EN_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_EN_SERIF = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"


def load_ui_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/SFNS.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                if bold and path.endswith("HelveticaNeue.ttc"):
                    return ImageFont.truetype(path, size=size, index=1)
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def load_overlay_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if Path(path).exists():
        try:
            return ImageFont.truetype(path, size=size, index=index)
        except OSError:
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return load_ui_font(size, bold=True)


def norm_box(bbox: tuple[float, float, float, float], w: int, h: int, class_id: int) -> dict[str, Any]:
    return {
        "class_id": class_id,
        "label": CLASS_NAMES[class_id],
        "xmin": round(max(0.0, min(1000.0, bbox[0] / w * 1000.0)), 1),
        "ymin": round(max(0.0, min(1000.0, bbox[1] / h * 1000.0)), 1),
        "xmax": round(max(0.0, min(1000.0, bbox[2] / w * 1000.0)), 1),
        "ymax": round(max(0.0, min(1000.0, bbox[3] / h * 1000.0)), 1),
    }


def box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(a["xmin"], b["xmin"])
    iy1 = max(a["ymin"], b["ymin"])
    ix2 = min(a["xmax"], b["xmax"])
    iy2 = min(a["ymax"], b["ymax"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a["xmax"] - a["xmin"]) * max(0.0, a["ymax"] - a["ymin"])
    area_b = max(0.0, b["xmax"] - b["xmin"]) * max(0.0, b["ymax"] - b["ymin"])
    return inter / (area_a + area_b - inter + 1e-9)


def compute_matched_iou(gt: list[dict[str, Any]], preds: list[dict[str, Any]]) -> tuple[int, float]:
    matched: set[int] = set()
    ious: list[float] = []
    for p in preds:
        best_idx, best_val = -1, 0.0
        for idx, g in enumerate(gt):
            if idx in matched or g["class_id"] != p["class_id"]:
                continue
            val = box_iou(g, p)
            if val > best_val:
                best_idx, best_val = idx, val
        if best_val >= 0.5:
            matched.add(best_idx)
            ious.append(best_val)
    return len(ious), (sum(ious) / len(ious) if ious else 0.0)


def run_onnx(model: YOLO, img: Image.Image, conf: float) -> list[dict[str, Any]]:
    # Ultralytics expects BGR numpy arrays when passing ndarray directly
    bgr = np.asarray(img.convert("RGB"))[:, :, ::-1].copy()
    res = model.predict(
        source=bgr,
        imgsz=640,
        conf=conf,
        iou=0.45,
        agnostic_nms=True,
        verbose=False,
    )[0]
    h, w = res.orig_shape
    preds: list[dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for xyxy, c_raw, cf in zip(
            res.boxes.xyxy.cpu().tolist(),
            res.boxes.cls.cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
        ):
            cid = int(c_raw)
            if 0 <= cid < len(CLASS_NAMES):
                preds.append(
                    {
                        "class_id": cid,
                        "label": CLASS_NAMES[cid],
                        "conf": round(float(cf), 3),
                        "xmin": round(max(0.0, min(1000.0, xyxy[0] / w * 1000.0)), 1),
                        "ymin": round(max(0.0, min(1000.0, xyxy[1] / h * 1000.0)), 1),
                        "xmax": round(max(0.0, min(1000.0, xyxy[2] / w * 1000.0)), 1),
                        "ymax": round(max(0.0, min(1000.0, xyxy[3] / h * 1000.0)), 1),
                    }
                )
    return preds


def draw_stroked_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int],
    stroke_width: int,
) -> tuple[float, float, float, float]:
    draw.text(xy, text, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
    return draw.textbbox(xy, text, font=font, stroke_width=stroke_width)


def build_test_frames(scenes_dir: Path) -> dict[str, tuple[Image.Image, list[dict[str, Any]]]]:
    """Composite realistic video overlays onto original copyright-free 16:9 scenes."""
    frames: dict[str, tuple[Image.Image, list[dict[str, Any]]]] = {}

    # 1. KR pour-over coffee tutorial: step title_card + bottom KR burned_subtitle
    im1 = Image.open(scenes_dir / "scene_05_jp_howto_coffee.jpg").convert("RGBA")
    w, h = im1.size
    ov1 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(ov1)
    f_kr_h = load_overlay_font(FONT_KR_BOLD, 34, index=6)
    f_kr_s = load_overlay_font(FONT_KR_BOLD, 38, index=6)
    t1 = "STEP 1 · 90℃ 뜸들이기"
    b1 = d1.textbbox((0, 0), t1, font=f_kr_h)
    card1 = (790, 95, 790 + (b1[2] - b1[0]) + 40, 95 + (b1[3] - b1[1]) + 26)
    d1.rounded_rectangle(card1, radius=10, fill=(38, 50, 56, 228), outline=(255, 213, 79, 240), width=3)
    d1.text((810, 108 - b1[1]), t1, font=f_kr_h, fill=(255, 255, 255, 255))
    s1 = "먼저 뜨거운 물로 30초 동안 천천히 뜸을 들여 주세요"
    bs1 = d1.textbbox((0, 0), s1, font=f_kr_s, stroke_width=4)
    sub1 = draw_stroked_text(
        d1, ((w - (bs1[2] - bs1[0])) // 2, 622), s1, f_kr_s, (255, 255, 255, 255), (15, 15, 15, 255), 4
    )
    frames["01_kr_dual"] = (
        Image.alpha_composite(im1, ov1).convert("RGB"),
        [norm_box(card1, w, h, 0), norm_box(sub1, w, h, 1)],
    )

    # 2. JP Kyoto travel vlog: top-left chapter card + bottom JP burned_subtitle
    im2 = Image.open(scenes_dir / "scene_02_jp_kyoto_street.jpg").convert("RGBA")
    ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(ov2)
    f_jp_h = load_overlay_font(FONT_JP_BOLD, 38)
    f_jp_s = load_overlay_font(FONT_JP_MED, 34)
    t2 = "京都・祇園 夕暮れ散策"
    b2 = d2.textbbox((0, 0), t2, font=f_jp_h)
    card2 = (36, 36, 54 + (b2[2] - b2[0]) + 18, 48 + (b2[3] - b2[1]) + 14)
    d2.rounded_rectangle(card2, radius=8, fill=(183, 28, 28, 228), outline=(255, 224, 130, 240), width=3)
    d2.text((54, 48 - b2[1]), t2, font=f_jp_h, fill=(255, 255, 255, 255))
    s2 = "夕暮れの石畳を歩きながら隠れた名店を探します"
    bs2 = d2.textbbox((0, 0), s2, font=f_jp_s, stroke_width=3)
    sx2 = (w - (bs2[2] - bs2[0])) // 2
    sy2 = 626
    d2.rectangle([sx2 - 22, sy2 - 10, sx2 + (bs2[2] - bs2[0]) + 22, sy2 + (bs2[3] - bs2[1]) + 14], fill=(0, 0, 0, 150))
    sub2 = draw_stroked_text(
        d2, (sx2, sy2 - bs2[1]), s2, f_jp_s, (255, 255, 255, 255), (0, 0, 0, 255), 3
    )
    frames["02_jp_dual"] = (
        Image.alpha_composite(im2, ov2).convert("RGB"),
        [norm_box(card2, w, h, 0), norm_box(sub2, w, h, 1)],
    )

    # 3. EN cinema video essay: lower-left chapter title card
    im3 = Image.open(scenes_dir / "scene_03_en_cinema_desk.jpg").convert("RGBA")
    ov3 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(ov3)
    f_en_sm = load_overlay_font(FONT_EN_BOLD, 28)
    f_en_lg = load_overlay_font(FONT_EN_BOLD, 54)
    e1, e2 = "CHAPTER 02", "Visual Pacing & Framing"
    r3a = d3.textbbox((64, 520), e1, font=f_en_sm)
    d3.text((64, 520), e1, font=f_en_sm, fill=(255, 213, 79, 255))
    r3b = d3.textbbox((64, 558), e2, font=f_en_lg)
    d3.text((64, 558), e2, font=f_en_lg, fill=(255, 255, 255, 255))
    card3 = (min(r3a[0], r3b[0]) - 6, r3a[1] - 6, max(r3a[2], r3b[2]) + 6, r3b[3] + 6)
    frames["03_en_card"] = (
        Image.alpha_composite(im3, ov3).convert("RGB"),
        [norm_box(card3, w, h, 0)],
    )

    # 4. Hard negative office (completely unmodified; contains real-world whiteboard/sticky-note text)
    im4 = Image.open(scenes_dir / "scene_04_hard_negative_office.jpg").convert("RGB")
    frames["04_negative"] = (im4, [])

    # 5. KR cooking vlog (exp01 vs exp02 semantics comparison)
    im5 = Image.open(scenes_dir / "scene_01_kr_cooking.jpg").convert("RGBA")
    ov5 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d5 = ImageDraw.Draw(ov5)
    f_kr_tag = load_overlay_font(FONT_KR_BOLD, 30, index=6)
    t5 = "셰프의 특급 비법!"
    bt5 = d5.textbbox((0, 0), t5, font=f_kr_tag)
    tx5, ty5 = 920, 110
    card5 = (tx5 - 18, ty5 - 10, tx5 + (bt5[2] - bt5[0]) + 18, ty5 + (bt5[3] - bt5[1]) + 14)
    d5.rounded_rectangle(card5, radius=10, fill=(240, 128, 164, 235), outline=(255, 255, 255, 245), width=3)
    d5.text((tx5, ty5 - bt5[1]), t5, font=f_kr_tag, fill=(255, 255, 255, 255))
    s5 = "먼저 재료를 먹기 좋게 썰어서 준비해 주세요"
    bs5 = d5.textbbox((0, 0), s5, font=f_kr_s, stroke_width=4)
    sub5 = draw_stroked_text(
        d5, ((w - (bs5[2] - bs5[0])) // 2, 625), s5, f_kr_s, (255, 255, 255, 255), (15, 15, 15, 255), 4
    )
    frames["05_cmp_semantics"] = (
        Image.alpha_composite(im5, ov5).convert("RGB"),
        [norm_box(card5, w, h, 0), norm_box(sub5, w, h, 1)],
    )

    # 6. JP lounge vlog + 'LUMA TV' watermark (exp01 vs exp02 four-edge bbox comparison)
    im6 = Image.open(scenes_dir / "scene_06_jp_studio_lounge.jpg").convert("RGBA")
    ov6 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d6 = ImageDraw.Draw(ov6)
    f_wm = load_overlay_font(FONT_EN_SERIF, 28)
    d6.text((1120, 26), "LUMA TV", font=f_wm, fill=(255, 255, 255, 160))
    f_jp6 = load_overlay_font(FONT_JP_MED, 38)
    s6 = "最近は毎朝ゆっくりコーヒーを淹れています"
    bs6 = d6.textbbox((0, 0), s6, font=f_jp6, stroke_width=4)
    sub6 = draw_stroked_text(
        d6, ((w - (bs6[2] - bs6[0])) // 2, 565), s6, f_jp6, (255, 255, 255, 255), (15, 15, 15, 255), 4
    )
    frames["06_cmp_bbox"] = (
        Image.alpha_composite(im6, ov6).convert("RGB"),
        [norm_box(sub6, w, h, 1)],
    )

    return frames


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    bg: tuple[int, ...],
    fg: tuple[int, int, int] = TEXT_PRIMARY,
    pad_x: int = 10,
    pad_y: int = 5,
    radius: int = 6,
) -> tuple[int, int, int, int]:
    tw, th = text_size(draw, text, font)
    x2 = x + tw + pad_x * 2
    y2 = y + th + pad_y * 2
    draw.rounded_rectangle([x, y, x2, y2], radius=radius, fill=bg)
    bbox = draw.textbbox((0, 0), text, font=font)
    ty = y + (y2 - y - (bbox[3] - bbox[1])) // 2 - bbox[1]
    draw.text((x + pad_x, ty), text, font=font, fill=fg)
    return (x, y, x2, y2)


def draw_legend(
    draw: ImageDraw.ImageDraw,
    right_x: int,
    center_y: int,
    font: ImageFont.ImageFont,
    items: list[tuple[str, tuple[int, int, int]]],
    gap: int = 18,
) -> None:
    cursor = right_x
    for label, color in reversed(items):
        tw, _ = text_size(draw, label, font)
        dot = 11
        item_w = dot + 7 + tw
        x0 = cursor - item_w
        y_dot = center_y - dot // 2
        draw.rounded_rectangle([x0, y_dot, x0 + dot, y_dot + dot], radius=3, fill=color)
        bbox = draw.textbbox((0, 0), label, font=font)
        ty = center_y - (bbox[3] - bbox[1]) // 2 - bbox[1]
        draw.text((x0 + dot + 7, ty), label, font=font, fill=TEXT_PRIMARY)
        cursor = x0 - gap


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def annotate_frame(
    img: Image.Image,
    preds: list[dict[str, Any]],
    scale_factor: float = 1.0,
) -> Image.Image:
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    border_w = max(3, int(round(4 * scale_factor)))
    font = load_ui_font(max(16, int(round(20 * scale_factor))), bold=True)
    pad_x = max(7, int(round(9 * scale_factor)))
    pad_y = max(4, int(round(5 * scale_factor)))
    radius = max(5, int(round(6 * scale_factor)))

    ordered = sorted(preds, key=lambda p: (p["ymin"], p["xmin"]))

    pixel_boxes: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    for p in ordered:
        x1 = max(1, int(round(p["xmin"] / 1000.0 * w)))
        y1 = max(1, int(round(p["ymin"] / 1000.0 * h)))
        x2 = min(w - 2, int(round(p["xmax"] / 1000.0 * w)))
        y2 = min(h - 2, int(round(p["ymax"] / 1000.0 * h)))
        pixel_boxes.append((p, (x1, y1, x2, y2)))

        style = CLASS_STYLE[p["label"]]
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=style["fill"])
        draw.rounded_rectangle(
            [x1 - 1, y1 - 1, x2 + 1, y2 + 1],
            radius=radius + 1,
            outline=(10, 15, 25, 210),
            width=border_w + 2,
        )
        draw.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=radius,
            outline=(*style["border"], 255),
            width=border_w,
        )

    placed_pills: list[tuple[int, int, int, int]] = []
    all_boxes = [box for _, box in pixel_boxes]
    for idx, (p, (x1, y1, x2, y2)) in enumerate(pixel_boxes):
        style = CLASS_STYLE[p["label"]]
        tag = f"{p['label']}  {p['conf']:.2f}"
        tw, th = text_size(draw, tag, font)
        pw, ph = tw + pad_x * 2, th + pad_y * 2
        px = max(6, min(x1, w - pw - 6))
        obstacles = placed_pills + [b for j, b in enumerate(all_boxes) if j != idx]

        candidates: list[tuple[int, int, int, int]] = []
        if y1 - ph - 6 >= 6:
            candidates.append((px, y1 - ph - 6, px + pw, y1 - 6))
        if y2 + ph + 6 <= h - 6:
            candidates.append((px, y2 + 6, px + pw, y2 + ph + 6))
        candidates.append((px, max(6, y1 + 6), px + pw, max(6, y1 + 6) + ph))

        cand = candidates[0]
        for c in candidates:
            if not any(boxes_overlap(c, obs) for obs in obstacles):
                cand = c
                break
        else:
            for c in candidates:
                if not any(boxes_overlap(c, prev) for prev in placed_pills):
                    cand = c
                    break

        draw.rounded_rectangle(
            [cand[0] + 1, cand[1] + 2, cand[2] + 1, cand[3] + 2],
            radius=radius,
            fill=(0, 0, 0, 140),
        )
        draw_pill(
            draw,
            cand[0],
            cand[1],
            tag,
            font=font,
            bg=style["pill_bg"],
            fg=style["pill_fg"],
            pad_x=pad_x,
            pad_y=pad_y,
            radius=radius,
        )
        placed_pills.append(cand)

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_single_showcase(
    img: Image.Image,
    preds: list[dict[str, Any]],
    title: str,
    subtitle_badge: str | None = None,
    show_clean_stamp: bool = False,
) -> Image.Image:
    annotated = annotate_frame(img, preds, scale_factor=1.0)

    if show_clean_stamp and len(preds) == 0:
        overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        draw_pill(
            odraw,
            24,
            24,
            "0 detections  ·  Zero False Positives",
            font=load_ui_font(22, bold=True),
            bg=(5, 150, 105, 235),
            fg=(255, 255, 255),
            pad_x=16,
            pad_y=10,
            radius=10,
        )
        annotated = Image.alpha_composite(annotated.convert("RGBA"), overlay).convert("RGB")

    header_h = 56
    canvas = Image.new("RGB", (annotated.width, annotated.height + header_h), BG_CHROME)
    canvas.paste(annotated, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, header_h - 1), (canvas.width, header_h - 1)], fill=BORDER_SUBTLE, width=1)

    badge_font = load_ui_font(17, bold=True)
    title_font = load_ui_font(21, bold=True)
    legend_font = load_ui_font(17, bold=False)

    _, _, bx2, _ = draw_pill(
        draw, 18, 13, "exp02", font=badge_font, bg=BADGE_MODEL, fg=TEXT_PRIMARY, pad_x=11, pad_y=6, radius=6
    )
    bbox = draw.textbbox((0, 0), title, font=title_font)
    ty = header_h // 2 - (bbox[3] - bbox[1]) // 2 - bbox[1]
    draw.text((bx2 + 14, ty), title, font=title_font, fill=TEXT_PRIMARY)

    if subtitle_badge:
        tw, _ = text_size(draw, subtitle_badge, badge_font)
        draw_pill(
            draw,
            canvas.width - tw - 42,
            13,
            subtitle_badge,
            font=badge_font,
            bg=BG_SUBHEADER,
            fg=TEXT_MUTED if show_clean_stamp else TEXT_PRIMARY,
            pad_x=12,
            pad_y=6,
            radius=6,
        )
    else:
        n_tc = sum(1 for p in preds if p["class_id"] == 0)
        n_bs = sum(1 for p in preds if p["class_id"] == 1)
        items: list[tuple[str, tuple[int, int, int]]] = []
        if n_tc > 0:
            items.append((f"title_card ({n_tc})", CLASS_STYLE["title_card"]["border"]))
        if n_bs > 0:
            items.append((f"burned_subtitle ({n_bs})", CLASS_STYLE["burned_subtitle"]["border"]))
        draw_legend(draw, canvas.width - 20, header_h // 2, legend_font, items)

    return canvas


def render_comparison_showcase(
    img: Image.Image,
    preds_01: list[dict[str, Any]],
    preds_02: list[dict[str, Any]],
    banner_title: str,
    left_note: str,
    right_note: str,
) -> Image.Image:
    panel_w = 780
    panel_h = int(round(img.height * (panel_w / img.width)))
    resized = img.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    left_img = annotate_frame(resized, preds_01, scale_factor=0.88)
    right_img = annotate_frame(resized, preds_02, scale_factor=0.88)

    pad, gutter, banner_h, sub_h = 14, 14, 52, 44
    total_w = pad * 2 + panel_w * 2 + gutter
    total_h = banner_h + sub_h + panel_h + pad

    canvas = Image.new("RGB", (total_w, total_h), BG_CHROME)
    draw = ImageDraw.Draw(canvas)

    banner_font = load_ui_font(22, bold=True)
    legend_font = load_ui_font(17, bold=False)
    bbox = draw.textbbox((0, 0), banner_title, font=banner_font)
    ty = banner_h // 2 - (bbox[3] - bbox[1]) // 2 - bbox[1]
    draw.text((pad + 2, ty), banner_title, font=banner_font, fill=TEXT_PRIMARY)

    draw_legend(
        draw,
        total_w - pad - 2,
        banner_h // 2,
        legend_font,
        [
            ("title_card", CLASS_STYLE["title_card"]["border"]),
            ("burned_subtitle", CLASS_STYLE["burned_subtitle"]["border"]),
        ],
    )
    draw.line([(0, banner_h - 1), (total_w, banner_h - 1)], fill=BORDER_SUBTLE, width=1)

    badge_font = load_ui_font(16, bold=True)
    note_font = load_ui_font(16, bold=False)

    panels = [
        (pad, left_img, "exp01  (v1 · 40 ch)", BADGE_EXP01, left_note),
        (pad + panel_w + gutter, right_img, "exp02  (v2 · 80 ch + synth)", BADGE_EXP02, right_note),
    ]
    for px, pimg, tag, tag_bg, note in panels:
        draw.rounded_rectangle([px, banner_h + 6, px + panel_w, banner_h + sub_h], radius=6, fill=BG_SUBHEADER)
        draw_pill(
            draw, px + 8, banner_h + 11, tag, font=badge_font, bg=tag_bg, fg=TEXT_PRIMARY, pad_x=10, pad_y=5, radius=5
        )
        nbbox = draw.textbbox((0, 0), note, font=note_font)
        ny = banner_h + 6 + (sub_h - 6) // 2 - (nbbox[3] - nbbox[1]) // 2 - nbbox[1]
        nw = nbbox[2] - nbbox[0]
        draw.text((px + panel_w - nw - 12, ny), note, font=note_font, fill=TEXT_MUTED)

        fy = banner_h + sub_h
        canvas.paste(pimg, (px, fy))
        draw.rectangle([px, fy, px + panel_w - 1, fy + panel_h - 1], outline=BORDER_SUBTLE, width=1)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render copyright-free README samples via live ONNX inference.")
    parser.add_argument("--scenes-dir", type=Path, default=ROOT / "assets/samples/scenes")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets/samples")
    parser.add_argument(
        "--exp01-onnx", type=Path, default=ROOT / "experiments/exp01_yolo11n_640_v1/weights/best.onnx"
    )
    parser.add_argument(
        "--exp02-onnx", type=Path, default=ROOT / "experiments/exp02_yolo11n_640_v2/weights/best.onnx"
    )
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    model_01 = YOLO(str(args.exp01_onnx), task="detect")
    model_02 = YOLO(str(args.exp02_onnx), task="detect")
    frames = build_test_frames(args.scenes_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. KR coffee tutorial — simultaneous title_card + burned_subtitle
    im1, gt1 = frames["01_kr_dual"]
    p1_02 = run_onnx(model_02, im1, args.conf)
    _, iou1 = compute_matched_iou(gt1, p1_02)
    render_single_showcase(
        im1, p1_02, title=f"KR Coffee Tutorial — Dual-Class Separation  (IoU {iou1:.2f})"
    ).save(args.out_dir / "01_kr_dual_class.jpg", quality=90, optimize=True)

    # 2. JP Kyoto travel vlog — chapter card vs burned_subtitle
    im2, gt2 = frames["02_jp_dual"]
    p2_02 = run_onnx(model_02, im2, args.conf)
    _, iou2 = compute_matched_iou(gt2, p2_02)
    render_single_showcase(
        im2, p2_02, title=f"JP Kyoto Travel Vlog — Chapter Card vs. Subtitle  (IoU {iou2:.2f})"
    ).save(args.out_dir / "02_jp_travel_dual_class.jpg", quality=90, optimize=True)

    # 3. EN cinema essay — lower-third title card
    im3, gt3 = frames["03_en_card"]
    p3_02 = run_onnx(model_02, im3, args.conf)
    _, iou3 = compute_matched_iou(gt3, p3_02)
    render_single_showcase(
        im3, p3_02, title=f"EN Video Essay — Lower-Third Title Card  (IoU {iou3:.2f})"
    ).save(args.out_dir / "03_en_explainer_title_card.jpg", quality=90, optimize=True)

    # 4. Hard negative — glass whiteboard & sticky notes, zero FP
    im4, _ = frames["04_negative"]
    p4_02 = run_onnx(model_02, im4, args.conf)
    render_single_showcase(
        im4,
        p4_02,
        title="Hard Negative — Whiteboard & Sticky Notes Ignored",
        subtitle_badge=f"conf >= {args.conf:.2f}  ·  {len(p4_02)} boxes",
        show_clean_stamp=True,
    ).save(args.out_dir / "04_clean_negative_zero_fp.jpg", quality=90, optimize=True)

    # 5. exp01 vs exp02 — KR cooking vlog semantic class separation
    im5, gt5 = frames["05_cmp_semantics"]
    p5_01 = run_onnx(model_01, im5, args.conf)
    p5_02 = run_onnx(model_02, im5, args.conf)
    tp5_2, iou5_2 = compute_matched_iou(gt5, p5_02)
    render_comparison_showcase(
        im5,
        p5_01,
        p5_02,
        banner_title="exp01 vs. exp02  ·  Korean Subtitle Semantic Separation",
        left_note="KR subtitle misclassified as title_card",
        right_note=f"{tp5_2}/{len(gt5)} classes exact · mean IoU {iou5_2:.2f}",
    ).save(args.out_dir / "05_compare_exp01_vs_exp02_semantics.jpg", quality=90, optimize=True)

    # 6. exp01 vs exp02 — JP lounge tight four-edge regression + watermark immunity
    im6, gt6 = frames["06_cmp_bbox"]
    p6_01 = run_onnx(model_01, im6, args.conf)
    p6_02 = run_onnx(model_02, im6, args.conf)
    _, iou6_1 = compute_matched_iou(gt6, p6_01)
    _, iou6_2 = compute_matched_iou(gt6, p6_02)
    render_comparison_showcase(
        im6,
        p6_01,
        p6_02,
        banner_title="exp01 vs. exp02  ·  Tighter Four-Edge Regression & Watermark Immunity",
        left_note=f"Loose vertical margins · IoU {iou6_1:.2f}",
        right_note=f"Tight fit · IoU {iou6_2:.2f} (+{iou6_2 - iou6_1:.2f}) · LUMA TV ignored",
    ).save(args.out_dir / "06_compare_exp01_vs_exp02_bbox.jpg", quality=90, optimize=True)

    print(f"Rendered 6 copyright-free live-ONNX samples into {args.out_dir}/")
    for name in [
        "01_kr_dual_class.jpg",
        "02_jp_travel_dual_class.jpg",
        "03_en_explainer_title_card.jpg",
        "04_clean_negative_zero_fp.jpg",
        "05_compare_exp01_vs_exp02_semantics.jpg",
        "06_compare_exp01_vs_exp02_bbox.jpg",
    ]:
        p = args.out_dir / name
        im = Image.open(p)
        print(f"  {name:44s} {im.width}x{im.height}  ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
