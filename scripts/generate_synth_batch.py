#!/usr/bin/env python3
"""
Generate pixel-accurate (0-pixel-error) synthetic video title cards & burned subtitles
composited onto real text-free video background frames.

Output follows the exact same date-batch layout under `batches/<batch>/`:
  frames/candidates/*.jpg
  prelabels/labels/*.txt
  prelabels/classes.txt

Synthetic batches should ALWAYS be assigned to Train only (never Val) so validation
remains 100% pure real unseen YouTube channels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BATCHES_DIR = ROOT / "batches"
CLASS_NAMES = ["title_card", "burned_subtitle"]

FONTS_JP = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]
FONTS_KR = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]
FONTS_EN = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Futura.ttc",
]

JP_CARDS = [
    "本日のテーマ",
    "ポイント① 後ろ足の弾き方",
    "ポイント② 目線を進行方向へ",
    "STEP 1 基本スタンス",
    "STEP 2 タイミングを合わせる",
    "STEP 3 着地のコツ",
    "バカうまいWWWW",
    "衝撃の結果に…！",
    "マジでおすすめ！",
    "材料（2人分）\n鶏もも肉 300g\n醤油 大さじ2",
    "※ここが一番大事！",
    "よくある失敗例",
    "プロと素人の違い",
    "第1位 圧倒的コスパ",
    "壁のHPが高い場合\n一発では壊せない",
    "初心者でもできる\n3つの練習法",
    "今すぐ試してほしいワザ",
    "検証スタート！",
]

JP_SUBS = [
    "今日は初心者向けにオーリーのコツを解説します",
    "まずは後ろ足でしっかりテールを弾いてください",
    "ここで一番大事なのは前足の擦り上げです",
    "これめちゃくちゃ美味しいのでぜひ作ってみて",
    "実は9割の人がここでつまずいています",
    "画面の左上に注目してみてください",
    "次は実際にスローモーションで見てみましょう",
    "慣れるまでは毎日5分だけでも大丈夫です",
    "思った以上に簡単にできたのでびっくりしました",
]

KR_CARDS = [
    "오늘의 레시피",
    "STEP 1 재료 손질하기",
    "핵심 꿀팁 공개!",
    "완전 대박 맛집",
    "서울 성수동 브이로그",
    "재료 준비\n양파 1/2개\n간장 2큰술",
    "주의할 점!",
    "초간단 자취 요리",
]

KR_SUBS = [
    "오늘 아침에는 간단하게 볶음밥을 만들어 볼게요",
    "여기가 요즘 제일 핫한 카페라고 하더라고요\nThis is the trendiest cafe right now",
    "이제 머리를 감고 외출 준비를 할 거예요\nNow I'm going to get ready to go out",
    "생각보다 훨씬 부드럽고 맛있어서 놀랐어요",
    "먼저 팬에 기름을 살짝 두르고 볶아주세요\nFirst lightly oil the pan and stir-fry",
    "오늘은 친구랑 홍대에서 저녁을 먹기로 했어요",
]

EN_CARDS = [
    "STEP 1: ARCHITECTURE",
    "KEY TAKEAWAY",
    "PRO TIP",
    "BEFORE vs AFTER",
    "BENCHMARK RESULTS",
    "Distributed Systems\n1. Load Balancer\n2. Cache Layer",
    "WAIT... WHAT?!",
    "TOP 3 MISTAKES",
    "HOW IT WORKS",
    "SUMMARY",
    "Performance Comparison\nLatency reduced by 65%",
]

EN_SUBS = [
    "So the first thing you want to understand is how caching works",
    "Let's break this down step by step in slow motion",
    "Most beginners make this exact same mistake on day one",
    "And that's why this design scales to millions of requests",
    "Watch closely what happens right when the board pops",
    "You don't need expensive gear to get great results here",
]

JP_VERTICAL = [
    "特別企画",
    "本日の主役",
    "絶対やるな",
    "神ワザ連発",
    "超簡単レシピ",
    "徹底検証",
]


def load_font(candidates: list[str], size: int, rng: random.Random) -> ImageFont.FreeTypeFont:
    order = candidates[:]
    rng.shuffle(order)
    for fp in order:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def pick_lang_pack(rng: random.Random) -> tuple[str, list[str], list[str], list[str]]:
    r = rng.random()
    if r < 0.45:
        return "jp", FONTS_JP, JP_CARDS, JP_SUBS
    if r < 0.72:
        return "kr", FONTS_KR, KR_CARDS, KR_SUBS
    return "en", FONTS_EN, EN_CARDS, EN_SUBS


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 8) -> bool:
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def bbox_wh(tb: tuple[float, float, float, float]) -> tuple[int, int]:
    return int(round(tb[2] - tb[0])), int(round(tb[3] - tb[1]))


def draw_text_with_outline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int] | None,
    stroke_width: int,
    align: str = "center",
    spacing: int = 6,
    shadow: bool = False,
) -> None:
    x, y = xy
    if shadow:
        off = max(2, stroke_width + 2)
        draw.multiline_text(
            (x + off, y + off),
            text,
            font=font,
            fill=(0, 0, 0, 175),
            align=align,
            spacing=spacing,
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0, 175),
        )
    draw.multiline_text(
        (x, y),
        text,
        font=font,
        fill=fill,
        align=align,
        spacing=spacing,
        stroke_width=stroke_width if stroke_fill else 0,
        stroke_fill=stroke_fill,
    )


def render_overlay_layer(
    W: int,
    H: int,
    kind: str,
    rng: random.Random,
    existing_boxes: list[tuple[int, int, int, int]],
) -> tuple[Image.Image, int, tuple[int, int, int, int]] | None:
    """
    Renders a single synthetic card or subtitle onto a transparent WxH RGBA layer
    and returns (layer, class_id, tight_bbox_xyxy).
    """
    lang, font_list, cards, subs = pick_lang_pack(rng)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    is_vertical_frame = H > W

    if kind == "burned_subtitle":
        text = rng.choice(subs)
        base_size = int(min(W, H) * rng.uniform(0.036, 0.056))
        font = load_font(font_list, max(16, base_size), rng)
        spacing = max(4, int(base_size * 0.22))
        tb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
        tw, th = bbox_wh(tb)

        # Shrink slightly if wider than 90% of frame
        if tw > int(W * 0.90):
            scale = (W * 0.88) / max(1, tw)
            base_size = max(14, int(base_size * scale))
            font = load_font(font_list, base_size, rng)
            tb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
            tw, th = bbox_wh(tb)

        style_variant = rng.choice(["outline_white", "outline_yellow", "dark_bar", "white_bar"])
        pad_x = int(base_size * rng.uniform(0.35, 0.65)) if "bar" in style_variant else 4
        pad_y = int(base_size * rng.uniform(0.22, 0.40)) if "bar" in style_variant else 4

        cx = int(W * rng.uniform(0.47, 0.53))
        if is_vertical_frame:
            cy = int(H * rng.uniform(0.70, 0.86))
        else:
            cy = int(H * rng.uniform(0.84, 0.93))

        x = max(12, min(W - tw - pad_x * 2 - 12, cx - (tw + pad_x * 2) // 2))
        y = max(12, min(H - th - pad_y * 2 - 10, cy - (th + pad_y * 2) // 2))

        if style_variant == "dark_bar":
            alpha = rng.randint(155, 225)
            rad = rng.choice([0, 6, 12])
            draw.rounded_rectangle(
                [x, y, x + tw + pad_x * 2, y + th + pad_y * 2],
                radius=rad,
                fill=(12, 12, 16, alpha),
            )
            txt_color = rng.choice([(255, 255, 255, 255), (255, 236, 120, 255)])
            draw_text_with_outline(
                draw, (x + pad_x - tb[0], y + pad_y - tb[1]), text, font, txt_color, None, 0, spacing=spacing
            )
        elif style_variant == "white_bar":
            alpha = rng.randint(200, 242)
            draw.rounded_rectangle(
                [x, y, x + tw + pad_x * 2, y + th + pad_y * 2],
                radius=rng.choice([4, 10]),
                fill=(248, 248, 252, alpha),
            )
            draw_text_with_outline(
                draw, (x + pad_x - tb[0], y + pad_y - tb[1]), text, font, (20, 20, 24, 255), None, 0, spacing=spacing
            )
        elif style_variant == "outline_yellow":
            sw = max(2, int(base_size * 0.11))
            draw_text_with_outline(
                draw,
                (x + pad_x - tb[0], y + pad_y - tb[1]),
                text,
                font,
                (255, 235, 59, 255),
                (15, 15, 18, 255),
                sw,
                spacing=spacing,
                shadow=True,
            )
        else:
            sw = max(2, int(base_size * 0.10))
            draw_text_with_outline(
                draw,
                (x + pad_x - tb[0], y + pad_y - tb[1]),
                text,
                font,
                (255, 255, 255, 255),
                (10, 10, 14, 255),
                sw,
                spacing=spacing,
                shadow=rng.random() < 0.6,
            )

        bbox = layer.getchannel("A").getbbox()
        if not bbox:
            return None
        if any(boxes_overlap(bbox, eb, margin=6) for eb in existing_boxes):
            return None
        return layer, 1, bbox

    # --- title_card templates ---
    if kind == "corner_badge":
        text = rng.choice(cards).split("\n")[0]
        base_size = int(min(W, H) * rng.uniform(0.036, 0.056))
        font = load_font(font_list, max(16, base_size), rng)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox_wh(tb)
        pad_x = int(base_size * rng.uniform(0.45, 0.85))
        pad_y = int(base_size * rng.uniform(0.28, 0.48))
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        if bw > int(W * 0.72):
            return None

        on_left = rng.random() < 0.65
        x = int(W * rng.uniform(0.025, 0.07)) if on_left else max(10, W - bw - int(W * rng.uniform(0.025, 0.07)))
        y = int(H * rng.uniform(0.035, 0.12))

        palettes = [
            ((220, 38, 38, 238), (255, 255, 255, 255)),
            ((24, 24, 30, 230), (255, 255, 255, 255)),
            ((37, 99, 235, 238), (255, 255, 255, 255)),
            ((250, 204, 21, 242), (18, 18, 22, 255)),
            ((248, 250, 252, 238), (15, 23, 42, 255)),
            ((16, 185, 129, 235), (255, 255, 255, 255)),
        ]
        bg_c, fg_c = rng.choice(palettes)
        rad = rng.choice([0, 6, 12, bh // 2])
        draw.rounded_rectangle([x, y, x + bw, y + bh], radius=rad, fill=bg_c)
        # Optional colored left accent bar
        if rad <= 8 and rng.random() < 0.45:
            draw.rectangle([x, y, x + max(5, int(base_size * 0.22)), y + bh], fill=(250, 204, 21, 255))
        draw.text((x + pad_x - tb[0], y + pad_y - tb[1]), text, font=font, fill=fg_c)

    elif kind == "boxed_card":
        text = rng.choice(cards)
        base_size = int(min(W, H) * rng.uniform(0.042, 0.068))
        font = load_font(font_list, max(18, base_size), rng)
        spacing = max(6, int(base_size * 0.26))
        align = rng.choice(["left", "center"])
        tb = draw.multiline_textbbox((0, 0), text, font=font, align=align, spacing=spacing)
        tw, th = bbox_wh(tb)
        if tw > int(W * 0.84):
            scale = (W * 0.80) / max(1, tw)
            base_size = max(16, int(base_size * scale))
            font = load_font(font_list, base_size, rng)
            tb = draw.multiline_textbbox((0, 0), text, font=font, align=align, spacing=spacing)
            tw, th = bbox_wh(tb)

        pad_x = int(base_size * rng.uniform(0.5, 0.9))
        pad_y = int(base_size * rng.uniform(0.35, 0.6))
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        if bw > W - 24 or bh > int(H * 0.65):
            return None

        x = rng.randint(16, max(16, W - bw - 16))
        y = rng.randint(int(H * 0.06), max(int(H * 0.08), int(H * 0.68) - bh))

        palettes = [
            ((15, 23, 42, 232), (248, 250, 252, 255), (99, 102, 241, 255)),
            ((255, 255, 255, 240), (18, 18, 22, 255), (225, 29, 72, 255)),
            ((254, 243, 199, 240), (69, 26, 3, 255), (217, 119, 6, 255)),
            ((17, 24, 39, 215), (253, 224, 71, 255), (253, 224, 71, 255)),
        ]
        bg_c, fg_c, border_c = rng.choice(palettes)
        rad = rng.choice([4, 10, 18])
        draw.rounded_rectangle(
            [x, y, x + bw, y + bh],
            radius=rad,
            fill=bg_c,
            outline=border_c if rng.random() < 0.6 else None,
            width=max(2, int(base_size * 0.08)),
        )
        draw.multiline_text(
            (x + pad_x - tb[0], y + pad_y - tb[1]),
            text,
            font=font,
            fill=fg_c,
            align=align,
            spacing=spacing,
        )

    elif kind == "telop_floating":
        text = rng.choice(cards)
        base_size = int(min(W, H) * rng.uniform(0.055, 0.095))
        font = load_font(font_list, max(22, base_size), rng)
        spacing = max(6, int(base_size * 0.22))
        tb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
        tw, th = bbox_wh(tb)
        if tw > int(W * 0.88):
            scale = (W * 0.84) / max(1, tw)
            base_size = max(18, int(base_size * scale))
            font = load_font(font_list, base_size, rng)
            tb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
            tw, th = bbox_wh(tb)

        x = rng.randint(16, max(16, W - tw - 24))
        y = rng.randint(int(H * 0.06), max(int(H * 0.10), int(H * 0.62) - th))
        fg_c, st_c = rng.choice(
            [
                ((255, 42, 42, 255), (255, 255, 255, 255)),
                ((255, 235, 59, 255), (20, 20, 24, 255)),
                ((255, 255, 255, 255), (220, 38, 38, 255)),
                ((56, 189, 248, 255), (15, 23, 42, 255)),
                ((255, 255, 255, 255), (15, 15, 20, 255)),
            ]
        )
        sw = max(3, int(base_size * 0.13))
        draw_text_with_outline(
            draw, (x - tb[0], y - tb[1]), text, font, fg_c, st_c, sw, align="center", spacing=spacing, shadow=True
        )

    elif kind == "fullscreen_impact":
        # Big multi-line headline (directly strengthens full-screen big text like zdWw52k1BQM)
        lines_pool = [
            "壁のHPが高い場合\n一発では壊せない",
            "ここが一番大事！\n絶対に忘れないで",
            "PRO TIPS FOR\nFAST PROGRESS",
            "완전 초간단\n5분 완성 레시피",
        ]
        text = rng.choice(lines_pool)
        used_fonts = FONTS_EN if text.isascii() else (FONTS_KR if any("\uac00" <= ch <= "\ud7a3" for ch in text) else FONTS_JP)
        base_size = int(min(W, H) * rng.uniform(0.10, 0.145))
        font = load_font(used_fonts, max(28, base_size), rng)
        spacing = max(8, int(base_size * 0.25))
        align = rng.choice(["left", "center"])
        tb = draw.multiline_textbbox((0, 0), text, font=font, align=align, spacing=spacing)
        tw, th = bbox_wh(tb)
        if tw > int(W * 0.92):
            scale = (W * 0.88) / max(1, tw)
            base_size = max(22, int(base_size * scale))
            font = load_font(used_fonts, base_size, rng)
            tb = draw.multiline_textbbox((0, 0), text, font=font, align=align, spacing=spacing)
            tw, th = bbox_wh(tb)

        x = max(14, (W - tw) // 2 + rng.randint(-20, 20))
        x = max(14, min(W - tw - 14, x))
        y = max(16, min(H - th - 20, int(H * rng.uniform(0.14, 0.36))))
        sw = max(4, int(base_size * 0.12))
        fg_c, st_c = rng.choice(
            [
                ((255, 255, 255, 255), (12, 12, 16, 255)),
                ((255, 232, 64, 255), (12, 12, 16, 255)),
                ((255, 68, 68, 255), (255, 255, 255, 255)),
            ]
        )
        draw_text_with_outline(
            draw, (x - tb[0], y - tb[1]), text, font, fg_c, st_c, sw, align=align, spacing=spacing, shadow=True
        )

    elif kind == "vertical_jp":
        phrase = rng.choice(JP_VERTICAL)
        v_text = "\n".join(list(phrase))
        base_size = int(min(W, H) * rng.uniform(0.055, 0.085))
        font = load_font(FONTS_JP, max(20, base_size), rng)
        tb = draw.multiline_textbbox((0, 0), v_text, font=font, align="center", spacing=2)
        tw, th = bbox_wh(tb)
        pad_x, pad_y = int(base_size * 0.35), int(base_size * 0.35)
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        if bh > int(H * 0.82):
            return None
        on_right = rng.random() < 0.55
        x = (W - bw - int(W * rng.uniform(0.03, 0.08))) if on_right else int(W * rng.uniform(0.03, 0.08))
        y = int(H * rng.uniform(0.06, 0.18))
        if rng.random() < 0.65:
            draw.rounded_rectangle([x, y, x + bw, y + bh], radius=8, fill=(24, 24, 30, 225))
            draw.multiline_text(
                (x + pad_x - tb[0], y + pad_y - tb[1]),
                v_text,
                font=font,
                fill=(255, 255, 255, 255),
                align="center",
                spacing=2,
            )
        else:
            sw = max(3, int(base_size * 0.12))
            draw_text_with_outline(
                draw,
                (x + pad_x - tb[0], y + pad_y - tb[1]),
                v_text,
                font,
                (255, 255, 255, 255),
                (180, 20, 20, 255),
                sw,
                align="center",
                spacing=2,
                shadow=True,
            )
    else:
        return None

    bbox = layer.getchannel("A").getbbox()
    if not bbox:
        return None
    if any(boxes_overlap(bbox, eb, margin=8) for eb in existing_boxes):
        return None
    return layer, 0, bbox


def collect_clean_backgrounds() -> list[Path]:
    bgs: list[Path] = []
    if BATCHES_DIR.is_dir():
        for bdir in sorted(BATCHES_DIR.iterdir()):
            if not bdir.is_dir() or "synth" in bdir.name:
                continue
            neg_dir = bdir / "frames" / "negatives"
            if neg_dir.is_dir():
                bgs.extend(sorted(neg_dir.glob("*.jpg")))
    return bgs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate pixel-accurate synthetic title-card training batch.")
    parser.add_argument("--batch", default="2026-12-02_synth")
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    bgs = collect_clean_backgrounds()
    if not bgs:
        print("ERROR: no clean negative background frames found under batches/*/frames/negatives/", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    batch_dir = BATCHES_DIR / args.batch
    cand_dir = batch_dir / "frames" / "candidates"
    labels_dir = batch_dir / "prelabels" / "labels"
    cand_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "prelabels" / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    # Clean old generated files if re-running same batch name
    for old in cand_dir.glob("*.jpg"):
        old.unlink()
    for old in labels_dir.glob("*.txt"):
        old.unlink()

    print(f"Found {len(bgs)} clean real video backgrounds. Generating {args.count} synthetic images -> {batch_dir}")

    tc_total = 0
    bs_total = 0
    both_imgs = 0

    for idx in range(args.count):
        bg_path = rng.choice(bgs)
        base_img = Image.open(bg_path).convert("RGBA")

        # Optional 9:16 vertical crop (~22%) to strengthen vertical Shorts detection
        if rng.random() < 0.22 and base_img.width > base_img.height:
            target_h = base_img.height
            target_w = max(240, int(target_h * 9 / 16))
            left = rng.randint(0, max(0, base_img.width - target_w))
            base_img = base_img.crop((left, 0, left + target_w, target_h))

        # Slight background photometric jitter for variety
        if rng.random() < 0.5:
            rgb = base_img.convert("RGB")
            rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.75, 1.18))
            rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.85, 1.20))
            if rng.random() < 0.2:
                rgb = rgb.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.4)))
            base_img = rgb.convert("RGBA")

        W, H = base_img.size

        # Choose realistic scene recipe: 38% both, 34% title_card only, 28% burned_subtitle only
        r = rng.random()
        if r < 0.38:
            recipe = ["burned_subtitle", rng.choice(["corner_badge", "boxed_card", "telop_floating", "vertical_jp"])]
            if rng.random() < 0.25:
                recipe.append(rng.choice(["corner_badge", "telop_floating"]))
        elif r < 0.72:
            primary = rng.choice(["corner_badge", "boxed_card", "telop_floating", "fullscreen_impact", "vertical_jp"])
            recipe = [primary]
            if primary != "fullscreen_impact" and rng.random() < 0.45:
                recipe.append(rng.choice(["corner_badge", "boxed_card", "telop_floating"]))
        else:
            recipe = ["burned_subtitle"]

        boxes_xyxy: list[tuple[int, int, int, int]] = []
        yolo_lines: list[str] = []
        has_tc = False
        has_bs = False

        for kind in recipe:
            rendered = render_overlay_layer(W, H, kind, rng, boxes_xyxy)
            if rendered is None:
                continue
            layer, cid, (x1, y1, x2, y2) = rendered
            base_img = Image.alpha_composite(base_img, layer)
            # Tight 1px pad clamped to frame
            x1 = max(0, x1 - 1)
            y1 = max(0, y1 - 1)
            x2 = min(W, x2 + 1)
            y2 = min(H, y2 + 1)
            boxes_xyxy.append((x1, y1, x2, y2))

            cx = ((x1 + x2) / 2.0) / W
            cy = ((y1 + y2) / 2.0) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if cid == 0:
                tc_total += 1
                has_tc = True
            else:
                bs_total += 1
                has_bs = True

        if has_tc and has_bs:
            both_imgs += 1

        stem = f"synth_cards__synth{idx:04d}__f01"
        out_jpg = cand_dir / f"{stem}.jpg"
        out_lbl = labels_dir / f"{stem}.txt"
        base_img.convert("RGB").save(out_jpg, format="JPEG", quality=rng.randint(82, 93))
        out_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        if (idx + 1) % 150 == 0 or (idx + 1) == args.count:
            print(f"  Generated {idx + 1}/{args.count} synthetic frames...")

    meta = {
        "batch": args.batch,
        "train_only": True,
        "count": args.count,
        "title_card_boxes": tc_total,
        "burned_subtitle_boxes": bs_total,
        "images_with_both": both_imgs,
    }
    (batch_dir / "synth_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done! {args.count} synthetic frames | title_card={tc_total} boxes, "
        f"burned_subtitle={bs_total} boxes, both={both_imgs} images"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
