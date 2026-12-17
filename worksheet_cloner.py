from collections import deque
import io
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types


DEFAULT_CLONER_MODEL = "gemini-3.5-flash-lite"


def _is_valid_path(val: Any) -> bool:
    return isinstance(val, (str, bytes, os.PathLike))


# ---------------------------------------------------------
# 1. Helper: โหลดฟอนต์และคำนวณขนาดให้อยู่ในกรอบเสมอ
# ---------------------------------------------------------
def _load_font(font_path: Any, size: int) -> ImageFont.FreeTypeFont:
    target_size = max(12, int(size))

    if isinstance(font_path, (bytes, bytearray)):
        try:
            f = ImageFont.truetype(io.BytesIO(bytes(font_path)), target_size)
            test_box = f.getbbox("Ag0")
            if test_box and (test_box[3] - test_box[1]) >= max(8, int(target_size * 0.45)):
                return f
        except Exception:
            pass
    elif isinstance(font_path, io.BytesIO):
        try:
            font_path.seek(0)
            f = ImageFont.truetype(font_path, target_size)
            test_box = f.getbbox("Ag0")
            if test_box and (test_box[3] - test_box[1]) >= max(8, int(target_size * 0.45)):
                return f
        except Exception:
            pass

    candidates: List[Any] = []
    if _is_valid_path(font_path):
        try:
            if os.path.exists(font_path):
                candidates.append(font_path)
        except TypeError:
            pass

    candidates.extend([
        "fonts/Fredoka-SemiBold.ttf",
        "fonts/Fredoka-Bold.ttf",
        "fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/comicbd.ttf",
    ])

    for path in candidates:
        if not _is_valid_path(path):
            continue
        try:
            if not os.path.exists(path):
                continue
            f = ImageFont.truetype(path, target_size)
            test_box = f.getbbox("Ag0")
            if test_box and (test_box[3] - test_box[1]) >= max(8, int(target_size * 0.45)):
                return f
        except Exception:
            pass

    default_font = ImageFont.load_default()
    if hasattr(default_font, "font_variant"):
        try:
            return default_font.font_variant(size=target_size)
        except Exception:
            pass
    return default_font


def _pt_to_px(pt_size: float, dpi: int = 200, boost: float = 2.4) -> int:
    """แปลงขนาดพอยต์ (เช่น 20 สำหรับหัวข้อ, 18 สำหรับโจทย์) เป็นพิกเซลให้เด่นชัดบนหน้ากระดาษ"""
    return max(24, int(round(float(pt_size) * (max(72, int(dpi)) / 72.0) * boost)))


def _fit_font_to_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: float,
    max_height: Optional[float] = None,
    min_size: int = 14,
) -> ImageFont.FreeTypeFont:
    """ลดขนาดฟอนต์ลงอัตโนมัติจนข้อความไม่ล้นทั้งความกว้างและความสูงที่กำหนด"""
    if not text:
        return font
    cur_font = font
    cur_size = int(getattr(cur_font, "size", 24) or 24)
    font_path = getattr(cur_font, "path", None)

    for _ in range(80):
        bb = draw.textbbox((0, 0), text, font=cur_font)
        tw = float(bb[2] - bb[0])
        th = float(bb[3] - bb[1])
        ok_w = (max_width <= 0) or (tw <= max_width)
        ok_h = (max_height is None) or (max_height <= 0) or (th <= max_height)
        if ok_w and ok_h:
            return cur_font
        if cur_size <= min_size:
            break
        cur_size = max(min_size, cur_size - 2)
        cur_font = _load_font(font_path, cur_size)

    return cur_font


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: float,
    center_y: float,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    max_width: Optional[float] = None,
    max_height: Optional[float] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> None:
    """
    วาดข้อความให้อยู่กึ่งกลาง (center_x, center_y) และบังคับให้อยู่ภายในกรอบกระดาษ/กล่องเสมอ
    bounds = (min_x, min_y, max_x, max_y)
    """
    if not text:
        return
    use_font = _fit_font_to_box(
        draw=draw,
        text=text,
        font=font,
        max_width=float(max_width) if max_width is not None else 0.0,
        max_height=float(max_height) if max_height is not None else None,
        min_size=14,
    )

    bb = draw.textbbox((0, 0), text, font=use_font)
    tw = float(bb[2] - bb[0])
    th = float(bb[3] - bb[1])

    cx = float(center_x)
    cy = float(center_y)
    if bounds is not None:
        b_x1, b_y1, b_x2, b_y2 = bounds
        if (b_x2 - b_x1) > tw:
            cx = max(b_x1 + tw / 2.0, min(b_x2 - tw / 2.0, cx))
        else:
            cx = (b_x1 + b_x2) / 2.0
        if (b_y2 - b_y1) > th:
            cy = max(b_y1 + th / 2.0, min(b_y2 - th / 2.0, cy))
        else:
            cy = (b_y1 + b_y2) / 2.0

    tx = cx - (tw / 2.0) - float(bb[0])
    ty = cy - (th / 2.0) - float(bb[1])

    if bounds is not None:
        b_x1, b_y1, b_x2, b_y2 = bounds
        tx = max(b_x1 - float(bb[0]), min(b_x2 - float(bb[2]), tx))
        ty = max(b_y1 - float(bb[1]), min(b_y2 - float(bb[3]), ty))

    draw.text((tx, ty), text, fill=fill, font=use_font)


def _draw_left_text_clamped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: float,
    y: float,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    max_width: float,
    bounds: Tuple[float, float, float, float],
) -> None:
    """วาดข้อความชิดซ้ายภายในขอบเขตที่กำหนด ห้ามล้นออกนอกกรอบ"""
    if not text:
        return
    use_font = _fit_font_to_box(
        draw=draw,
        text=text,
        font=font,
        max_width=max(20.0, float(max_width)),
        max_height=None,
        min_size=14,
    )
    bb = draw.textbbox((0, 0), text, font=use_font)
    b_x1, b_y1, b_x2, b_y2 = bounds
    px = max(b_x1 - float(bb[0]), min(b_x2 - float(bb[2]), float(x)))
    py = max(b_y1 - float(bb[1]), min(b_y2 - float(bb[3]), float(y)))
    draw.text((px, py), text, fill=fill, font=use_font)


def fit_font_to_target_height(
    draw: ImageDraw.ImageDraw,
    text: str,
    target_height_px: int,
    max_width_px: int,
    font_path: Optional[str] = None,
) -> ImageFont.FreeTypeFont:
    desired_h = max(16, int(target_height_px))
    best_font = _load_font(font_path, desired_h)
    probe = _load_font(font_path, 48)
    pb = draw.textbbox((0, 0), text or "0", font=probe)
    probe_h = max(1, pb[3] - pb[1])
    est_size = max(16, min(200, int(round(48.0 * (desired_h / probe_h)))))

    for sz in range(est_size + 4, 14, -1):
        f = _load_font(font_path, sz)
        bb = draw.textbbox((0, 0), text or "0", font=f)
        th = bb[3] - bb[1]
        tw = bb[2] - bb[0]
        if th <= int(desired_h * 1.08) and tw <= max(16, max_width_px):
            return f
    return best_font


def _fit_text_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path: Optional[str] = None,
    min_size: int = 32,
    max_size: int = 140,
    font_scale: float = 1.15,
) -> ImageFont.FreeTypeFont:
    scale = max(0.5, float(font_scale))
    target_w = max(24, int(box_w * 1.15 * scale))
    target_h = max(24, int(box_h * 1.25 * scale))
    upper = max(min_size, min(max_size, int(max(target_h, target_w * 0.9) * scale)))
    for size in range(upper, min_size - 1, -2):
        font = _load_font(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= target_w and th <= target_h:
            return font
    return _load_font(font_path, min_size)


def _norm_to_px(
    box_2d: Any,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
    except (TypeError, ValueError):
        return None
    x1 = max(0, min(img_w, int((xmin / 1000.0) * img_w)))
    y1 = max(0, min(img_h, int((ymin / 1000.0) * img_h)))
    x2 = max(0, min(img_w, int((xmax / 1000.0) * img_w)))
    y2 = max(0, min(img_h, int((ymax / 1000.0) * img_h)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _candidate_gemini_models(preferred_model: Optional[str] = None) -> List[str]:
    models: List[str] = []
    for m in [
        preferred_model,
        DEFAULT_CLONER_MODEL,
        "gemini-3.5-flash",
    ]:
        if m and str(m).strip():
            cleaned = str(m).strip().removeprefix("models/")
            if cleaned not in models:
                models.append(cleaned)
    if not models:
        models.append(DEFAULT_CLONER_MODEL)
    return models


def _call_gemini_with_fallback(
    client: genai.Client,
    contents: Any,
    config: types.GenerateContentConfig,
    preferred_model: Optional[str] = None,
) -> types.GenerateContentResponse:
    errors: List[str] = []
    for m_name in _candidate_gemini_models(preferred_model):
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=contents,
                config=config,
            )
            if resp is not None:
                return resp
        except Exception as e:
            errors.append(f"{m_name} -> {e}")
            continue
    raise RuntimeError(" | ".join(errors) if errors else "ไม่พบโมเดลที่พร้อมใช้งาน")


# ---------------------------------------------------------
# 2. โหมดไม่ใช้ AI: สแกนกรอบสล็อตจริง + สร้างกรอบตาราง + สุ่มโจทย์ใหม่
# ---------------------------------------------------------
def scan_worksheet_slots_exact(
    image: Image.Image,
    expected_rows: int = 4,
    expected_slots_per_row: int = 5,
    blank_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.array(rgb, dtype=np.uint8)

    lum = arr.mean(axis=2)
    bg_lum = float(np.percentile(lum, 90))
    dark_mask = lum < (bg_lum - 28.0)

    mx = max(2, int(img_w * 0.025))
    my = max(2, int(img_h * 0.025))
    inner_mask = np.zeros_like(dark_mask, dtype=bool)
    inner_mask[my : img_h - my, mx : img_w - mx] = dark_mask[my : img_h - my, mx : img_w - mx]

    h_run_max = int(img_w * 0.75)
    clean_mask = inner_mask.copy()
    for y in range(my, img_h - my):
        if clean_mask[y].sum() > h_run_max:
            clean_mask[y, :] = False

    row_counts = clean_mask.sum(axis=1).astype(np.float32)
    body_start = int(img_h * 0.18)
    body_end = int(img_h * 0.96)

    band_h = (body_end - body_start) / max(1, expected_rows)
    row_ranges: List[Tuple[int, int]] = []
    for r in range(expected_rows):
        y_a = int(body_start + r * band_h)
        y_b = int(body_start + (r + 1) * band_h)
        pad_search = max(4, int(band_h * 0.12))
        top_slice = row_counts[max(body_start, y_a - pad_search) : min(body_end, y_a + pad_search)]
        if len(top_slice) > 0:
            y_a = max(body_start, y_a - pad_search) + int(np.argmin(top_slice))
        bot_slice = row_counts[max(body_start, y_b - pad_search) : min(body_end, y_b + pad_search)]
        if len(bot_slice) > 0:
            y_b = max(body_start, y_b - pad_search) + int(np.argmin(bot_slice))
        if y_b <= y_a + 10:
            y_a = int(body_start + r * band_h + band_h * 0.06)
            y_b = int(body_start + (r + 1) * band_h - band_h * 0.06)
        row_ranges.append((y_a, y_b))

    blanks = set(blank_indices or [3, 5])
    detected_digit_heights: List[int] = []
    items: List[Dict[str, Any]] = []

    for r_idx, (ry1, ry2) in enumerate(row_ranges, start=1):
        sub = clean_mask[ry1:ry2, mx : img_w - mx]
        sh, sw = sub.shape
        if sh <= 4 or sw <= 4:
            continue

        visited = np.zeros_like(sub, dtype=bool)
        comps: List[Tuple[int, int, int, int]] = []

        for y in range(sh):
            xs = np.where(sub[y] & (~visited[y]))[0]
            for x in xs:
                if visited[y, x]:
                    continue
                q = deque([(y, x)])
                visited[y, x] = True
                min_x = max_x = x
                min_y = max_y = y
                area = 0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and sub[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

                bw = max_x - min_x + 1
                bh = max_y - min_y + 1
                if area >= 6 and bw < sw * 0.55 and bh < sh * 0.85:
                    comps.append((mx + min_x, ry1 + min_y, mx + max_x + 1, ry1 + max_y + 1))

        slots_zone_x1 = mx + int((img_w - 2 * mx) * 0.25)
        slots_zone_x2 = img_w - mx - int((img_w - 2 * mx) * 0.04)

        row_digit_boxes: List[Tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in comps:
            cx = (x1 + x2) / 2.0
            bh = y2 - y1
            bw = x2 - x1
            if slots_zone_x1 <= cx <= slots_zone_x2 and 8 <= bh <= int((ry2 - ry1) * 0.65) and bw <= int((ry2 - ry1) * 0.85):
                row_digit_boxes.append((x1, y1, x2, y2))
                detected_digit_heights.append(bh)

        zone_w = max(40, slots_zone_x2 - slots_zone_x1)
        col_w = zone_w / max(1, expected_slots_per_row)

        if row_digit_boxes:
            med_cy = float(np.median([(b[1] + b[3]) / 2.0 for b in row_digit_boxes]))
            med_h = float(np.median([(b[3] - b[1]) for b in row_digit_boxes]))
            slot_half_h = max(10.0, med_h * 0.72)
            sy1 = max(ry1, med_cy - slot_half_h)
            sy2 = min(ry2, med_cy + slot_half_h)
        else:
            sy1 = ry1 + (ry2 - ry1) * 0.30
            sy2 = ry1 + (ry2 - ry1) * 0.65

        slots: List[Dict[str, Any]] = []
        for c in range(expected_slots_per_row):
            slot_no = c + 1
            sx1 = slots_zone_x1 + c * col_w + col_w * 0.14
            sx2 = slots_zone_x1 + (c + 1) * col_w - col_w * 0.14

            in_col = [
                b for b in row_digit_boxes
                if (slots_zone_x1 + c * col_w) <= ((b[0] + b[2]) / 2.0) < (slots_zone_x1 + (c + 1) * col_w)
            ]
            if in_col:
                main_b = max(in_col, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                mcx = (main_b[0] + main_b[2]) / 2.0
                mcy = (main_b[1] + main_b[3]) / 2.0
                half_w = max((main_b[2] - main_b[0]) * 0.65, col_w * 0.32)
                half_h = max((main_b[3] - main_b[1]) * 0.65, (sy2 - sy1) * 0.5)
                sx1 = max(slots_zone_x1, mcx - half_w)
                sx2 = min(slots_zone_x2, mcx + half_w)
                cur_sy1 = max(ry1, mcy - half_h)
                cur_sy2 = min(ry2, mcy + half_h)
            else:
                cur_sy1, cur_sy2 = sy1, sy2

            slots.append({
                "slot_index": slot_no,
                "is_blank": slot_no in blanks,
                "value": "",
                "box": [
                    round((cur_sy1 / img_h) * 1000.0, 1),
                    round((sx1 / img_w) * 1000.0, 1),
                    round((cur_sy2 / img_h) * 1000.0, 1),
                    round((sx2 / img_w) * 1000.0, 1),
                ],
            })

        img_box = [
            round(((ry1 + (ry2 - ry1) * 0.25) / img_h) * 1000.0, 1),
            round(((mx + (img_w - 2 * mx) * 0.05) / img_w) * 1000.0, 1),
            round(((ry1 + (ry2 - ry1) * 0.75) / img_h) * 1000.0, 1),
            round(((mx + (img_w - 2 * mx) * 0.16) / img_w) * 1000.0, 1),
        ]

        items.append({
            "id": r_idx,
            "problem_box": [
                round((ry1 / img_h) * 1000.0, 1),
                round((slots_zone_x1 / img_w) * 1000.0, 1),
                round((ry2 / img_h) * 1000.0, 1),
                round((slots_zone_x2 / img_w) * 1000.0, 1),
            ],
            "image_box": img_box,
            "slots": slots,
        })

    median_digit_h = int(np.median(detected_digit_heights)) if detected_digit_heights else max(16, int(img_h * 0.02))

    return {
        "mode": "exact_pixel_scan",
        "worksheet_type": f"{expected_slots_per_row}-slot exact scanned grid",
        "target_digit_height_px": median_digit_h,
        "items": items,
    }


def scan_detected_elements_layout(
    image: Image.Image,
    blank_right_boxes: bool = True,
) -> Dict[str, Any]:
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.array(rgb, dtype=np.uint8)

    lum = arr.mean(axis=2)
    bg_lum = float(np.percentile(lum, 92))
    mask = lum < (bg_lum - 25.0)

    mx = max(2, int(img_w * 0.02))
    my = max(2, int(img_h * 0.02))
    work = np.zeros_like(mask, dtype=bool)
    work[my : img_h - my, mx : img_w - mx] = mask[my : img_h - my, mx : img_w - mx]

    h_long = work.sum(axis=1) > int(img_w * 0.65)
    work[h_long, :] = False
    v_long = work.sum(axis=0) > int(img_h * 0.65)
    work[:, v_long] = False

    visited = np.zeros_like(work, dtype=bool)
    raw_boxes: List[Tuple[int, int, int, int]] = []

    for y in range(my, img_h - my):
        xs = np.where(work[y] & (~visited[y]))[0]
        for x in xs:
            if visited[y, x]:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            area = 0
            while q:
                cy, cx = q.popleft()
                area += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if my <= ny < img_h - my and mx <= nx < img_w - mx:
                        if not visited[ny, nx] and work[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

            bw = max_x - min_x + 1
            bh = max_y - min_y + 1
            if area >= 12 and bw < img_w * 0.45 and bh < img_h * 0.35:
                raw_boxes.append((min_x, min_y, max_x + 1, max_y + 1))

    body_boxes = [b for b in raw_boxes if ((b[1] + b[3]) / 2.0) > img_h * 0.17]
    body_boxes.sort(key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    row_clusters: List[List[Tuple[int, int, int, int]]] = []
    row_y_centers: List[float] = []
    row_tol = max(18.0, img_h * 0.045)

    for b in body_boxes:
        cy = (b[1] + b[3]) / 2.0
        placed = False
        for idx, r_cy in enumerate(row_y_centers):
            if abs(cy - r_cy) <= row_tol:
                row_clusters[idx].append(b)
                row_y_centers[idx] = float(np.mean([(x[1] + x[3]) / 2.0 for x in row_clusters[idx]]))
                placed = True
                break
        if not placed:
            row_clusters.append([b])
            row_y_centers.append(cy)

    items: List[Dict[str, Any]] = []
    digit_heights: List[int] = []

    for r_idx, group in enumerate(row_clusters, start=1):
        if len(group) < 2:
            continue
        group_sorted = sorted(group, key=lambda b: b[0])
        rx1 = min(b[0] for b in group_sorted)
        ry1 = min(b[1] for b in group_sorted)
        rx2 = max(b[2] for b in group_sorted)
        ry2 = max(b[3] for b in group_sorted)

        left_candidates = [b for b in group_sorted if ((b[0] + b[2]) / 2.0) < img_w * 0.50]
        right_candidates = [b for b in group_sorted if ((b[0] + b[2]) / 2.0) >= img_w * 0.55]

        slots: List[Dict[str, Any]] = []
        for s_i, rb in enumerate(right_candidates, start=1):
            bx1, by1, bx2, by2 = rb
            bh = by2 - by1
            if 8 <= bh <= img_h * 0.08:
                digit_heights.append(bh)
            slots.append({
                "slot_index": s_i,
                "is_blank": bool(blank_right_boxes and s_i == len(right_candidates)),
                "value": "",
                "box": [
                    round((by1 / img_h) * 1000.0, 1),
                    round((bx1 / img_w) * 1000.0, 1),
                    round((by2 / img_h) * 1000.0, 1),
                    round((bx2 / img_w) * 1000.0, 1),
                ],
            })

        image_box = None
        if left_candidates:
            lx1 = min(b[0] for b in left_candidates)
            ly1 = min(b[1] for b in left_candidates)
            lx2 = max(b[2] for b in left_candidates)
            ly2 = max(b[3] for b in left_candidates)
            image_box = [
                round((ly1 / img_h) * 1000.0, 1),
                round((lx1 / img_w) * 1000.0, 1),
                round((ly2 / img_h) * 1000.0, 1),
                round((lx2 / img_w) * 1000.0, 1),
            ]

        items.append({
            "id": r_idx,
            "problem_box": [
                round((ry1 / img_h) * 1000.0, 1),
                round((rx1 / img_w) * 1000.0, 1),
                round((ry2 / img_h) * 1000.0, 1),
                round((rx2 / img_w) * 1000.0, 1),
            ],
            "image_box": image_box,
            "slots": slots,
        })

    target_h = int(np.median(digit_heights)) if digit_heights else max(16, int(img_h * 0.02))
    return {
        "mode": "scanned_first_no_fixed_grid",
        "worksheet_type": "auto-scanned elements layout",
        "target_digit_height_px": target_h,
        "items": items,
    }


def build_grid_slot_layout(
    rows: int = 4,
    cols_per_row: int = 5,
    grid_box_norm: Tuple[float, float, float, float] = (240.0, 120.0, 880.0, 880.0),
    blank_indices: Optional[List[int]] = None,
    has_image_slot_per_row: bool = False,
    image_col_width_ratio: float = 0.14,
) -> Dict[str, Any]:
    blanks = set(blank_indices or [2, 4])
    g_ymin, g_xmin, g_ymax, g_xmax = grid_box_norm
    total_h = g_ymax - g_ymin
    total_w = g_xmax - g_xmin
    row_h = total_h / max(1, rows)

    items: List[Dict[str, Any]] = []
    for r in range(rows):
        ry1 = g_ymin + r * row_h + row_h * 0.12
        ry2 = g_ymin + (r + 1) * row_h - row_h * 0.12

        image_box = None
        slots_xmin = g_xmin
        if has_image_slot_per_row:
            img_w_norm = total_w * image_col_width_ratio
            image_box = [
                round(ry1, 1),
                round(g_xmin, 1),
                round(ry2, 1),
                round(g_xmin + img_w_norm * 0.85, 1),
            ]
            slots_xmin = g_xmin + img_w_norm

        slots_total_w = g_xmax - slots_xmin
        col_w = slots_total_w / max(1, cols_per_row)

        slots: List[Dict[str, Any]] = []
        for c in range(cols_per_row):
            slot_no = c + 1
            sx1 = slots_xmin + c * col_w + col_w * 0.10
            sx2 = slots_xmin + (c + 1) * col_w - col_w * 0.10
            slots.append({
                "slot_index": slot_no,
                "is_blank": slot_no in blanks,
                "value": "",
                "box": [round(ry1, 1), round(sx1, 1), round(ry2, 1), round(sx2, 1)],
            })

        items.append({
            "id": r + 1,
            "problem_box": [round(ry1, 1), round(slots_xmin, 1), round(ry2, 1), round(g_xmax, 1)],
            "image_box": image_box,
            "slots": slots,
        })

    return {
        "mode": "rule_grid_no_ai",
        "worksheet_type": f"{cols_per_row}-slot sequence/math grid",
        "items": items,
    }


def generate_problems_no_ai(
    layout_data: Dict[str, Any],
    num_pages: int = 5,
    mode: str = "sequence",
    min_val: int = 1,
    max_val: int = 30,
    step: int = 1,
    seed: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    items = layout_data.get("items", [])
    pages: List[List[Dict[str, Any]]] = []
    seen_signatures = set()

    for _ in range(max(1, int(num_pages))):
        page_probs: List[Dict[str, Any]] = []
        for it in items:
            slots = it.get("slots") or []
            n_slots = max(1, len(slots))

            full_vals: List[str] = []
            for _attempt in range(50):
                if mode == "addition" and n_slots >= 3:
                    a = rng.randint(min_val, max_val)
                    b = rng.randint(min_val, max_val)
                    ans = a + b
                    full_vals = [str(a), "+", str(b), "=", str(ans)][:n_slots]
                    while len(full_vals) < n_slots:
                        full_vals.append("")
                elif mode == "subtraction" and n_slots >= 3:
                    a = rng.randint(max(min_val + 1, 2), max_val)
                    b = rng.randint(min_val, max(min_val, a - 1))
                    ans = a - b
                    full_vals = [str(a), "-", str(b), "=", str(ans)][:n_slots]
                    while len(full_vals) < n_slots:
                        full_vals.append("")
                else:
                    actual_step = step if step != 0 else 1
                    span = actual_step * (n_slots - 1)
                    if actual_step > 0:
                        start_max = max(min_val, max_val - span)
                        start = rng.randint(min_val, start_max) if start_max >= min_val else min_val
                    else:
                        start_min = min(max_val, min_val - span)
                        start = rng.randint(start_min, max_val) if max_val >= start_min else max_val
                    full_vals = [str(start + i * actual_step) for i in range(n_slots)]

                sig = tuple(full_vals)
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    break

            shown_vals = [
                "" if bool(sl.get("is_blank", False)) else (full_vals[i] if i < len(full_vals) else "")
                for i, sl in enumerate(slots)
            ]
            page_probs.append({
                "prompt": " ".join(v if v else "_" for v in shown_vals),
                "answer": " ".join(full_vals),
                "slot_values": shown_vals,
                "slot_answers": full_vals,
            })
        pages.append(page_probs)

    return pages


def draw_debug_slots(base_img: Image.Image, layout_data: Dict[str, Any]) -> Image.Image:
    canvas = base_img.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    for it in layout_data.get("items", []):
        item_id = it.get("id", "?")
        img_px = _norm_to_px(it.get("image_box"), w, h)
        if img_px:
            ix1, iy1, ix2, iy2 = img_px
            draw.rectangle([ix1, iy1, ix2, iy2], outline=(140, 40, 200), width=2)
            draw.text((ix1 + 2, max(0, iy1 - 12)), f"IMG#{item_id}", fill=(140, 40, 200))

        for idx, sl in enumerate(it.get("slots") or [], start=1):
            s_px = _norm_to_px(sl.get("box"), w, h)
            if not s_px:
                continue
            x1, y1, x2, y2 = s_px
            is_blank = bool(sl.get("is_blank", False))
            color = (230, 110, 0) if is_blank else (0, 102, 220)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1 + 2, max(0, y1 - 12)), f"{item_id}:{idx}{'B' if is_blank else ''}", fill=color)

    return canvas


def erase_slots_and_images(
    original_img: Image.Image,
    layout_data: Dict[str, Any],
    erase_images: bool = False,
) -> Image.Image:
    return create_clean_template(
        original_image=original_img,
        layout_data=layout_data,
        pad=1,
        erase_image_slots=erase_images,
    )


def render_page_no_ai(
    clean_template: Image.Image,
    layout_data: Dict[str, Any],
    page_probs: List[Dict[str, Any]],
    is_answer_key: bool = False,
    font_path: Optional[str] = None,
    slot_images: Optional[List[Image.Image]] = None,
    offset_x: int = 0,
    offset_y: int = 0,
    font_scale: float = 1.15,
) -> Image.Image:
    per_item = len(layout_data.get("items", []))
    offsets: Dict[str, Tuple[int, int]] = {}
    for idx, it in enumerate(layout_data.get("items", [])):
        item_id = it.get("id", idx + 1)
        for s_i, sl in enumerate(it.get("slots") or []):
            slot_no = sl.get("slot_index", s_i + 1)
            offsets[f"{item_id}:{slot_no}"] = (offset_x, offset_y)

    return render_cloned_page(
        clean_template=clean_template,
        layout_data=layout_data,
        page_problems=page_probs[:per_item] if per_item else page_probs,
        is_answer_key=is_answer_key,
        font_path=font_path,
        slot_images=slot_images,
        slot_offsets=offsets,
        font_scale=font_scale,
    )


def pages_to_us_letter_pdf(pages: List[Image.Image], dpi: int = 200) -> bytes:
    return export_cloned_pdf(pages=pages, dpi=dpi)


# ---------------------------------------------------------
# 3. โหมด AI: วิเคราะห์โครงสร้างใบงานแบบกำหนดกรอบสล็อต
# ---------------------------------------------------------
def analyze_worksheet_layout(
    image: Image.Image,
    api_key: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not api_key or not str(api_key).strip():
        raise ValueError("ไม่พบ Gemini API Key กรุณากรอก API Key ในแถบด้านซ้ายก่อนใช้งาน")

    client = genai.Client(api_key=str(api_key).strip())
    prompt = """
Analyze this printable worksheet image carefully in slot-based mode.
For each problem row/card on the worksheet, identify:
1. Every individual number/text/blank slot along the problem in order (`slots`), with its exact normalized box `[ymin, xmin, ymax, xmax]`.
2. Any decorative or illustrative icon/clipart box (`image_box`) belonging to that problem row if present.

Return STRICT JSON with this exact schema:
{
  "worksheet_type": "e.g., 5-number sequence fill 2 missing, addition, missing number",
  "grade_level": "e.g., Kindergarten, Grade 1",
  "difficulty_notes": "pattern, number range, and blank pattern",
  "items": [
    {
      "id": 1,
      "original_prompt": "full sequence or equation shown",
      "original_answer": "missing values or answer",
      "problem_box": [ymin, xmin, ymax, xmax],
      "answer_box": [ymin, xmin, ymax, xmax],
      "image_box": [ymin, xmin, ymax, xmax],
      "slots": [
        {
          "slot_index": 1,
          "is_blank": true,
          "value": "",
          "box": [ymin, xmin, ymax, xmax]
        }
      ]
    }
  ]
}
"""
    response = _call_gemini_with_fallback(
        client=client,
        contents=[image.convert("RGB"), prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
        preferred_model=model_name,
    )
    raw_text = response.text or "{}"
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
    if "items" not in data or not isinstance(data["items"], list):
        data["items"] = []
    return data


# ---------------------------------------------------------
# 4. ลบเฉพาะตัวเลข/รูปภาพในสล็อตให้เนียนกับพื้นหลังเดิม
# ---------------------------------------------------------
def erase_region_smooth(
    img_arr: np.ndarray,
    box_px: Tuple[int, int, int, int],
    pad: int = 1,
    erase_all_inside: bool = False,
) -> None:
    h, w = img_arr.shape[:2]
    x1, y1, x2, y2 = box_px
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return

    ring_samples = []
    ring_pad = 4
    if y1 > ring_pad:
        ring_samples.append(img_arr[max(0, y1 - ring_pad):y1, max(0, x1 - ring_pad):min(w, x2 + ring_pad)].reshape(-1, 3))
    if y2 + ring_pad < h:
        ring_samples.append(img_arr[y2:min(h, y2 + ring_pad), max(0, x1 - ring_pad):min(w, x2 + ring_pad)].reshape(-1, 3))
    if x1 > ring_pad:
        ring_samples.append(img_arr[y1:y2, max(0, x1 - ring_pad):x1].reshape(-1, 3))
    if x2 + ring_pad < w:
        ring_samples.append(img_arr[y1:y2, x2:min(w, x2 + ring_pad)].reshape(-1, 3))

    if ring_samples:
        samples = np.vstack(ring_samples).astype(np.float32)
        lum = samples.mean(axis=1)
        bright = samples[lum >= np.percentile(lum, 65)]
        fill_rgb = np.median(bright if len(bright) > 0 else samples, axis=0).astype(np.uint8)
    else:
        fill_rgb = np.array([255, 255, 255], dtype=np.uint8)

    if erase_all_inside:
        img_arr[y1:y2, x1:x2] = fill_rgb
        return

    region = img_arr[y1:y2, x1:x2].astype(np.float32)
    bg_lum = float(fill_rgb.mean())
    mask = region.mean(axis=2) < (bg_lum - 12.0)
    if np.any(mask):
        region[mask] = fill_rgb.astype(np.float32)
        img_arr[y1:y2, x1:x2] = np.clip(region, 0, 255).astype(np.uint8)
    else:
        img_arr[y1:y2, x1:x2] = fill_rgb


def create_clean_template(
    original_image: Image.Image,
    layout_data: Dict[str, Any],
    pad: int = 1,
    erase_image_slots: bool = False,
) -> Image.Image:
    rgb = original_image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.array(rgb, dtype=np.uint8)

    for item in layout_data.get("items", []):
        if erase_image_slots:
            img_px = _norm_to_px(item.get("image_box"), img_w, img_h)
            if img_px:
                erase_region_smooth(arr, img_px, pad=pad, erase_all_inside=True)

        slots = item.get("slots") or []
        if isinstance(slots, list) and len(slots) > 0:
            for sl in slots:
                s_px = _norm_to_px(sl.get("box"), img_w, img_h)
                if s_px and not sl.get("is_blank", False):
                    erase_region_smooth(arr, s_px, pad=pad, erase_all_inside=False)
        else:
            p_px = _norm_to_px(item.get("problem_box"), img_w, img_h)
            if p_px:
                erase_region_smooth(arr, p_px, pad=pad, erase_all_inside=False)

    return Image.fromarray(arr)


# ---------------------------------------------------------
# 5. โหมด AI: เจนชุดโจทย์ใหม่ตามโครงสร้างสล็อตของแต่ละข้อ
# ---------------------------------------------------------
def generate_cloned_problems(
    layout_data: Dict[str, Any],
    num_pages: int,
    api_key: str,
    custom_instruction: str = "",
    model_name: Optional[str] = None,
) -> List[List[Dict[str, Any]]]:
    if not api_key or not str(api_key).strip():
        raise ValueError("ไม่พบ Gemini API Key กรุณากรอก API Key ในแถบด้านซ้ายก่อนใช้งาน")

    items = layout_data.get("items", [])
    per_page = len(items)
    if per_page == 0:
        return []

    slots_per_item = [len(it.get("slots") or []) for it in items]
    sample_items = [
        {
            "original_prompt": it.get("original_prompt", ""),
            "original_answer": it.get("original_answer", ""),
            "slots": it.get("slots", []),
        }
        for it in items[:4]
    ]
    client = genai.Client(api_key=str(api_key).strip())
    prompt = f"""
Generate {num_pages} NEW unique worksheet pages matching this exact slot layout:
- Type: {layout_data.get("worksheet_type", "worksheet problem")}
- Difficulty / Pattern notes: {layout_data.get("difficulty_notes", "")}
- Problems per page: {per_page}
- Slots per item: {slots_per_item}
- Reference items: {json.dumps(sample_items, ensure_ascii=False)}
{f"- Extra teacher instruction: {custom_instruction}" if custom_instruction else ""}

Return STRICT JSON:
{{
  "pages": [
    [
      {{
        "prompt": "summary text",
        "answer": "summary answer",
        "slot_values": ["", "", "5", "6", "7"],
        "slot_answers": ["3", "4", "5", "6", "7"]
      }}
    ]
  ]
}}
"""
    response = _call_gemini_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.6,
        ),
        preferred_model=model_name,
    )
    raw_text = response.text or "{}"
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        data = json.loads(match.group(0)) if match else {"pages": []}

    pages = data.get("pages", [])
    normalized_pages: List[List[Dict[str, Any]]] = []
    for p_idx in range(num_pages):
        src_page = pages[p_idx] if p_idx < len(pages) else (pages[-1] if pages else [])
        page_items: List[Dict[str, Any]] = []
        for i in range(per_page):
            src_it = src_page[i] if i < len(src_page) else {}
            page_items.append({
                "prompt": str(src_it.get("prompt", "")),
                "answer": str(src_it.get("answer", "")),
                "slot_values": [str(x) for x in (src_it.get("slot_values") or [])],
                "slot_answers": [str(x) for x in (src_it.get("slot_answers") or [])],
            })
        normalized_pages.append(page_items)
    return normalized_pages


# ---------------------------------------------------------
# 6. วาดตัวเลขใหม่และรูปภาพใหม่ลงตามกรอบสล็อตเดิมเป๊ะๆ (ไม่ล้นขอบ)
# ---------------------------------------------------------
def render_cloned_page(
    clean_template: Image.Image,
    layout_data: Dict[str, Any],
    page_problems: List[Dict[str, Any]],
    is_answer_key: bool = False,
    font_path: Optional[str] = None,
    text_color: Tuple[int, int, int] = (25, 25, 25),
    answer_color: Tuple[int, int, int] = (210, 35, 42),
    page_label: Optional[str] = None,
    slot_images: Optional[List[Image.Image]] = None,
    slot_offsets: Optional[Dict[str, Tuple[int, int]]] = None,
    font_scale: float = 1.15,
) -> Image.Image:
    img = clean_template.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    safe_margin = max(16.0, min(img_w, img_h) * 0.025)
    page_bounds = (safe_margin, safe_margin, img_w - safe_margin, img_h - safe_margin)

    items = layout_data.get("items", [])
    offsets = slot_offsets or {}
    scanned_digit_h = layout_data.get("target_digit_height_px")

    base_prob_px = _pt_to_px(18, dpi=max(120, int(round(img_h / 11.0))), boost=2.0)
    slot_max_font = max(base_prob_px, int(img_h * 0.038))
    slot_min_font = max(base_prob_px, int(img_h * 0.02))
    box_max_font = max(base_prob_px, int(img_h * 0.042))

    for idx, item in enumerate(items):
        if idx >= len(page_problems):
            break
        item_id = item.get("id", idx + 1)
        prob = page_problems[idx]

        if slot_images:
            img_px = _norm_to_px(item.get("image_box"), img_w, img_h)
            if img_px:
                ix1, iy1, ix2, iy2 = img_px
                ibw, ibh = max(12, ix2 - ix1), max(12, iy2 - iy1)
                raw_clip = slot_images[idx % len(slot_images)].convert("RGBA")
                raw_clip.thumbnail((int(ibw * 0.92), int(ibh * 0.92)), Image.Resampling.LANCZOS)
                paste_x = max(int(safe_margin), min(img_w - int(safe_margin) - raw_clip.width, ix1 + (ibw - raw_clip.width) // 2))
                paste_y = max(int(safe_margin), min(img_h - int(safe_margin) - raw_clip.height, iy1 + (ibh - raw_clip.height) // 2))
                img.paste(raw_clip, (paste_x, paste_y), mask=raw_clip)

        raw_slots = item.get("slots") or []
        slot_vals = prob.get("slot_values") or []
        slot_ans = prob.get("slot_answers") or []

        if raw_slots:
            paired = []
            for s_i, sl in enumerate(raw_slots):
                s_px = _norm_to_px(sl.get("box"), img_w, img_h)
                if not s_px:
                    continue
                val_str = slot_vals[s_i].strip() if s_i < len(slot_vals) else ""
                ans_str = slot_ans[s_i].strip() if s_i < len(slot_ans) else ""
                paired.append((s_px[0], s_i, sl, s_px, val_str, ans_str))

            paired.sort(key=lambda t: t[0])

            for _, s_i, sl, s_px, val_str, ans_str in paired:
                x1, y1, x2, y2 = s_px
                slot_no = sl.get("slot_index", s_i + 1)
                dx, dy = offsets.get(f"{item_id}:{slot_no}", (0, 0))
                x1 = max(int(safe_margin), min(img_w - int(safe_margin) - 16, x1 + dx))
                x2 = max(x1 + 16, min(img_w - int(safe_margin), x2 + dx))
                y1 = max(int(safe_margin), min(img_h - int(safe_margin) - 16, y1 + dy))
                y2 = max(y1 + 16, min(img_h - int(safe_margin), y2 + dy))

                bw, bh = max(16, x2 - x1), max(16, y2 - y1)
                is_blank = bool(sl.get("is_blank", False))

                draw_str = ""
                fill_rgb = text_color
                if not is_blank and val_str:
                    draw_str = val_str
                    fill_rgb = text_color
                elif is_answer_key and ans_str:
                    draw_str = ans_str
                    fill_rgb = answer_color

                if draw_str:
                    if scanned_digit_h:
                        desired_h = max(base_prob_px, int(round(float(scanned_digit_h) * font_scale)))
                        font = fit_font_to_target_height(
                            draw=draw,
                            text=draw_str,
                            target_height_px=min(desired_h, int(bh * 0.95)),
                            max_width_px=max(16, int(bw * 0.95)),
                            font_path=font_path,
                        )
                    else:
                        font = _fit_text_font(
                            draw,
                            draw_str,
                            bw,
                            bh,
                            font_path=font_path,
                            min_size=slot_min_font,
                            max_size=slot_max_font,
                            font_scale=font_scale,
                        )
                    _draw_centered_text(
                        draw=draw,
                        text=draw_str,
                        center_x=x1 + bw / 2.0,
                        center_y=y1 + bh / 2.0,
                        font=font,
                        fill=fill_rgb,
                        max_width=bw * 0.95,
                        max_height=bh * 0.95,
                        bounds=page_bounds,
                    )
        else:
            p_text = str(prob.get("prompt", "")).strip()
            a_text = str(prob.get("answer", "")).strip()
            p_px = _norm_to_px(item.get("problem_box"), img_w, img_h)
            if p_px and p_text:
                x1, y1, x2, y2 = p_px
                bw, bh = max(16, x2 - x1), max(16, y2 - y1)
                font = _fit_text_font(
                    draw,
                    p_text,
                    bw,
                    bh,
                    font_path=font_path,
                    min_size=slot_min_font,
                    max_size=box_max_font,
                    font_scale=font_scale,
                )
                _draw_centered_text(
                    draw=draw,
                    text=p_text,
                    center_x=x1 + bw / 2.0,
                    center_y=y1 + bh / 2.0,
                    font=font,
                    fill=text_color,
                    max_width=bw * 0.95,
                    max_height=bh * 0.95,
                    bounds=page_bounds,
                )

            if is_answer_key and a_text:
                a_px = _norm_to_px(item.get("answer_box"), img_w, img_h)
                if a_px:
                    ax1, ay1, ax2, ay2 = a_px
                    abw, abh = max(16, ax2 - ax1), max(16, ay2 - ay1)
                    afont = _fit_text_font(
                        draw,
                        a_text,
                        abw,
                        abh,
                        font_path=font_path,
                        min_size=slot_min_font,
                        max_size=box_max_font,
                        font_scale=font_scale,
                    )
                    _draw_centered_text(
                        draw=draw,
                        text=a_text,
                        center_x=ax1 + abw / 2.0,
                        center_y=ay1 + abh / 2.0,
                        font=afont,
                        fill=answer_color,
                        max_width=abw * 0.95,
                        max_height=abh * 0.95,
                        bounds=page_bounds,
                    )

    if page_label:
        badge_font = _load_font(font_path, max(20, int(img_h * 0.018)))
        _draw_left_text_clamped(
            draw=draw,
            text=page_label,
            x=safe_margin + 8,
            y=safe_margin + 4,
            font=badge_font,
            fill=answer_color if is_answer_key else (100, 100, 100),
            max_width=img_w - 2 * safe_margin - 20,
            bounds=page_bounds,
        )

    return img


# ---------------------------------------------------------
# 7. วิเคราะห์รูปแบบจริงจากภาพ + สร้างใบงานใหม่ + Export PDF
# ---------------------------------------------------------
def _scan_real_image_structure(image: Image.Image) -> Dict[str, Any]:
    """
    สแกนโครงสร้างแถวและช่องในภาพใบงานจริง เพื่อตรวจจับ:
    - จำนวนแถวโจทย์ในส่วนเนื้อหา
    - จำนวนช่องต่อแถว
    - ตำแหน่งช่องที่หมึกเบา/ว่าง (น่าจะเป็นช่องว่างให้เติม) เทียบกับช่องที่หมึกเข้ม
    """
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.array(rgb, dtype=np.uint8)

    lum = arr.mean(axis=2)
    bg_lum = float(np.percentile(lum, 92))
    dark = lum < (bg_lum - 24.0)

    mx = max(2, int(img_w * 0.03))
    top_cut = int(img_h * 0.16)
    bot_cut = int(img_h * 0.95)
    body = dark[top_cut:bot_cut, mx : img_w - mx]
    bh, bw = body.shape

    row_sum = body.sum(axis=1).astype(np.float32)
    smooth_k = max(3, int(bh * 0.01))
    kernel = np.ones(smooth_k, dtype=np.float32) / smooth_k
    row_smooth = np.convolve(row_sum, kernel, mode="same")

    active_thresh = max(4.0, float(np.percentile(row_smooth, 60)) * 0.35)
    row_bands: List[Tuple[int, int]] = []
    in_band = False
    b_start = 0
    min_band_h = max(12, int(bh * 0.03))

    for y in range(bh):
        if row_smooth[y] >= active_thresh and not in_band:
            in_band = True
            b_start = y
        elif row_smooth[y] < active_thresh and in_band:
            if (y - b_start) >= min_band_h:
                row_bands.append((b_start, y))
            in_band = False
    if in_band and (bh - b_start) >= min_band_h:
        row_bands.append((b_start, bh))

    items_per_page = max(3, min(10, len(row_bands) if len(row_bands) >= 3 else 6))

    # ประเมินจำนวนช่องต่อแถวและความหนาแน่นของหมึกในแต่ละช่อง
    col_counts: List[int] = []
    slot_densities: List[List[float]] = []

    sample_bands = row_bands if row_bands else [
        (int(i * bh / items_per_page), int((i + 1) * bh / items_per_page))
        for i in range(items_per_page)
    ]

    for y1, y2 in sample_bands[:8]:
        band_slice = body[y1:y2, int(bw * 0.12) : int(bw * 0.96)]
        if band_slice.size == 0:
            continue
        col_proj = band_slice.sum(axis=0).astype(np.float32)
        c_thresh = max(1.0, float(col_proj.max()) * 0.18)
        is_col = col_proj >= c_thresh

        segs: List[Tuple[int, int]] = []
        in_s = False
        s0 = 0
        for x in range(len(is_col)):
            if is_col[x] and not in_s:
                in_s = True
                s0 = x
            elif not is_col[x] and in_s:
                if (x - s0) >= 4:
                    segs.append((s0, x))
                in_s = False
        if in_s and (len(is_col) - s0) >= 4:
            segs.append((s0, len(is_col)))

        if 3 <= len(segs) <= 7:
            col_counts.append(len(segs))
            dens = [float(band_slice[:, sx1:sx2].mean()) for sx1, sx2 in segs]
            slot_densities.append(dens)

    slots_per_item = int(np.median(col_counts)) if col_counts else 5
    slots_per_item = max(3, min(7, slots_per_item))

    # หาช่องที่ค่าเฉลี่ยหมึกต่ำกว่าเพื่อน (มักเป็นช่องว่าง/เส้นประ/กรอบเปล่า)
    blank_positions: List[int] = []
    matching_dens = [d for d in slot_densities if len(d) == slots_per_item]
    if matching_dens:
        avg_d = np.mean(np.array(matching_dens, dtype=np.float32), axis=0)
        order = np.argsort(avg_d)
        # เลือกตำแหน่งที่บางที่สุด 1-2 ช่อง (ยกเว้นช่องแรกสุดถ้ามีอย่างน้อย 3 ช่อง)
        for idx_c in order:
            pos_1based = int(idx_c) + 1
            if pos_1based not in blank_positions:
                blank_positions.append(pos_1based)
            if len(blank_positions) >= 2:
                break
        blank_positions.sort()

    if not blank_positions:
        blank_positions = [2, slots_per_item] if slots_per_item >= 4 else [2]

    return {
        "worksheet_title": "Math Practice Worksheet",
        "grade_level": "Kindergarten - Grade 2",
        "activity_type": "sequence",
        "items_per_page": items_per_page,
        "slots_per_item": slots_per_item,
        "blank_positions": blank_positions,
        "min_value": 1,
        "max_value": 20,
        "step": 1,
        "instructions": "Look at each row carefully and fill in the missing values.",
        "_analysis_method": "local_pixel_scan",
        "_analysis_status": (
            f"สแกนโครงสร้างภาพจริง: พบ {len(row_bands)} แถว, ประมาณ {slots_per_item} ช่อง/แถว, "
            f"ช่องที่บาง/ว่างที่น่าจะเป็นช่องเติม {blank_positions}"
        ),
    }


def analyze_worksheet_pattern(
    image: Image.Image,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    วิเคราะห์รูปแบบของไฟล์ภาพที่อัปโหลดจริงทุกครั้ง
    - ถ้ามี Gemini API Key จะวิเคราะห์ด้วย Gemini Vision โดยตรง (และแนบสถานะ/ข้อผิดพลาดหากเรียก AI ไม่สำเร็จ)
    - ถ้าไม่มี API Key จะสแกนโครงสร้างแถว/ช่อง/ความหนาแน่นหมึกจากภาพจริง
    """
    scanned = _scan_real_image_structure(image)

    clean_key = (api_key or "").strip()
    if not clean_key:
        scanned["_analysis_status"] = (
            "โหมดสแกนโครงสร้างภาพจริง (ยังไม่ได้กรอก Gemini API Key) — " + scanned["_analysis_status"]
        )
        return scanned

    try:
        client = genai.Client(api_key=clean_key)
        prompt = """
Inspect this worksheet image carefully and extract its exact structure and math activity so we can generate new matching worksheets.
Look closely at:
- The title/topic and grade level
- Whether the problems are addition, subtraction, number sequence/skip-counting, or count_match
- How many problem rows/items appear on a page (3 to 10)
- How many slots/boxes/numbers appear per row (3 to 7)
- Which 1-based slot positions are blanks/boxes to fill in
- The number range (min_value, max_value) and step

Return STRICT JSON:
{
  "worksheet_title": "concise worksheet title matching the image",
  "grade_level": "e.g. Kindergarten, Grade 1, Grade 2",
  "activity_type": "sequence or addition or subtraction or count_match",
  "items_per_page": 6,
  "slots_per_item": 5,
  "blank_positions": [2, 5],
  "min_value": 1,
  "max_value": 20,
  "step": 1,
  "instructions": "clear student instruction matching the worksheet"
}
"""
        resp = _call_gemini_with_fallback(
            client=client,
            contents=[image.convert("RGB"), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
            preferred_model=model_name,
        )
        raw = resp.text or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {}

        act_type = str(parsed.get("activity_type") or scanned["activity_type"]).strip().lower()
        if act_type not in {"sequence", "addition", "subtraction", "count_match"}:
            act_type = scanned["activity_type"]

        slots_cnt = max(3, min(7, int(parsed.get("slots_per_item", scanned["slots_per_item"]))))
        raw_blanks = parsed.get("blank_positions") or scanned["blank_positions"]
        clean_blanks = [
            int(x) for x in raw_blanks
            if str(x).isdigit() and 1 <= int(x) <= slots_cnt
        ] or [min(2, slots_cnt), slots_cnt]

        min_v = int(parsed.get("min_value", scanned["min_value"]))
        max_v = max(min_v + 1, int(parsed.get("max_value", scanned["max_value"])))
        step_v = int(parsed.get("step", scanned["step"])) or 1

        return {
            "worksheet_title": str(parsed.get("worksheet_title") or scanned["worksheet_title"]).strip(),
            "grade_level": str(parsed.get("grade_level") or scanned["grade_level"]).strip(),
            "activity_type": act_type,
            "items_per_page": max(3, min(10, int(parsed.get("items_per_page", scanned["items_per_page"])))),
            "slots_per_item": slots_cnt,
            "blank_positions": sorted(set(clean_blanks)),
            "min_value": min_v,
            "max_value": max_v,
            "step": step_v,
            "instructions": str(parsed.get("instructions") or scanned["instructions"]).strip(),
            "_analysis_method": "gemini_vision",
            "_analysis_status": "วิเคราะห์ด้วย Gemini Vision สำเร็จตามภาพต้นฉบับ",
        }
    except Exception as e:
        fallback = dict(scanned)
        fallback["_analysis_method"] = "local_pixel_fallback"
        fallback["_analysis_status"] = (
            f"เรียก Gemini Vision ไม่สำเร็จ ({e}) จึงใช้ผลสแกนโครงสร้างภาพจริงแทน"
        )
        return fallback


def generate_fresh_items_from_pattern(
    pattern: Dict[str, Any],
    num_pages: int = 5,
    seed: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    activity = str(pattern.get("activity_type", "sequence")).lower()
    items_per_page = max(1, int(pattern.get("items_per_page", 6)))
    slots_cnt = max(2, int(pattern.get("slots_per_item", 5)))
    blanks = set(pattern.get("blank_positions") or [2, slots_cnt])
    min_v = int(pattern.get("min_value", 1))
    max_v = max(min_v + 1, int(pattern.get("max_value", 20)))
    step_v = int(pattern.get("step", 1)) or 1

    all_pages: List[List[Dict[str, Any]]] = []

    for _ in range(max(1, int(num_pages))):
        used_keys = set()
        page_items: List[Dict[str, Any]] = []

        for q_no in range(1, items_per_page + 1):
            full_slots: List[str] = []
            for _try in range(60):
                if activity == "addition":
                    a = rng.randint(min_v, max_v)
                    b = rng.randint(min_v, max_v)
                    c = a + b
                    base_seq = [str(a), "+", str(b), "=", str(c)]
                    full_slots = (base_seq * ((slots_cnt // len(base_seq)) + 1))[:slots_cnt]
                elif activity == "subtraction":
                    a = rng.randint(max(min_v + 2, 3), max_v + 2)
                    b = rng.randint(min_v, max(min_v, a - 1))
                    c = a - b
                    base_seq = [str(a), "-", str(b), "=", str(c)]
                    full_slots = (base_seq * ((slots_cnt // len(base_seq)) + 1))[:slots_cnt]
                elif activity == "count_match":
                    cnt = rng.randint(max(1, min_v), min(12, max_v))
                    full_slots = [str(cnt), str(cnt)]
                else:
                    span = step_v * (slots_cnt - 1)
                    if step_v > 0:
                        hi = max(min_v, max_v - span)
                        start = rng.randint(min_v, hi) if hi >= min_v else min_v
                    else:
                        lo = min(max_v, min_v - span)
                        start = rng.randint(lo, max_v) if max_v >= lo else max_v
                    full_slots = [str(start + i * step_v) for i in range(slots_cnt)]

                sig = tuple(full_slots)
                if sig not in used_keys:
                    used_keys.add(sig)
                    break

            shown_slots = [
                "" if ((idx + 1) in blanks and activity != "count_match") else val
                for idx, val in enumerate(full_slots)
            ]
            page_items.append({
                "no": q_no,
                "prompt": " ".join(v if v else "___" for v in shown_slots),
                "answer": " ".join(full_slots),
                "slot_values": shown_slots,
                "slot_answers": full_slots,
            })

        all_pages.append(page_items)

    return all_pages


def render_fresh_worksheet_page(
    pattern: Dict[str, Any],
    page_items: List[Dict[str, Any]],
    page_number: int,
    total_pages: int,
    is_answer_key: bool = False,
    font_path: Optional[str] = None,
    dpi: int = 200,
) -> Image.Image:
    """
    วาดหน้าใบงานใหม่ลงหน้ากระดาษ US Letter (8.5" x 11")
    กำหนดขนาดหัวข้อ = 20 และโจทย์ = 18 พร้อมบังคับขอบเขตทุกชิ้นให้อยู่ในหน้ากระดาษเสมอ
    """
    w = int(8.5 * dpi)
    h = int(11.0 * dpi)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    margin_x = int(w * 0.06)
    top_y = int(h * 0.04)
    inner_left = margin_x + 28.0
    inner_right = w - margin_x - 28.0
    inner_top = top_y + 20.0
    inner_bottom = h - top_y - 20.0
    inner_w = max(120.0, inner_right - inner_left)
    page_bounds = (inner_left, inner_top, inner_right, inner_bottom)

    title_px = _pt_to_px(20, dpi=dpi, boost=2.2)
    problem_px = _pt_to_px(18, dpi=dpi, boost=2.2)
    sub_px = _pt_to_px(13, dpi=dpi, boost=1.8)

    title_str = str(pattern.get("worksheet_title") or "Math Practice Worksheet").strip()
    if is_answer_key:
        title_str = f"{title_str} — Answer Key"

    title_font = _fit_font_to_box(
        draw=draw,
        text=title_str,
        font=_load_font(font_path, title_px),
        max_width=inner_w - 24.0,
        min_size=20,
    )
    sub_font = _load_font(font_path, sub_px)
    item_font = _load_font(font_path, problem_px)
    slot_font = _load_font(font_path, problem_px)

    draw.rounded_rectangle(
        [margin_x, top_y, w - margin_x, h - top_y],
        radius=24,
        outline=(95, 130, 115),
        width=4,
    )

    tb = draw.textbbox((0, 0), title_str, font=title_font)
    th = float(tb[3] - tb[1])
    title_center_y = inner_top + max(34.0, th * 0.72)
    _draw_centered_text(
        draw=draw,
        text=title_str,
        center_x=w / 2.0,
        center_y=title_center_y,
        font=title_font,
        fill=(25, 45, 35),
        max_width=inner_w - 24.0,
        max_height=th * 1.2,
        bounds=page_bounds,
    )

    cursor_y = title_center_y + th / 2.0 + max(24.0, h * 0.014)
    if not is_answer_key:
        _draw_left_text_clamped(
            draw=draw,
            text="Name: ________________________      Date: ______________",
            x=inner_left,
            y=cursor_y,
            font=sub_font,
            fill=(55, 55, 55),
            max_width=inner_w,
            bounds=page_bounds,
        )
        cursor_y += sub_px + max(16.0, h * 0.009)

    inst_str = str(pattern.get("instructions") or "Complete each item carefully.").strip()
    _draw_left_text_clamped(
        draw=draw,
        text=inst_str,
        x=inner_left,
        y=cursor_y,
        font=sub_font,
        fill=(40, 40, 40),
        max_width=inner_w,
        bounds=page_bounds,
    )

    div_y = cursor_y + sub_px + max(18.0, h * 0.01)
    draw.line([margin_x + 20, div_y, w - margin_x - 20, div_y], fill=(175, 195, 185), width=3)

    footer_zone_h = sub_px + max(38.0, h * 0.022)
    body_top = div_y + max(18.0, h * 0.012)
    body_bottom = max(body_top + 120.0, h - top_y - footer_zone_h)
    n_items = max(1, len(page_items))
    row_h = (body_bottom - body_top) / n_items

    for idx, it in enumerate(page_items):
        ry1 = int(max(body_top, body_top + idx * row_h + row_h * 0.07))
        ry2 = int(min(body_bottom, body_top + (idx + 1) * row_h - row_h * 0.07))
        if ry2 <= ry1 + 20:
            continue

        row_left = margin_x + 24
        row_right = w - margin_x - 24
        row_bounds = (float(row_left + 8), float(ry1 + 4), float(row_right - 8), float(ry2 - 4))

        draw.rounded_rectangle(
            [row_left, ry1, row_right, ry2],
            radius=16,
            outline=(140, 165, 155),
            fill=(248, 252, 250) if idx % 2 == 1 else (255, 255, 255),
            width=3,
        )

        q_label = f"{it.get('no', idx + 1)}."
        qb = draw.textbbox((0, 0), q_label, font=item_font)
        q_w = float(qb[2] - qb[0])
        _draw_centered_text(
            draw=draw,
            text=q_label,
            center_x=row_left + 16.0 + q_w / 2.0,
            center_y=(ry1 + ry2) / 2.0,
            font=item_font,
            fill=(30, 30, 30),
            max_width=max(40.0, q_w + 12.0),
            max_height=(ry2 - ry1) * 0.85,
            bounds=row_bounds,
        )

        slots = it.get("slot_answers") if is_answer_key else (it.get("slot_values") or [])
        if not slots:
            txt = str(it.get("answer") if is_answer_key else it.get("prompt", "")).strip()
            if txt:
                avail_w = max(80.0, (row_right - row_left) - 95.0)
                _draw_left_text_clamped(
                    draw=draw,
                    text=txt,
                    x=row_left + 85.0,
                    y=(ry1 + ry2) / 2.0 - problem_px * 0.45,
                    font=slot_font,
                    fill=(210, 35, 42) if is_answer_key else (25, 25, 25),
                    max_width=avail_w,
                    bounds=row_bounds,
                )
            continue

        slots_x1 = row_left + max(64.0, q_w + 28.0)
        slots_x2 = row_right - 18.0
        slots_span = max(80.0, slots_x2 - slots_x1)
        step_x = slots_span / len(slots)
        box_w = max(48.0, min(step_x * 0.80, 145.0))
        box_h = max(42.0, min((ry2 - ry1) * 0.72, 128.0))
        cy = (ry1 + ry2) / 2.0

        for s_i, val in enumerate(slots):
            cx = slots_x1 + s_i * step_x + step_x * 0.5
            bx1 = int(max(row_left + 8, cx - box_w / 2.0))
            bx2 = int(min(row_right - 8, cx + box_w / 2.0))
            by1 = int(max(ry1 + 6, cy - box_h / 2.0))
            by2 = int(min(ry2 - 6, cy + box_h / 2.0))

            val_str = str(val or "").strip()
            draw.rounded_rectangle(
                [bx1, by1, bx2, by2],
                radius=12,
                outline=(85, 110, 100),
                fill=(255, 255, 255),
                width=3,
            )
            if val_str:
                txt_col = (210, 35, 42) if is_answer_key else (20, 20, 20)
                inner_box_w = max(20.0, (bx2 - bx1) - 10.0)
                inner_box_h = max(20.0, (by2 - by1) - 8.0)
                _draw_centered_text(
                    draw=draw,
                    text=val_str,
                    center_x=(bx1 + bx2) / 2.0,
                    center_y=(by1 + by2) / 2.0,
                    font=slot_font,
                    fill=txt_col,
                    max_width=inner_box_w,
                    max_height=inner_box_h,
                    bounds=row_bounds,
                )

    grade_txt = str(pattern.get("grade_level") or "").strip()
    footer_str = f"Page {page_number} of {total_pages}" + (f"  -  {grade_txt}" if grade_txt else "")
    _draw_centered_text(
        draw=draw,
        text=footer_str,
        center_x=w / 2.0,
        center_y=h - top_y - (footer_zone_h / 2.0),
        font=sub_font,
        fill=(90, 90, 90),
        max_width=inner_w - 20.0,
        max_height=footer_zone_h * 0.85,
        bounds=page_bounds,
    )

    return canvas


def export_cloned_pdf(
    pages: List[Image.Image],
    dpi: int = 200,
) -> bytes:
    if not pages:
        return b""

    target_w = int(8.5 * dpi)
    target_h = int(11.0 * dpi)
    pdf_pages = []

    for p in pages:
        canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
        p_rgb = p.convert("RGB")
        ratio = min(target_w / p_rgb.width, target_h / p_rgb.height)
        new_w = int(p_rgb.width * ratio)
        new_h = int(p_rgb.height * ratio)
        resized = p_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        pdf_pages.append(canvas)

    buf = io.BytesIO()
    pdf_pages[0].save(
        buf,
        format="PDF",
        save_all=True,
        append_images=pdf_pages[1:],
        resolution=dpi,
    )
    buf.seek(0)
    return buf.getvalue()
