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


# ---------------------------------------------------------
# 1. Helper: โหลดฟอนต์และคำนวณขนาดให้พอดีกับกรอบสล็อต
# ---------------------------------------------------------
def _load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    candidates = []
    if font_path and os.path.exists(font_path):
        candidates.append(font_path)
    candidates.extend([
        "fonts/Fredoka-SemiBold.ttf",
        "fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/comicbd.ttf",
    ])
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _pt_to_px(pt_size: float, dpi: int = 200, boost: float = 1.65) -> int:
    """แปลงขนาดพอยต์ (เช่น 20 สำหรับหัวข้อ, 18 สำหรับโจทย์) เป็นพิกเซลให้เด่นอ่านง่ายบนใบงาน"""
    return max(16, int(round(float(pt_size) * (max(72, int(dpi)) / 72.0) * boost)))


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: float,
    center_y: float,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    max_width: Optional[float] = None,
) -> None:
    """วาดข้อความให้อยู่กึ่งกลางจุด (center_x, center_y) อย่างแม่นยำโดยอิง bounding box จริง"""
    if not text:
        return
    use_font = font
    if max_width is not None and max_width > 10:
        bbox = draw.textbbox((0, 0), text, font=use_font)
        tw = bbox[2] - bbox[0]
        if tw > max_width and getattr(use_font, "size", None):
            ratio = max_width / max(1.0, float(tw))
            new_sz = max(14, int(float(use_font.size) * ratio))
            font_path = getattr(use_font, "path", None)
            use_font = _load_font(font_path, new_sz)

    bb = draw.textbbox((0, 0), text, font=use_font)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]
    tx = center_x - (tw / 2.0) - bb[0]
    ty = center_y - (th / 2.0) - bb[1]
    draw.text((tx, ty), text, fill=fill, font=use_font)


def fit_font_to_target_height(
    draw: ImageDraw.ImageDraw,
    text: str,
    target_height_px: int,
    max_width_px: int,
    font_path: Optional[str] = None,
) -> ImageFont.FreeTypeFont:
    """ปรับขนาดฟอนต์ให้สูงเท่ากับตัวเลขต้นฉบับในภาพจริง (target_height_px) และไม่ล้นความกว้างช่อง"""
    desired_h = max(12, int(target_height_px))
    best_font = _load_font(font_path, desired_h)
    probe = _load_font(font_path, 40)
    pb = draw.textbbox((0, 0), text or "0", font=probe)
    probe_h = max(1, pb[3] - pb[1])
    est_size = max(12, min(180, int(round(40.0 * (desired_h / probe_h)))))

    for sz in range(est_size + 4, 11, -1):
        f = _load_font(font_path, sz)
        bb = draw.textbbox((0, 0), text or "0", font=f)
        th = bb[3] - bb[1]
        tw = bb[2] - bb[0]
        if th <= int(desired_h * 1.08) and tw <= max(14, max_width_px):
            return f
    return best_font


def _fit_text_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path: Optional[str] = None,
    min_size: int = 24,
    max_size: int = 120,
    font_scale: float = 1.15,
) -> ImageFont.FreeTypeFont:
    """คำนวณขนาดฟอนต์ให้ใหญ่และชัดเจนพอดีกับกรอบสล็อต"""
    scale = max(0.5, float(font_scale))
    target_w = max(20, int(box_w * 1.25 * scale))
    target_h = max(20, int(box_h * 1.35 * scale))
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
    """สร้างรายชื่อโมเดลสำรอง โดยตัดชื่อพรีวิวและรุ่นเก่าที่ทำให้ 404 ออก"""
    models: List[str] = []
    for m in [
        preferred_model,
        DEFAULT_CLONER_MODEL,
        "gemini-3.5-flash",
    ]:
        if m and str(m).strip():
            cleaned = str(m).strip().removeprefix("models/")
            if "preview" in cleaned or any(old in cleaned for old in ("2.5", "1.5", "3.1")):
                continue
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
    """
    สแกนภาพใบงานจริงเพื่อหาตำแหน่งแถวโจทย์, ไอคอนด้านซ้าย, แต่ละช่อง (1..N)
    และวัดความสูงตัวเลขต้นฉบับ (median_digit_height_px) เพื่อให้ขนาดตัวเลขใหม่เท่าต้นฉบับ
    """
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
    """
    สแกนหาชิ้นส่วนจริงในภาพก่อน แล้วจึงกำหนดกรอบจากตำแหน่งที่ตรวจพบจริง
    ไม่ใช้พิกัดตารางฟิกตายตัว
    """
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
    """
    สร้างโครงสร้าง layout แบบกำหนดกรอบสล็อตเองโดยไม่ใช้ AI
    blank_indices: ตำแหน่งช่อง (เริ่มที่ 1) ที่เว้นว่างให้นักเรียนเติม เช่น [2, 4]
    """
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
    """สุ่มโจทย์ใหม่และเฉลยตามกติกา Python โดยไม่พึ่ง AI"""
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
    """วาดกรอบสล็อตและกรอบรูปภาพทับบนภาพเพื่อตรวจสอบตำแหน่ง"""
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
    """ลบเฉพาะช่องตัวเลขที่ไม่ใช่ช่องว่างและ/หรือกรอบรูปภาพแบบไม่ใช้ AI"""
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
    """เรนเดอร์หน้าใบงานด้วยโหมดกำหนดสล็อตแบบไม่ใช้ AI พร้อมรองรับ offset แกน X/Y"""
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
    """แปลงรายการหน้าภาพเป็นไฟล์ PDF ขนาด US Letter (8.5" x 11")"""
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

Rules:
- All coordinates MUST be normalized integers from 0 to 1000: [ymin, xmin, ymax, xmax].
- `slots` must cover each individual number/blank position tightly so new numbers sit centered in their exact slot.
- Set `image_box` to null if the item has no separate icon/illustration box.
- Do NOT include page title, Name/Date header, or top instructions in `items`.
"""

    try:
        response = _call_gemini_with_fallback(
            client=client,
            contents=[image.convert("RGB"), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
            preferred_model=model_name,
        )
    except Exception as e:
        raise RuntimeError(
            f"เรียก Gemini Vision ไม่สำเร็จ (ตรวจสอบ API Key, Quota หรือชื่อโมเดล): {e}"
        ) from e

    raw_text = response.text or "{}"
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
        else:
            raise ValueError("ไม่สามารถอ่านผลลัพธ์ JSON จาก Gemini Vision ได้")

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
        if len(bright) > 0:
            fill_rgb = np.median(bright, axis=0).astype(np.uint8)
        else:
            fill_rgb = np.median(samples, axis=0).astype(np.uint8)
    else:
        fill_rgb = np.array([255, 255, 255], dtype=np.uint8)

    if erase_all_inside:
        img_arr[y1:y2, x1:x2] = fill_rgb
        return

    region = img_arr[y1:y2, x1:x2].astype(np.float32)
    bg_lum = float(fill_rgb.mean())
    reg_lum = region.mean(axis=2)
    mask = reg_lum < (bg_lum - 12.0)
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
    worksheet_type = layout_data.get("worksheet_type", "worksheet problem")
    difficulty = layout_data.get("difficulty_notes", "")

    client = genai.Client(api_key=str(api_key).strip())
    prompt = f"""
Generate {num_pages} NEW unique worksheet pages matching this exact slot layout:
- Type: {worksheet_type}
- Difficulty / Pattern notes: {difficulty}
- Problems per page: {per_page}
- Slots per item: {slots_per_item}
- Reference items: {json.dumps(sample_items, ensure_ascii=False)}
{f"- Extra teacher instruction: {custom_instruction}" if custom_instruction else ""}

Rules:
1. For each item on each page, return `slot_values` (list of strings matching slot count; "" for blank slots) and `slot_answers` (list of strings for full answer key).
2. Also return `prompt` and `answer` summaries for compatibility.
3. Ensure NO duplicate items within the same page and vary values across pages.
4. Return STRICT JSON:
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

    try:
        response = _call_gemini_with_fallback(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.6,
            ),
            preferred_model=model_name,
        )
    except Exception as e:
        raise RuntimeError(
            f"เรียก Gemini เจนโจทย์ใหม่ไม่สำเร็จ (ตรวจสอบ API Key, Quota หรือชื่อโมเดล): {e}"
        ) from e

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
# 6. วาดตัวเลขใหม่และรูปภาพใหม่ลงตามกรอบสล็อตเดิมเป๊ะๆ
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
    """
    วาดตัวเลขใหม่ลงกึ่งกลางแต่ละ slot โดยใช้ขนาดให้ใกล้เคียงความสูงตัวเลขต้นฉบับ
    และเรียงสล็อตตามแนวนอนเพื่อให้ตำแหน่งตรงกับแถวเดิม
    """
    img = clean_template.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    items = layout_data.get("items", [])
    offsets = slot_offsets or {}
    scanned_digit_h = layout_data.get("target_digit_height_px")

    # กำหนดสเกลอ้างอิงให้ตัวเลขโจทย์เด่นสมส่วน (ขนาดฐาน ~18pt)
    base_prob_px = _pt_to_px(18, dpi=max(120, int(round(img_h / 11.0))), boost=1.45)
    slot_max_font = max(base_prob_px, int(img_h * 0.036))
    slot_min_font = max(base_prob_px, int(img_h * 0.018))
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
                raw_clip.thumbnail((int(ibw * 0.95), int(ibh * 0.95)), Image.Resampling.LANCZOS)
                paste_x = ix1 + (ibw - raw_clip.width) // 2
                paste_y = iy1 + (ibh - raw_clip.height) // 2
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
                x1 += dx
                x2 += dx
                y1 += dy
                y2 += dy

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
                            target_height_px=desired_h,
                            max_width_px=max(16, int(bw * 1.1)),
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
                        max_width=bw * 1.15,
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
                    max_width=bw * 1.15,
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
                        max_width=abw * 1.15,
                    )

    if page_label:
        badge_font = _load_font(font_path, max(18, int(img_h * 0.018)))
        draw.text(
            (int(img_w * 0.03), int(img_h * 0.015)),
            page_label,
            fill=answer_color if is_answer_key else (100, 100, 100),
            font=badge_font,
        )

    return img


# ---------------------------------------------------------
# 7. วิเคราะห์รูปแบบและสร้างหน้าใบงานใหม่ + Export PDF
# ---------------------------------------------------------
def analyze_worksheet_pattern(
    image: Image.Image,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    วิเคราะห์รูปแบบของใบงานต้นฉบับ เพื่อถอดกติกาการสร้างใบงานใหม่
    หากไม่มี api_key หรือเรียก AI ไม่ได้ จะถอยกลับไปวิเคราะห์เชิงโครงสร้างจากภาพอัตโนมัติ
    """
    fallback_pattern = {
        "worksheet_title": "Number Sequence Practice",
        "grade_level": "Kindergarten - Grade 1",
        "activity_type": "sequence",  # sequence | addition | subtraction | count_match
        "items_per_page": 6,
        "slots_per_item": 5,
        "blank_positions": [3, 5],
        "min_value": 1,
        "max_value": 20,
        "step": 1,
        "instructions": "Fill in the missing numbers in each sequence.",
    }

    if not api_key or not str(api_key).strip():
        return fallback_pattern

    try:
        client = genai.Client(api_key=str(api_key).strip())
        prompt = """
Inspect this worksheet image and extract its structural pattern so we can generate fresh, clean US Letter worksheets in the same style.
Return STRICT JSON:
{
  "worksheet_title": "concise worksheet title",
  "grade_level": "e.g. Kindergarten, Grade 1",
  "activity_type": "sequence or addition or subtraction or count_match",
  "items_per_page": 6,
  "slots_per_item": 5,
  "blank_positions": [3, 5],
  "min_value": 1,
  "max_value": 20,
  "step": 1,
  "instructions": "short student direction"
}
Rules:
- `items_per_page` between 4 and 10.
- `slots_per_item` between 3 and 7.
- `blank_positions` are 1-based indices within `slots_per_item`.
"""
        resp = _call_gemini_with_fallback(
            client=client,
            contents=[image.convert("RGB"), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
            preferred_model=model_name,
        )
        raw = resp.text or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {}

        slots_cnt = max(3, min(7, int(parsed.get("slots_per_item", fallback_pattern["slots_per_item"]))))
        raw_blanks = parsed.get("blank_positions") or fallback_pattern["blank_positions"]
        clean_blanks = [
            int(x) for x in raw_blanks
            if str(x).isdigit() and 1 <= int(x) <= slots_cnt
        ] or [min(2, slots_cnt), slots_cnt]

        return {
            "worksheet_title": str(parsed.get("worksheet_title") or fallback_pattern["worksheet_title"]).strip(),
            "grade_level": str(parsed.get("grade_level") or fallback_pattern["grade_level"]).strip(),
            "activity_type": str(parsed.get("activity_type") or "sequence").strip().lower(),
            "items_per_page": max(3, min(12, int(parsed.get("items_per_page", fallback_pattern["items_per_page"])))),
            "slots_per_item": slots_cnt,
            "blank_positions": sorted(set(clean_blanks)),
            "min_value": int(parsed.get("min_value", fallback_pattern["min_value"])),
            "max_value": max(int(parsed.get("min_value", 1)) + 1, int(parsed.get("max_value", fallback_pattern["max_value"]))),
            "step": int(parsed.get("step", fallback_pattern["step"])) or 1,
            "instructions": str(parsed.get("instructions") or fallback_pattern["instructions"]).strip(),
        }
    except Exception:
        return fallback_pattern


def generate_fresh_items_from_pattern(
    pattern: Dict[str, Any],
    num_pages: int = 5,
    seed: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    """สร้างชุดโจทย์และเฉลยใหม่ตามรูปแบบที่วิเคราะห์ได้ โดยไม่ซ้ำกันในแต่ละหน้า"""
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
    กำหนดขนาดหัวข้อ = 20 และโจทย์ = 18 ให้เด่นชัดเจนและจัดกึ่งกลางสมส่วนในทุกใบงาน
    """
    w = int(8.5 * dpi)
    h = int(11.0 * dpi)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    margin_x = int(w * 0.06)
    top_y = int(h * 0.04)

    # กำหนดขนาดหัวข้อ (20) และโจทย์ (18) พร้อมสเกลให้เด่นชัดและสมส่วนบนหน้ากระดาษ
    title_px = _pt_to_px(20, dpi=dpi, boost=1.75)
    problem_px = _pt_to_px(18, dpi=dpi, boost=1.75)
    sub_px = _pt_to_px(12, dpi=dpi, boost=1.45)

    title_str = str(pattern.get("worksheet_title") or "Math Practice Worksheet").strip()
    if is_answer_key:
        title_str = f"{title_str} — Answer Key"

    title_font = _load_font(font_path, title_px)
    sub_font = _load_font(font_path, sub_px)
    item_font = _load_font(font_path, problem_px)
    slot_font = _load_font(font_path, problem_px)

    # กรอบนอกของใบงาน
    draw.rounded_rectangle(
        [margin_x, top_y, w - margin_x, h - top_y],
        radius=24,
        outline=(95, 130, 115),
        width=4,
    )

    # หัวข้ออยู่ตรงกลางแนวนอนเสมอ และปรับขนาดอัตโนมัติหากยาวเกินขอบกรอบ
    tb = draw.textbbox((0, 0), title_str, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    max_title_w = (w - 2 * margin_x) - 80
    title_center_y = top_y + max(36, int(th * 0.75))
    _draw_centered_text(
        draw=draw,
        text=title_str,
        center_x=w / 2.0,
        center_y=title_center_y,
        font=title_font,
        fill=(25, 45, 35),
        max_width=max_title_w,
    )

    cursor_y = int(title_center_y + th / 2.0 + max(24, int(h * 0.015)))
    if not is_answer_key:
        draw.text(
            (margin_x + 32, cursor_y),
            "Name: ________________________      Date: ______________",
            fill=(55, 55, 55),
            font=sub_font,
        )
        cursor_y += sub_px + max(16, int(h * 0.008))

    inst_str = str(pattern.get("instructions") or "Complete each item carefully.").strip()
    draw.text((margin_x + 32, cursor_y), inst_str, fill=(40, 40, 40), font=sub_font)

    div_y = cursor_y + sub_px + max(18, int(h * 0.01))
    draw.line([margin_x + 20, div_y, w - margin_x - 20, div_y], fill=(175, 195, 185), width=3)

    # โซนโจทย์แต่ละข้อ จัดสมส่วนทั้งหน้า
    footer_zone_h = sub_px + max(36, int(h * 0.02))
    body_top = div_y + max(20, int(h * 0.012))
    body_bottom = h - top_y - footer_zone_h
    n_items = max(1, len(page_items))
    row_h = (body_bottom - body_top) / n_items

    for idx, it in enumerate(page_items):
        ry1 = int(body_top + idx * row_h + row_h * 0.07)
        ry2 = int(body_top + (idx + 1) * row_h - row_h * 0.07)
        draw.rounded_rectangle(
            [margin_x + 24, ry1, w - margin_x - 24, ry2],
            radius=16,
            outline=(140, 165, 155),
            fill=(248, 252, 250) if idx % 2 == 1 else (255, 255, 255),
            width=3,
        )

        q_label = f"{it.get('no', idx + 1)}."
        qb = draw.textbbox((0, 0), q_label, font=item_font)
        q_w = qb[2] - qb[0]
        _draw_centered_text(
            draw=draw,
            text=q_label,
            center_x=margin_x + 38 + q_w / 2.0,
            center_y=(ry1 + ry2) / 2.0,
            font=item_font,
            fill=(30, 30, 30),
        )

        slots = it.get("slot_answers") if is_answer_key else (it.get("slot_values") or [])
        if not slots:
            txt = str(it.get("answer") if is_answer_key else it.get("prompt", "")).strip()
            if txt:
                pb = draw.textbbox((0, 0), txt, font=slot_font)
                p_w = pb[2] - pb[0]
                _draw_centered_text(
                    draw=draw,
                    text=txt,
                    center_x=margin_x + 115 + p_w / 2.0,
                    center_y=(ry1 + ry2) / 2.0,
                    font=slot_font,
                    fill=(210, 35, 42) if is_answer_key else (25, 25, 25),
                    max_width=(w - 2 * margin_x) * 0.78,
                )
            continue

        slots_x1 = margin_x + int((w - 2 * margin_x) * 0.13)
        slots_x2 = w - margin_x - int((w - 2 * margin_x) * 0.035)
        step_x = (slots_x2 - slots_x1) / len(slots)
        box_w = max(84, int(step_x * 0.74))
        box_h = max(66, min(int((ry2 - ry1) * 0.68), 116))
        cy = (ry1 + ry2) / 2.0

        for s_i, val in enumerate(slots):
            cx = slots_x1 + s_i * step_x + step_x * 0.5
            bx1 = int(cx - box_w / 2.0)
            bx2 = int(cx + box_w / 2.0)
            by1 = int(cy - box_h / 2.0)
            by2 = int(cy + box_h / 2.0)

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
                _draw_centered_text(
                    draw=draw,
                    text=val_str,
                    center_x=cx,
                    center_y=cy,
                    font=slot_font,
                    fill=txt_col,
                    max_width=box_w * 0.85,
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
        max_width=(w - 2 * margin_x) - 60,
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
