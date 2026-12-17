import io
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types


# ---------------------------------------------------------
# 1. Helper: โหลดฟอนต์ให้รองรับทั้ง Linux / Streamlit Cloud / Windows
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


def _fit_text_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path: Optional[str] = None,
    min_size: int = 12,
    max_size: int = 72,
) -> ImageFont.FreeTypeFont:
    """คำนวณขนาดฟอนต์ที่ใหญ่ที่สุดที่ยังพอดีกับกล่องพิกัด"""
    target_w = max(10, int(box_w * 0.90))
    target_h = max(10, int(box_h * 0.85))
    for size in range(min(max_size, target_h), min_size - 1, -2):
        font = _load_font(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= target_w and th <= target_h:
            return font
    return _load_font(font_path, min_size)


def _norm_to_px(box_2d: List[int], img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """แปลงพิกัด [ymin, xmin, ymax, xmax] (0-1000) เป็นพิกัด pixel (x1, y1, x2, y2)"""
    ymin, xmin, ymax, xmax = box_2d
    x1 = max(0, int((xmin / 1000.0) * img_w))
    y1 = max(0, int((ymin / 1000.0) * img_h))
    x2 = min(img_w, int((xmax / 1000.0) * img_w))
    y2 = min(img_h, int((ymax / 1000.0) * img_h))
    return x1, y1, x2, y2


def _candidate_gemini_models(preferred_model: Optional[str] = None) -> List[str]:
    """สร้างรายชื่อโมเดลสำรองตามลำดับ เพื่อลดโอกาสเจอ ClientError จากชื่อโมเดล"""
    models: List[str] = []
    for m in [
        preferred_model,
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
    ]:
        if m and str(m).strip():
            cleaned = str(m).strip().removeprefix("models/")
            if "2.5" in cleaned:
                continue
            if cleaned not in models:
                models.append(cleaned)
    if not models:
        models.append("gemini-3.5-flash-lite")
    return models


# ---------------------------------------------------------
# 2. วิเคราะห์ภาพใบงานต้นฉบับด้วย Gemini Vision
# ---------------------------------------------------------
def analyze_worksheet_layout(
    image: Image.Image,
    api_key: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ส่งภาพใบงานต้นฉบับให้ Gemini Vision สกัดพิกัดของโจทย์แต่ละข้อ
    คืนค่าเป็น dict ที่มี summary และรายการ items พร้อม problem_box และ answer_box
    """
    if not api_key or not str(api_key).strip():
        raise ValueError("ไม่พบ Gemini API Key กรุณากรอก API Key ในแถบด้านซ้ายก่อนใช้งาน")

    client = genai.Client(api_key=str(api_key).strip())

    prompt = """
Analyze this printable worksheet image carefully.
Identify every individual math/language problem (equation, word problem, or fill-in-the-blank prompt) on the page that should be replaced with a new problem while keeping the decorations, borders, header, and layout intact.

Return STRICT JSON with this exact schema:
{
  "worksheet_type": "e.g., 2-digit addition, vertical subtraction, multiplication, missing number",
  "grade_level": "e.g., Kindergarten, Grade 1, Grade 2",
  "difficulty_notes": "brief description of number ranges and format, e.g., 10-99 without regrouping",
  "items": [
    {
      "id": 1,
      "original_prompt": "exact text/equation shown, e.g., 12 + 5 =",
      "original_answer": "correct answer as string, e.g., 17",
      "problem_box": [ymin, xmin, ymax, xmax],
      "answer_box": [ymin, xmin, ymax, xmax],
      "text_align": "center"
    }
  ]
}

Rules for boxes:
- Coordinates MUST be normalized integers from 0 to 1000: [ymin, xmin, ymax, xmax].
- `problem_box` must tightly cover ONLY the replaceable problem text/numbers (do NOT cover decorative borders, clipart, or problem numbers like '1)' if avoidable).
- `answer_box` must cover the blank space or box where the student writes the answer. If there is no separate blank box, place it immediately to the right of or below `problem_box`.
- Do NOT include the page title, Name/Date header, or instructions in `items`.
"""

    response = None
    last_error: Optional[Exception] = None
    for m_name in _candidate_gemini_models(model_name):
        try:
            response = client.models.generate_content(
                model=m_name,
                contents=[image.convert("RGB"), prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            if response is not None:
                break
        except Exception as e:
            last_error = e
            continue

    if response is None:
        raise RuntimeError(
            f"เรียก Gemini Vision ไม่สำเร็จ (ตรวจสอบ API Key, Quota หรือชื่อโมเดล): {last_error}"
        )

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
# 3. ลบโจทย์เก่าออกจากภาพ (Median Border Color Sampling)
# ---------------------------------------------------------
def erase_region(
    img_arr: np.ndarray,
    box_px: Tuple[int, int, int, int],
    pad: int = 2,
) -> None:
    """
    ลบข้อความ/ตัวเลขในกล่องพิกัดโดยใช้สีมัธยฐาน (median) ของขอบรอบๆ กล่อง
    วิธีนี้ไม่ทำให้สีพื้นหลังเพี้ยนแม้จะเป็นกระดาษสีครีมหรือสีพาสเทล
    """
    h, w = img_arr.shape[:2]
    x1, y1, x2, y2 = box_px
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return

    border_pixels = []
    if y1 > 2:
        border_pixels.append(img_arr[max(0, y1 - 3):y1, x1:x2].reshape(-1, 3))
    if y2 < h - 2:
        border_pixels.append(img_arr[y2:min(h, y2 + 3), x1:x2].reshape(-1, 3))
    if x1 > 2:
        border_pixels.append(img_arr[y1:y2, max(0, x1 - 3):x1].reshape(-1, 3))
    if x2 < w - 2:
        border_pixels.append(img_arr[y1:y2, x2:min(w, x2 + 3)].reshape(-1, 3))

    if border_pixels:
        sample = np.vstack(border_pixels)
        brightness = sample.mean(axis=1)
        bright_mask = brightness >= np.percentile(brightness, 60)
        fill_color = np.median(sample[bright_mask], axis=0).astype(np.uint8)
    else:
        fill_color = np.array([255, 255, 255], dtype=np.uint8)

    img_arr[y1:y2, x1:x2] = fill_color


def create_clean_template(
    original_image: Image.Image,
    layout_data: Dict[str, Any],
    pad: int = 2,
) -> Image.Image:
    """สร้างภาพแม่แบบที่ลบโจทย์เก่าออกหมดแล้ว เหลือแค่กรอบและตกแต่งเดิม"""
    rgb = original_image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.array(rgb, dtype=np.uint8)

    for item in layout_data.get("items", []):
        p_box = item.get("problem_box")
        if p_box and len(p_box) == 4:
            erase_region(arr, _norm_to_px(p_box, img_w, img_h), pad=pad)

    return Image.fromarray(arr)


# ---------------------------------------------------------
# 4. เจนชุดโจทย์ใหม่ด้วย Gemini ให้ตรงประเภทและไม่ซ้ำกัน
# ---------------------------------------------------------
def generate_cloned_problems(
    layout_data: Dict[str, Any],
    num_pages: int,
    api_key: str,
    custom_instruction: str = "",
    model_name: Optional[str] = None,
) -> List[List[Dict[str, str]]]:
    """
    คืนค่า list ของหน้า -> แต่ละหน้าเป็น list ของ {"prompt": ..., "answer": ...}
    """
    if not api_key or not str(api_key).strip():
        raise ValueError("ไม่พบ Gemini API Key กรุณากรอก API Key ในแถบด้านซ้ายก่อนใช้งาน")

    items = layout_data.get("items", [])
    per_page = len(items)
    if per_page == 0:
        return []

    sample_prompts = [it.get("original_prompt", "") for it in items[:5]]
    worksheet_type = layout_data.get("worksheet_type", "worksheet problem")
    difficulty = layout_data.get("difficulty_notes", "")

    client = genai.Client(api_key=str(api_key).strip())
    prompt = f"""
Generate {num_pages} NEW unique worksheet pages matching this exact style:
- Type: {worksheet_type}
- Difficulty / Number range: {difficulty}
- Example problems from original worksheet: {sample_prompts}
- Problems per page: {per_page}
- Total problems needed: {num_pages * per_page}
{f"- Extra teacher instruction: {custom_instruction}" if custom_instruction else ""}

Rules:
1. Match the EXACT formatting style (e.g., if examples are "12 + 5 =", keep it as "A + B =").
2. Ensure NO duplicate problems within the same page, and maximize variety across all pages.
3. Double-check every single answer so it is 100% mathematically/factually correct.
4. Return STRICT JSON:
{{
  "pages": [
    [
      {{"prompt": "14 + 3 =", "answer": "17"}}
    ]
  ]
}}
"""

    response = None
    last_error: Optional[Exception] = None
    for m_name in _candidate_gemini_models(model_name):
        try:
            response = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.7,
                ),
            )
            if response is not None:
                break
        except Exception as e:
            last_error = e
            continue

    if response is None:
        raise RuntimeError(
            f"เรียก Gemini เจนโจทย์ใหม่ไม่สำเร็จ (ตรวจสอบ API Key, Quota หรือชื่อโมเดล): {last_error}"
        )

    raw_text = response.text or "{}"
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        data = json.loads(match.group(0)) if match else {"pages": []}

    pages = data.get("pages", [])
    normalized_pages = []
    for p_idx in range(num_pages):
        src_page = pages[p_idx] if p_idx < len(pages) else (pages[-1] if pages else [])
        page_items = []
        for i in range(per_page):
            if i < len(src_page):
                page_items.append({
                    "prompt": str(src_page[i].get("prompt", "")),
                    "answer": str(src_page[i].get("answer", "")),
                })
            else:
                page_items.append({"prompt": "", "answer": ""})
        normalized_pages.append(page_items)

    return normalized_pages


# ---------------------------------------------------------
# 5. วาดโจทย์ใหม่ลงพิกัดเดิม + สร้างหน้าเฉลย (Answer Key)
# ---------------------------------------------------------
def render_cloned_page(
    clean_template: Image.Image,
    layout_data: Dict[str, Any],
    page_problems: List[Dict[str, str]],
    is_answer_key: bool = False,
    font_path: Optional[str] = None,
    text_color: Tuple[int, int, int] = (20, 20, 20),
    answer_color: Tuple[int, int, int] = (210, 35, 42),
    page_label: Optional[str] = None,
) -> Image.Image:
    """วาดโจทย์ใหม่ทับลงบน clean_template ตามพิกัด problem_box และ answer_box"""
    img = clean_template.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    items = layout_data.get("items", [])

    for idx, item in enumerate(items):
        if idx >= len(page_problems):
            break
        prob = page_problems[idx]
        p_text = prob.get("prompt", "").strip()
        a_text = prob.get("answer", "").strip()

        p_box = item.get("problem_box")
        if p_box and len(p_box) == 4 and p_text:
            x1, y1, x2, y2 = _norm_to_px(p_box, img_w, img_h)
            bw, bh = x2 - x1, y2 - y1
            font = _fit_text_font(draw, p_text, bw, bh, font_path=font_path)
            bbox = draw.textbbox((0, 0), p_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = x1 + (bw - tw) // 2 - bbox[0]
            ty = y1 + (bh - th) // 2 - bbox[1]
            draw.text((tx, ty), p_text, fill=text_color, font=font)

        if is_answer_key and a_text:
            a_box = item.get("answer_box")
            if a_box and len(a_box) == 4:
                ax1, ay1, ax2, ay2 = _norm_to_px(a_box, img_w, img_h)
                abw, abh = ax2 - ax1, ay2 - ay1
                afont = _fit_text_font(draw, a_text, abw, abh, font_path=font_path)
                abbox = draw.textbbox((0, 0), a_text, font=afont)
                atw, ath = abbox[2] - abbox[0], abbox[3] - abbox[1]
                atx = ax1 + (abw - atw) // 2 - abbox[0]
                aty = ay1 + (abh - ath) // 2 - abbox[1]
                draw.text((atx, aty), a_text, fill=answer_color, font=afont)

    if page_label:
        badge_font = _load_font(font_path, max(16, int(img_h * 0.018)))
        draw.text(
            (int(img_w * 0.03), int(img_h * 0.015)),
            page_label,
            fill=answer_color if is_answer_key else (100, 100, 100),
            font=badge_font,
        )

    return img


# ---------------------------------------------------------
# 6. Export เป็น PDF ขนาด US Letter (8.5" x 11")
# ---------------------------------------------------------
def export_cloned_pdf(
    pages: List[Image.Image],
    dpi: int = 200,
) -> bytes:
    """แปลงรายการภาพ PIL เป็นไฟล์ PDF (bytes) ขนาด US Letter (8.5 x 11 นิ้ว)"""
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
