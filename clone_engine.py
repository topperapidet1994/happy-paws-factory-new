"""Engine for cloning worksheet layouts, generating creative packets, and rendering PDFs."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import random
import re
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None


@dataclass
class CloneElement:
    """Single editable element on a cloned worksheet page using 0..1000 coordinates."""

    el_type: str = "text"  # "box", "answer_box", "line", "text", "number", "image", "image_group"
    x: float = 50.0
    y: float = 50.0
    w: float = 120.0
    h: float = 40.0
    text: str = ""
    num_val: int | None = None
    count: int = 1
    font_size: float = 12.0
    bold: bool = False
    align: str = "center"  # "left", "center", "right"
    font_name: str = ""
    stroke_hex: str = "#0F172A"
    fill_hex: str = ""
    dashed: bool = False
    src: tuple[str, str | None] = ("bear", None)
    crop_bytes: bytes | None = None


@dataclass
class ClonedPageTemplate:
    """Editable page template extracted from an uploaded worksheet image."""

    width_px: int = 800
    height_px: int = 1000
    title: str = "Cloned Worksheet"
    border_stroke_hex: str = "#0F172A"
    elements: list[CloneElement] = field(default_factory=list)
    analysis_source: str = "Local Grid Fallback"
    diagnostic_msg: str = ""


POPULAR_WORKSHEET_FONTS: dict[str, list[str]] = {
    "Fredoka (ยอดฮิตใบงานเด็ก กลมน่ารัก)": [
        "https://github.com/google/fonts/raw/main/ofl/fredoka/Fredoka%5Bwdth%2Cwght%5D.ttf",
        "https://github.com/google/fonts/raw/main/ofl/fredoka/static/Fredoka-Regular.ttf",
    ],
    "Nunito (ยอดฮิตอ่านง่าย สบายตา)": [
        "https://github.com/google/fonts/raw/main/ofl/nunito/Nunito%5Bwght%5D.ttf",
        "https://github.com/google/fonts/raw/main/ofl/nunito/static/Nunito-Regular.ttf",
    ],
    "Baloo 2 (หัวข้อใบงานน่ารัก เด่นชัด)": [
        "https://github.com/google/fonts/raw/main/ofl/baloo2/Baloo2%5Bwght%5D.ttf",
        "https://github.com/google/fonts/raw/main/ofl/baloo2/static/Baloo2-Regular.ttf",
    ],
    "Comic Neue (สไตล์ลายเส้นการ์ตูน/ใบงาน)": [
        "https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-Regular.ttf",
    ],
    "Patrick Hand (สไตล์เขียนด้วยมือ/โจทย์เด็ก)": [
        "https://github.com/google/fonts/raw/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    ],
    "Quicksand (ทรงกลมโมเดิร์น ใช้บ่อย)": [
        "https://github.com/google/fonts/raw/main/ofl/quicksand/Quicksand%5Bwght%5D.ttf",
        "https://github.com/google/fonts/raw/main/ofl/quicksand/static/Quicksand-Regular.ttf",
    ],
    "Noto Sans Thai (ภาษาไทยอ่านง่าย มาตรฐาน)": [
        "https://github.com/google/fonts/raw/main/ofl/notosansthai/NotoSansThai%5Bwdth%2Cwght%5D.ttf",
        "https://github.com/google/fonts/raw/main/ofl/notosansthai/static/NotoSansThai-Regular.ttf",
    ],
    "Sarabun (ภาษาไทยสุภาพ ใบงาน/แบบฝึกหัด)": [
        "https://github.com/google/fonts/raw/main/ofl/sarabun/Sarabun-Regular.ttf",
    ],
}


def ensure_popular_font(font_label: str) -> Path | None:
    """Download and cache a popular worksheet TTF font if available."""
    urls = POPULAR_WORKSHEET_FONTS.get(font_label)
    if not urls:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "happy_paws_popular_fonts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_slug = re.sub(r"[^A-Za-z0-9_-]", "_", font_label.split("(")[0].strip())
    target_path = cache_dir / f"{safe_slug}.ttf"
    if target_path.exists() and target_path.stat().st_size > 4096:
        return target_path

    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "HappyPawsFontFetcher/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = resp.read()
                if data and len(data) > 4096:
                    target_path.write_bytes(data)
                    return target_path
        except Exception:
            continue
    return None


def _clamp(val: float, low: float = 0.0, high: float = 1000.0) -> float:
    """Clamp numeric value safely into [low, high]."""
    try:
        num = float(val)
    except Exception:
        num = low
    if num != num:
        return low
    return max(low, min(high, num))


def _boxes_overlap(
    a: CloneElement,
    b: CloneElement,
    pad: float = 6.0,
) -> bool:
    """Return True if two elements overlap with an optional spacing margin."""
    ax0, ay0, ax1, ay1 = a.x - pad, a.y - pad, a.x + a.w + pad, a.y + a.h + pad
    bx0, by0, bx1, by1 = b.x, b.y, b.x + b.w, b.y + b.h
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def enforce_non_overlapping_layout(
    elements: list[CloneElement],
    margin: float = 24.0,
    gap: float = 8.0,
) -> list[CloneElement]:
    """Arrange elements cleanly inside page bounds (0..1000) so non-container items do not overlap."""
    if not elements:
        return []

    out = [copy.deepcopy(el) for el in elements]
    max_x = 1000.0 - margin
    max_y = 1000.0 - margin

    for el in out:
        el.w = _clamp(el.w, 16.0, max_x - margin)
        el.h = _clamp(el.h, 14.0, max_y - margin)
        el.x = _clamp(el.x, margin, max_x - el.w)
        el.y = _clamp(el.y, margin, max_y - el.h)

    placed_non_boxes: list[CloneElement] = []
    ordered_indices = sorted(
        range(len(out)),
        key=lambda i: (round(out[i].y / 28.0), out[i].x, out[i].y),
    )

    for idx in ordered_indices:
        el = out[idx]
        if el.el_type == "box":
            continue

        guard = 0
        while guard < 120:
            guard += 1
            collided = False
            for prev in placed_non_boxes:
                if _boxes_overlap(el, prev, pad=gap):
                    collided = True
                    cand_y = prev.y + prev.h + gap
                    if cand_y + el.h <= max_y:
                        el.y = cand_y
                    else:
                        el.y = margin
                        el.x = min(max_x - el.w, prev.x + prev.w + gap)
                    el.x = _clamp(el.x, margin, max_x - el.w)
                    el.y = _clamp(el.y, margin, max_y - el.h)
                    break
            if not collided:
                break

        placed_non_boxes.append(el)

    for el in out:
        if el.el_type != "box":
            continue
        bx0, by0 = el.x, el.y
        bx1, by1 = el.x + el.w, el.y + el.h
        for child in placed_non_boxes:
            cx, cy = child.x + child.w * 0.5, child.y + child.h * 0.5
            if (bx0 - 25.0) <= cx <= (bx1 + 25.0) and (by0 - 25.0) <= cy <= (by1 + 25.0):
                bx1 = max(bx1, min(max_x, child.x + child.w + 10.0))
                by1 = max(by1, min(max_y, child.y + child.h + 10.0))
        el.w = max(el.w, bx1 - bx0)
        el.h = max(el.h, by1 - by0)

    return out


def _hex_to_rl_color(hex_str: str | None, fallback: colors.Color = colors.HexColor("#0F172A")) -> colors.Color:
    """Convert a hex color string to a ReportLab Color safely."""
    if not hex_str:
        return fallback
    s = str(hex_str).strip()
    if not s.startswith("#"):
        s = "#" + s
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", s):
        try:
            return colors.HexColor(s)
        except Exception:
            return fallback
    return fallback


def _parse_json_loose(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse JSON object from LLM text even if wrapped in markdown fences."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _call_gemini_text_or_vision(
    prompt: str,
    api_key: str,
    preferred_model: str = "auto",
    image_bytes: bytes | None = None,
    mime_type: str = "image/png",
) -> tuple[str | None, str]:
    """Call Gemini with optional image and return raw text response and status message."""
    if not api_key or not api_key.strip():
        return None, "ยังไม่ได้ใส่ GEMINI_API_KEY"

    candidate_models = (
        ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-4-hydrogen"]
        if not preferred_model or preferred_model == "auto"
        else [preferred_model, "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
    )
    seen_models: list[str] = []
    for m_id in candidate_models:
        if m_id and m_id not in seen_models:
            seen_models.append(m_id)

    errors: list[str] = []
    key_clean = api_key.strip()

    for model_id in seen_models:
        if genai is not None and genai_types is not None:
            try:
                client = genai.Client(api_key=key_clean)
                contents: list[Any] = []
                if image_bytes:
                    contents.append(genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type or "image/png"))
                contents.append(prompt)
                resp = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=genai_types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                raw_txt = getattr(resp, "text", "") or ""
                if raw_txt.strip():
                    return raw_txt, f"OK ({model_id})"
                errors.append(f"{model_id}: empty response")
            except Exception as exc:
                errors.append(f"{model_id}: {str(exc)[:100]}")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={key_clean}"
        parts_payload: list[dict[str, Any]] = []
        if image_bytes:
            parts_payload.append(
                {
                    "inline_data": {
                        "mime_type": mime_type or "image/png",
                        "data": base64.b64encode(image_bytes).decode("utf-8"),
                    }
                }
            )
        parts_payload.append({"text": prompt})
        payload = {
            "contents": [{"parts": parts_payload}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
            cands = res_json.get("candidates") or []
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                if txt.strip():
                    return txt, f"OK ({model_id})"
            errors.append(f"{model_id}: empty candidates")
        except urllib.error.HTTPError as http_err:
            body_err = ""
            try:
                body_err = http_err.read().decode("utf-8", errors="ignore")[:100]
            except Exception:
                pass
            errors.append(f"{model_id} HTTP {http_err.code}: {body_err or http_err.reason}")
        except Exception as exc:
            errors.append(f"{model_id}: {str(exc)[:100]}")

    return None, " | ".join(errors[-3:]) if errors else "Gemini unavailable"


def _extract_gemini_layout(
    image_bytes: bytes,
    mime_type: str,
    api_key: str,
    preferred_model: str = "auto",
) -> tuple[dict[str, Any] | None, str]:
    """Query Gemini Vision to extract editable layout elements with 0..1000 coordinates."""
    prompt = """Extract the worksheet layout into JSON with normalized coordinates (0..1000, top-left=(0,0), bottom-right=(1000,1000)).
Return ONLY valid JSON:
{
  "title": "string",
  "border_stroke_hex": "#0F172A",
  "elements": [
    {
      "el_type": "box|answer_box|line|text|number|image|image_group",
      "x": 0..1000,
      "y": 0..1000,
      "w": 0..1000,
      "h": 0..1000,
      "text": "string",
      "num_val": null,
      "count": 1,
      "font_size": 12.0,
      "bold": false,
      "align": "left|center|right",
      "stroke_hex": "#0F172A",
      "fill_hex": "",
      "dashed": false
    }
  ]
}
Include header labels, outer grid/boxes, math equations/numbers, answer boxes, and any illustrations in back-to-front order."""

    raw_txt, status_msg = _call_gemini_text_or_vision(
        prompt=prompt,
        api_key=api_key,
        preferred_model=preferred_model,
        image_bytes=image_bytes,
        mime_type=mime_type,
    )
    if not raw_txt:
        return None, status_msg
    parsed = _parse_json_loose(raw_txt)
    if isinstance(parsed, dict) and parsed.get("elements"):
        return parsed, status_msg
    return None, f"{status_msg} (JSON parse failed)"


def _build_local_fallback_template(iw: int, ih: int) -> ClonedPageTemplate:
    """Build a clean local grid template when Gemini is unavailable."""
    elements: list[CloneElement] = [
        CloneElement(
            el_type="text",
            x=60.0,
            y=38.0,
            w=880.0,
            h=38.0,
            text="Math Practice Worksheet",
            font_size=18.0,
            bold=True,
            align="center",
            stroke_hex="#0F172A",
            fill_hex="#EFF6FF",
        )
    ]
    cols = 2
    rows = 4
    margin_x = 60.0
    gap_x = 30.0
    start_y = 95.0
    gap_y = 24.0
    box_w = (1000.0 - 2 * margin_x - (cols - 1) * gap_x) / cols
    box_h = (940.0 - start_y - (rows - 1) * gap_y) / rows

    q_num = 1
    for r in range(rows):
        for c in range(cols):
            bx = margin_x + c * (box_w + gap_x)
            by = start_y + r * (box_h + gap_y)
            elements.append(
                CloneElement(
                    el_type="box",
                    x=bx,
                    y=by,
                    w=box_w,
                    h=box_h,
                    stroke_hex="#334155",
                    fill_hex="#FFFFFF",
                )
            )
            elements.append(
                CloneElement(
                    el_type="text",
                    x=bx + 12.0,
                    y=by + 8.0,
                    w=45.0,
                    h=24.0,
                    text=str(q_num),
                    font_size=11.0,
                    bold=True,
                    align="left",
                    stroke_hex="#475569",
                )
            )
            elements.append(
                CloneElement(
                    el_type="image_group",
                    x=bx + 24.0,
                    y=by + 34.0,
                    w=box_w - 48.0,
                    h=box_h * 0.52,
                    count=min(8, q_num + 1),
                    src=("bear", None),
                )
            )
            elements.append(
                CloneElement(
                    el_type="answer_box",
                    x=bx + box_w * 0.36,
                    y=by + box_h - 46.0,
                    w=box_w * 0.28,
                    h=34.0,
                    text="",
                    stroke_hex="#475569",
                    fill_hex="#F8FAFC",
                    dashed=True,
                )
            )
            q_num += 1

    return ClonedPageTemplate(
        width_px=iw,
        height_px=ih,
        title="Math Practice Worksheet",
        border_stroke_hex="#0F172A",
        elements=elements,
        analysis_source="Local Grid Fallback",
        diagnostic_msg="",
    )


def clone_worksheet_exact(
    image_bytes: bytes,
    mime_type: str = "image/png",
    gemini_api_key: str = "",
    preferred_model: str = "auto",
) -> ClonedPageTemplate:
    """Clone an uploaded worksheet image into editable CloneElement objects."""
    try:
        pil_im = Image.open(io.BytesIO(image_bytes))
        iw, ih = pil_im.size
    except Exception:
        iw, ih = 800, 1000

    parsed, diag_msg = _extract_gemini_layout(
        image_bytes=image_bytes,
        mime_type=mime_type,
        api_key=gemini_api_key,
        preferred_model=preferred_model,
    )
    if not parsed or not isinstance(parsed.get("elements"), list):
        fb = _build_local_fallback_template(iw, ih)
        fb.diagnostic_msg = diag_msg
        return fb

    valid_types = {"box", "answer_box", "line", "text", "number", "image", "image_group"}
    elements: list[CloneElement] = []
    for raw_el in parsed["elements"]:
        if not isinstance(raw_el, dict):
            continue
        el_type = str(raw_el.get("el_type", "text")).strip().lower()
        if el_type not in valid_types:
            el_type = "text"

        x = _clamp(raw_el.get("x", 50.0), 0.0, 990.0)
        y = _clamp(raw_el.get("y", 50.0), 0.0, 990.0)
        w = _clamp(raw_el.get("w", 120.0), 5.0, 1000.0 - x)
        h = _clamp(raw_el.get("h", 36.0), 5.0, 1000.0 - y)

        num_raw = raw_el.get("num_val")
        num_val: int | None = None
        if isinstance(num_raw, (int, float)) and not isinstance(num_raw, bool):
            num_val = int(num_raw)

        cnt_raw = raw_el.get("count", 1)
        try:
            count = max(1, min(30, int(cnt_raw)))
        except Exception:
            count = 1

        try:
            fsize = max(7.0, min(48.0, float(raw_el.get("font_size", 12.0))))
        except Exception:
            fsize = 12.0

        align_val = str(raw_el.get("align", "center")).strip().lower()
        if align_val not in ("left", "center", "right"):
            align_val = "center"

        elements.append(
            CloneElement(
                el_type=el_type,
                x=x,
                y=y,
                w=w,
                h=h,
                text=str(raw_el.get("text", "") or ""),
                num_val=num_val,
                count=count,
                font_size=fsize,
                bold=bool(raw_el.get("bold", False)),
                align=align_val,
                stroke_hex=str(raw_el.get("stroke_hex", "#0F172A") or "#0F172A"),
                fill_hex=str(raw_el.get("fill_hex", "") or ""),
                dashed=bool(raw_el.get("dashed", False)),
                src=("bear", None),
            )
        )

    if not elements:
        fb = _build_local_fallback_template(iw, ih)
        fb.diagnostic_msg = diag_msg
        return fb

    elements = enforce_non_overlapping_layout(elements)

    return ClonedPageTemplate(
        width_px=iw,
        height_px=ih,
        title=str(parsed.get("title", "Cloned Worksheet") or "Cloned Worksheet"),
        border_stroke_hex=str(parsed.get("border_stroke_hex", "#0F172A") or "#0F172A"),
        elements=elements,
        analysis_source=f"Gemini Vision ({diag_msg})",
        diagnostic_msg=diag_msg,
    )


def template_to_editable_code(page: ClonedPageTemplate) -> str:
    """Serialize a ClonedPageTemplate into clean editable JSON text."""
    payload = {
        "title": page.title,
        "border_stroke_hex": page.border_stroke_hex,
        "elements": [
            {
                "el_type": el.el_type,
                "x": round(float(el.x), 1),
                "y": round(float(el.y), 1),
                "w": round(float(el.w), 1),
                "h": round(float(el.h), 1),
                "text": el.text,
                "num_val": el.num_val,
                "count": int(el.count),
                "font_size": round(float(el.font_size), 1),
                "bold": bool(el.bold),
                "align": el.align,
                "stroke_hex": el.stroke_hex,
                "fill_hex": el.fill_hex,
                "dashed": bool(el.dashed),
                "image_name": el.src[0] if el.src else "bear",
            }
            for el in page.elements
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def apply_editable_code_to_template(
    base_page: ClonedPageTemplate,
    code_text: str,
    image_lookup: dict[str, tuple[str, str | None]] | None = None,
) -> tuple[ClonedPageTemplate, str]:
    """Parse user-edited JSON code and return an updated ClonedPageTemplate plus status message."""
    parsed = _parse_json_loose(code_text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("elements"), list):
        return copy.deepcopy(base_page), "ไม่สามารถอ่านโค้ด JSON ได้ กรุณาตรวจสอบรูปแบบวงเล็บและเครื่องหมายจุลภาค"

    lookup = image_lookup or {}
    valid_types = {"box", "answer_box", "line", "text", "number", "image", "image_group"}
    new_elements: list[CloneElement] = []

    for raw in parsed["elements"]:
        if not isinstance(raw, dict):
            continue
        el_type = str(raw.get("el_type", "text")).strip().lower()
        if el_type not in valid_types:
            el_type = "text"

        x = _clamp(raw.get("x", 50.0), 0.0, 990.0)
        y = _clamp(raw.get("y", 50.0), 0.0, 990.0)
        w = _clamp(raw.get("w", 100.0), 5.0, 1000.0 - x)
        h = _clamp(raw.get("h", 36.0), 5.0, 1000.0 - y)

        num_raw = raw.get("num_val")
        num_val = int(num_raw) if isinstance(num_raw, (int, float)) and not isinstance(num_raw, bool) else None

        try:
            count = max(1, min(30, int(raw.get("count", 1))))
        except Exception:
            count = 1

        try:
            fsize = max(7.0, min(48.0, float(raw.get("font_size", 12.0))))
        except Exception:
            fsize = 12.0

        align = str(raw.get("align", "center")).strip().lower()
        if align not in ("left", "center", "right"):
            align = "center"

        img_name = str(raw.get("image_name", "bear") or "bear").strip()
        src_tuple = lookup.get(img_name, (img_name, None))

        new_elements.append(
            CloneElement(
                el_type=el_type,
                x=x,
                y=y,
                w=w,
                h=h,
                text=str(raw.get("text", "") or ""),
                num_val=num_val,
                count=count,
                font_size=fsize,
                bold=bool(raw.get("bold", False)),
                align=align,
                stroke_hex=str(raw.get("stroke_hex", "#0F172A") or "#0F172A"),
                fill_hex=str(raw.get("fill_hex", "") or ""),
                dashed=bool(raw.get("dashed", False)),
                src=src_tuple,
            )
        )

    updated = ClonedPageTemplate(
        width_px=base_page.width_px,
        height_px=base_page.height_px,
        title=str(parsed.get("title", base_page.title) or base_page.title),
        border_stroke_hex=str(parsed.get("border_stroke_hex", base_page.border_stroke_hex) or base_page.border_stroke_hex),
        elements=enforce_non_overlapping_layout(new_elements),
        analysis_source=base_page.analysis_source,
        diagnostic_msg=base_page.diagnostic_msg,
    )
    return updated, f"อัปเดตโครงสร้างและจัดวางไม่ให้ทับกันเรียบร้อย ({len(updated.elements)} ชิ้นส่วน)"


def edit_worksheet_with_gemini_prompt(
    page: ClonedPageTemplate,
    instruction_prompt: str,
    api_key: str,
    preferred_model: str = "auto",
    available_image_names: list[str] | None = None,
) -> tuple[ClonedPageTemplate, str]:
    """Use Gemini to edit an existing worksheet template based on natural-language instructions."""
    if not instruction_prompt or not instruction_prompt.strip():
        return copy.deepcopy(page), "กรุณาพิมพ์คำสั่งที่ต้องการให้ Gemini แก้ไข"

    current_code = template_to_editable_code(page)
    img_hint = ", ".join((available_image_names or [])[:40]) or "bear, cat, dog, bunny, frog"
    prompt = f"""You are a worksheet layout editor. Update the worksheet JSON according to the user's request.
Keep coordinates within 0..1000. Preserve valid structure and return ONLY valid JSON with keys "title", "border_stroke_hex", and "elements".
Available image_name values: {img_hint}

User instruction:
{instruction_prompt.strip()}

Current worksheet JSON:
{current_code}"""

    raw_txt, status_msg = _call_gemini_text_or_vision(
        prompt=prompt,
        api_key=api_key,
        preferred_model=preferred_model,
    )
    if not raw_txt:
        return copy.deepcopy(page), f"Gemini ไม่ตอบสนอง: {status_msg}"

    lookup: dict[str, tuple[str, str | None]] = {
        name: (name, None) for name in (available_image_names or ["bear", "cat", "dog"])
    }
    for el in page.elements:
        if el.src and el.src[0]:
            lookup[el.src[0]] = el.src

    updated_tpl, apply_msg = apply_editable_code_to_template(page, raw_txt, lookup)
    if len(updated_tpl.elements) == 0 and len(page.elements) > 0:
        return copy.deepcopy(page), "Gemini ส่งรายการ elements ว่างกลับมา จึงคงโครงสร้างเดิมไว้"
    return updated_tpl, f"Gemini แก้ไขเรียบร้อย ({status_msg}) • {apply_msg}"


def generate_and_verify_standard_packets_with_gemini(
    grade_level: str,
    subject: str,
    difficulty: str,
    topic_labels: list[str],
    total_pages: int,
    seed: int,
    api_key: str,
    preferred_model: str = "auto",
    available_image_names: list[str] | None = None,
) -> tuple[list[dict[str, Any]] | None, str]:
    """Use Gemini to design, generate, and self-verify varied worksheet pages for Standard Factory."""
    if not api_key or not api_key.strip():
        return None, "ยังไม่ได้ใส่ GEMINI_API_KEY จึงใช้ตัวสร้างโจทย์มาตรฐานในเครื่อง"

    page_cap = max(1, min(25, int(total_pages)))
    img_hint = ", ".join((available_image_names or [])[:30]) or "bear, cat, dog, bunny, frog, fox"
    topics_str = ", ".join(topic_labels) if topic_labels else "Counting and Addition"

    prompt = f"""You are an elementary curriculum designer and math fact-checker.
Create {page_cap} varied, creative worksheet pages for:
- Grade Level: {grade_level}
- Subject: {subject}
- Difficulty: {difficulty}
- Topics: {topics_str}
- Seed: {seed}
- Available image names: {img_hint}

CRITICAL RULES:
1. Content, numbers, and wording MUST strictly match the grade level ({grade_level}), difficulty ({difficulty}), and selected topics ({topics_str}).
2. Even if only ONE topic is selected, vary the presentation style and activity format across pages (e.g., visual counting groups, fill-in-the-missing-number, word/picture clues, true/false check, compare & match, number bonds, step-by-step challenge).
3. Double-check every math fact and answer so there are ZERO arithmetic errors.
4. Return ONLY valid JSON in this exact format:
{{
  "summary": "short Thai note describing design & verification",
  "pages": [
    {{
      "page_num": 1,
      "title": "Creative Worksheet Title",
      "subtitle": "Grade & Topic tag",
      "instruction": "Clear kid-friendly direction",
      "format_kind": "varied_activity_style",
      "items": [
        {{
          "q_num": 1,
          "prompt": "question text or equation",
          "answer": "verified correct answer",
          "count": 3,
          "num_a": 3,
          "num_b": 2,
          "image_name": "bear"
        }}
      ]
    }}
  ]
}}"""

    raw_txt, status_msg = _call_gemini_text_or_vision(
        prompt=prompt,
        api_key=api_key,
        preferred_model=preferred_model,
    )
    if not raw_txt:
        return None, f"Gemini ไม่ตอบสนอง ({status_msg})"

    parsed = _parse_json_loose(raw_txt)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("pages"), list) or not parsed["pages"]:
        return None, f"Gemini ส่งรูปแบบข้อมูลไม่สมบูรณ์ ({status_msg})"

    cleaned_pages: list[dict[str, Any]] = []
    for idx, raw_pg in enumerate(parsed["pages"][:page_cap]):
        if not isinstance(raw_pg, dict):
            continue
        raw_items = raw_pg.get("items") if isinstance(raw_pg.get("items"), list) else []
        norm_items: list[dict[str, Any]] = []
        for i_idx, it in enumerate(raw_items[:12]):
            if not isinstance(it, dict):
                continue
            try:
                cnt_v = max(1, min(15, int(it.get("count", 2))))
            except Exception:
                cnt_v = 2
            try:
                na_v = int(it.get("num_a", cnt_v))
            except Exception:
                na_v = cnt_v
            try:
                nb_v = int(it.get("num_b", 1))
            except Exception:
                nb_v = 1
            norm_items.append(
                {
                    "q_num": i_idx + 1,
                    "prompt": str(it.get("prompt", f"Question {i_idx + 1}") or f"Question {i_idx + 1}"),
                    "answer": str(it.get("answer", "") or ""),
                    "count": cnt_v,
                    "num_a": na_v,
                    "num_b": nb_v,
                    "image_name": str(it.get("image_name", "bear") or "bear").strip(),
                }
            )
        if not norm_items:
            continue
        cleaned_pages.append(
            {
                "page_num": idx + 1,
                "title": str(raw_pg.get("title", f"{topics_str} — Activity {idx + 1}") or f"Activity {idx + 1}"),
                "subtitle": str(raw_pg.get("subtitle", f"{grade_level} • {difficulty}") or f"{grade_level} • {difficulty}"),
                "instruction": str(raw_pg.get("instruction", "Solve each problem carefully and check your work.") or "Solve each problem carefully."),
                "format_kind": str(raw_pg.get("format_kind", f"creative_style_{idx + 1}") or f"creative_style_{idx + 1}"),
                "items": norm_items,
            }
        )

    if not cleaned_pages:
        return None, f"ไม่พบรายการโจทย์ที่ใช้งานได้จาก Gemini ({status_msg})"

    note = str(parsed.get("summary", "") or "Gemini ออกแบบและตรวจทานโจทย์แล้ว")
    return cleaned_pages, f"Gemini ออกแบบและตรวจทานแล้ว ({status_msg}): {note}"


def edit_cloned_element(
    page: ClonedPageTemplate,
    element_index: int,
    new_el_type: str | None = None,
    new_text: str | None = None,
    new_num_val: int | None = None,
    new_count: int | None = None,
    new_font_size: float | None = None,
    new_x: float | None = None,
    new_y: float | None = None,
    new_w: float | None = None,
    new_h: float | None = None,
    new_src: tuple[str, str | None] | None = None,
) -> ClonedPageTemplate:
    """Return a copy of page with one element edited safely."""
    updated = copy.deepcopy(page)
    if element_index < 0 or element_index >= len(updated.elements):
        return updated

    el = updated.elements[element_index]
    if new_el_type is not None:
        el.el_type = str(new_el_type)
    if new_text is not None:
        el.text = str(new_text)
    if new_num_val is not None:
        el.num_val = int(new_num_val)
    if new_count is not None:
        el.count = max(1, min(30, int(new_count)))
    if new_font_size is not None:
        el.font_size = max(7.0, min(48.0, float(new_font_size)))
    if new_x is not None:
        el.x = _clamp(new_x, 0.0, 990.0)
    if new_y is not None:
        el.y = _clamp(new_y, 0.0, 990.0)
    if new_w is not None:
        el.w = _clamp(new_w, 5.0, 1000.0 - el.x)
    if new_h is not None:
        el.h = _clamp(new_h, 5.0, 1000.0 - el.y)
    if new_src is not None:
        el.src = new_src
        el.crop_bytes = None
    updated.elements = enforce_non_overlapping_layout(updated.elements)
    return updated


def render_overlay_guide_png(
    orig_bytes: bytes,
    page: ClonedPageTemplate,
    selected_idx: int = 0,
) -> bytes:
    """Draw element bounding boxes and indices (0..1000) over the original worksheet image."""
    try:
        im = Image.open(io.BytesIO(orig_bytes)).convert("RGB")
    except Exception:
        im = Image.new("RGB", (800, 1000), "white")

    max_side = 900
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    cw, ch = im.size
    draw = ImageDraw.Draw(im)

    for idx, el in enumerate(page.elements):
        x0 = int((el.x / 1000.0) * cw)
        y0 = int((el.y / 1000.0) * ch)
        x1 = int(((el.x + el.w) / 1000.0) * cw)
        y1 = int(((el.y + el.h) / 1000.0) * ch)
        is_sel = idx == selected_idx
        outline_col = "#DC2626" if is_sel else "#2563EB"
        width_px = 3 if is_sel else 1
        draw.rectangle([x0, y0, x1, y1], outline=outline_col, width=width_px)

        tag = f"#{idx + 1}"
        tx0 = max(0, x0)
        ty0 = max(0, y0 - 14)
        draw.rectangle([tx0, ty0, tx0 + 28, ty0 + 14], fill=outline_col)
        draw.text((tx0 + 3, ty0 + 1), tag, fill="#FFFFFF")

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def mutate_cloned_pages(
    base_tpl: ClonedPageTemplate,
    categories_map: dict[str, list[Path]],
    selected_categories: list[str],
    total_pages: int = 1,
    seed: int = 2026,
    swap_images: bool = True,
    swap_numbers: bool = True,
    swap_colors: bool = False,
) -> list[ClonedPageTemplate]:
    """Generate 1..100 cloned pages by mutating numbers, images, and/or border colors."""
    total_pages = max(1, min(100, int(total_pages)))
    pool: list[tuple[str, str | None]] = []
    for cat in selected_categories or list(categories_map.keys()):
        for p in categories_map.get(cat, []):
            pool.append((p.stem, str(p)))
    if not pool:
        pool = [("bear", None), ("cat", None), ("dog", None), ("bunny", None)]

    palette = ["#0F172A", "#1D4ED8", "#047857", "#B45309", "#7E22CE", "#BE123C"]
    rng = random.Random(int(seed))
    pages: list[ClonedPageTemplate] = []

    for p_idx in range(total_pages):
        pg = copy.deepcopy(base_tpl)
        if swap_colors:
            pg.border_stroke_hex = rng.choice(palette)

        page_img = rng.choice(pool)
        for el in pg.elements:
            if swap_colors and el.el_type in ("box", "answer_box"):
                el.stroke_hex = pg.border_stroke_hex

            if swap_images and el.el_type in ("image", "image_group"):
                chosen_img = rng.choice(pool) if p_idx > 0 else page_img
                el.src = chosen_img
                el.crop_bytes = None
                if el.el_type == "image_group":
                    el.count = rng.randint(1, 9)

            if swap_numbers and el.el_type == "number":
                el.num_val = rng.randint(1, 12)
            elif swap_numbers and el.el_type == "text":
                expr_match = re.fullmatch(r"\s*(\d+)\s*([+\-])\s*(\d+)\s*=\s*", el.text or "")
                if expr_match:
                    op = expr_match.group(2)
                    a = rng.randint(1, 9)
                    b = rng.randint(1, 9)
                    if op == "-" and b > a:
                        a, b = b, a
                    el.text = f"{a} {op} {b} = "

        pages.append(pg)

    return pages


def register_display_font(
    font_choice: str = "Auto (Default)",
    custom_font_path: Path | str | None = None,
) -> str:
    """Register a TrueType font for ReportLab if available, otherwise fallback to Helvetica."""
    candidates: list[Path] = []
    if custom_font_path:
        candidates.append(Path(custom_font_path))

    if font_choice in POPULAR_WORKSHEET_FONTS:
        cached = ensure_popular_font(font_choice)
        if cached:
            candidates.append(cached)

    for env_var in ("WORKSHEET_FONT_PATH", "CUSTOM_FONT_PATH"):
        ev = os.environ.get(env_var, "").strip()
        if ev:
            candidates.append(Path(ev))

    for sys_fp in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        candidates.append(sys_fp)

    for fp in candidates:
        if not fp or not fp.exists() or not fp.is_file():
            continue
        reg_name = f"CustomFont_{re.sub(r'[^A-Za-z0-9_]', '_', fp.stem)}"
        if reg_name in pdfmetrics.getRegisteredFontNames():
            return reg_name
        try:
            pdfmetrics.registerFont(TTFont(reg_name, str(fp)))
            return reg_name
        except Exception:
            continue

    return "Helvetica"


def _draw_fallback_icon(c: canvas.Canvas, cx: float, cy: float, radius: float, label: str = "bear") -> None:
    """Draw a clean vector animal token on PDF canvas when no external image file is available."""
    c.saveState()
    c.setStrokeColor(colors.HexColor("#1E293B"))
    c.setFillColor(colors.HexColor("#DBEAFE"))
    c.setLineWidth(1.2)
    c.circle(cx, cy, radius, stroke=1, fill=1)
    ear_r = radius * 0.36
    c.circle(cx - radius * 0.68, cy + radius * 0.68, ear_r, stroke=1, fill=1)
    c.circle(cx + radius * 0.68, cy + radius * 0.68, ear_r, stroke=1, fill=1)
    c.setFillColor(colors.HexColor("#0F172A"))
    eye_r = max(1.2, radius * 0.12)
    c.circle(cx - radius * 0.32, cy + radius * 0.12, eye_r, stroke=0, fill=1)
    c.circle(cx + radius * 0.32, cy + radius * 0.12, eye_r, stroke=0, fill=1)
    c.restoreState()


def _draw_image_or_icon(
    c: canvas.Canvas,
    x_pt: float,
    y_bottom_pt: float,
    w_pt: float,
    h_pt: float,
    src: tuple[str, str | None],
    crop_bytes: bytes | None = None,
) -> None:
    """Draw a raster image from crop_bytes or file path onto PDF canvas, with vector icon fallback."""
    img_bytes: bytes | None = crop_bytes
    if not img_bytes and src and src[1]:
        p = Path(src[1])
        if p.exists() and p.is_file():
            try:
                img_bytes = p.read_bytes()
            except Exception:
                img_bytes = None

    if img_bytes:
        try:
            im = Image.open(io.BytesIO(img_bytes))
            iw, ih = im.size
            if iw > 0 and ih > 0:
                scale = min(w_pt / float(iw), h_pt / float(ih))
                dw = max(4.0, iw * scale)
                dh = max(4.0, ih * scale)
                dx = x_pt + (w_pt - dw) * 0.5
                dy = y_bottom_pt + (h_pt - dh) * 0.5
                c.drawImage(ImageReader(io.BytesIO(img_bytes)), dx, dy, width=dw, height=dh, mask="auto")
                return
        except Exception:
            pass

    rad = max(5.0, min(w_pt, h_pt) * 0.34)
    _draw_fallback_icon(c, x_pt + w_pt * 0.5, y_bottom_pt + h_pt * 0.5, rad, label=src[0] if src else "bear")


def render_cloned_pdf(
    pages: list[ClonedPageTemplate],
    font_choice: str = "Auto (Default)",
    custom_font_path: Path | str | None = None,
) -> bytes:
    """Render ClonedPageTemplate pages onto 8.5x11 inch US Letter PDF pages."""
    resolved_font_path = custom_font_path
    if resolved_font_path is None and font_choice in POPULAR_WORKSHEET_FONTS:
        resolved_font_path = ensure_popular_font(font_choice)

    font_name = register_display_font(font_choice=font_choice, custom_font_path=resolved_font_path)
    page_w, page_h = letter
    margin_pt = 28.0
    usable_w = page_w - 2 * margin_pt
    usable_h = page_h - 2 * margin_pt

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    for p_idx, page in enumerate(pages or []):
        if p_idx > 0:
            c.showPage()

        c.saveState()
        c.setStrokeColor(_hex_to_rl_color(page.border_stroke_hex, colors.HexColor("#0F172A")))
        c.setLineWidth(1.2)
        c.rect(margin_pt, margin_pt, usable_w, usable_h, stroke=1, fill=0)

        for el in page.elements:
            x_pt = margin_pt + (el.x / 1000.0) * usable_w
            y_top_pt = page_h - margin_pt - (el.y / 1000.0) * usable_h
            w_pt = max(4.0, (el.w / 1000.0) * usable_w)
            h_pt = max(4.0, (el.h / 1000.0) * usable_h)
            y_bottom_pt = y_top_pt - h_pt

            stroke_c = _hex_to_rl_color(el.stroke_hex, colors.HexColor("#0F172A"))
            fill_c = _hex_to_rl_color(el.fill_hex, colors.white) if el.fill_hex else None

            if el.el_type in ("box", "answer_box"):
                c.saveState()
                c.setStrokeColor(stroke_c)
                c.setLineWidth(1.1 if el.el_type == "box" else 1.0)
                if el.dashed:
                    c.setDash(4, 3)
                if fill_c is not None:
                    c.setFillColor(fill_c)
                    c.rect(x_pt, y_bottom_pt, w_pt, h_pt, stroke=1, fill=1)
                else:
                    c.rect(x_pt, y_bottom_pt, w_pt, h_pt, stroke=1, fill=0)
                c.restoreState()

            elif el.el_type == "line":
                c.saveState()
                c.setStrokeColor(stroke_c)
                c.setLineWidth(1.0)
                if el.dashed:
                    c.setDash(3, 3)
                c.line(x_pt, y_top_pt, x_pt + w_pt, y_top_pt)
                c.restoreState()

            elif el.el_type == "image":
                _draw_image_or_icon(c, x_pt, y_bottom_pt, w_pt, h_pt, el.src, crop_bytes=el.crop_bytes)

            elif el.el_type == "image_group":
                cnt = max(1, min(30, int(el.count)))
                cols = max(1, math.ceil(math.sqrt(cnt)))
                rows = max(1, math.ceil(cnt / cols))
                cell_w = w_pt / cols
                cell_h = h_pt / rows
                for item_i in range(cnt):
                    r_i = item_i // cols
                    c_i = item_i % cols
                    ix = x_pt + c_i * cell_w
                    iy = y_top_pt - (r_i + 1) * cell_h
                    _draw_image_or_icon(c, ix, iy, cell_w, cell_h, el.src, crop_bytes=el.crop_bytes)

            elif el.el_type in ("text", "number"):
                disp_txt = el.text if el.el_type == "text" else (str(el.num_val) if el.num_val is not None else "")
                if disp_txt:
                    c.saveState()
                    c.setFillColor(stroke_c)
                    fsize = max(7.0, min(48.0, float(el.font_size)))
                    c.setFont(font_name, fsize)
                    ty = y_bottom_pt + max(2.0, (h_pt - fsize) * 0.5)
                    if el.align == "left":
                        c.drawString(x_pt + 2.0, ty, disp_txt)
                    elif el.align == "right":
                        c.drawRightString(x_pt + w_pt - 2.0, ty, disp_txt)
                    else:
                        c.drawCentredString(x_pt + w_pt * 0.5, ty, disp_txt)
                    c.restoreState()

        c.restoreState()

    c.save()
    return buf.getvalue()