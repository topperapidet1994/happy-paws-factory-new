import io
import json
import re
from typing import List, Dict, Any, Optional

import numpy as np
from PIL import Image
from google import genai
from google.genai import types


# ---------------------------------------------------------
# 1. ตรวจโจทย์และคำตอบด้วยกฎ (Rule-Based Math & Duplicate Check)
# ---------------------------------------------------------
def _try_eval_math_expression(expr: str) -> Optional[float]:
    """
    พยายามคำนวณนิพจน์คณิตศาสตร์อย่างปลอดภัย (รองรับ +, -, *, /, x, ×, ÷)
    คืนค่าตัวเลขถ้าคำนวณได้ หรือ None ถ้าไม่ใช่สมการเลขล้วน
    """
    cleaned = expr.strip()
    # ตัดเครื่องหมาย '=' และส่วนคำตอบท้ายสุดถ้ามี
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()

    cleaned = (
        cleaned.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace(",", "")
    )

    # อนุญาตเฉพาะตัวเลข ช่องว่าง และเครื่องหมาย + - * / . ( )
    if not re.fullmatch(r"[0-9+\-*/().\s]+", cleaned):
        return None
    if not re.search(r"\d", cleaned):
        return None

    try:
        val = eval(cleaned, {"__builtins__": {}}, {})
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    except Exception:
        return None
    return None


def _parse_number(text: str) -> Optional[float]:
    """แปลงข้อความคำตอบเป็นตัวเลข (เช่น '17' -> 17.0, '1,250' -> 1250.0)"""
    if not text:
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", text.replace(",", "").strip())
    if not cleaned or cleaned in {"-", ".", "-."}:
        return None
    try:
        return float(cleaned)
    except Exception:
        return None


def audit_problems_rule_based(
    pages_items: List[List[Dict[str, str]]]
) -> Dict[str, Any]:
    """
    ตรวจรายการโจทย์และคำตอบทุกหน้า
    pages_items: list ของหน้า -> แต่ละหน้าเป็น list ของ {"prompt": ..., "answer": ...}
    """
    issues: List[Dict[str, Any]] = []
    seen_prompts: Dict[str, str] = {}  # prompt_normalized -> "Page X #Y"
    total_problems = 0
    checked_math = 0
    math_errors = 0
    duplicate_count = 0

    for p_idx, page in enumerate(pages_items, start=1):
        for q_idx, item in enumerate(page, start=1):
            total_problems += 1
            prompt = str(item.get("prompt", "")).strip()
            answer = str(item.get("answer", "")).strip()
            loc = f"หน้า {p_idx} ข้อ {q_idx}"

            if not prompt:
                issues.append({
                    "severity": "error",
                    "location": loc,
                    "category": "missing_prompt",
                    "message": "พบโจทย์ว่างเปล่า ไม่มีข้อความคำถาม",
                })
                continue

            if not answer:
                issues.append({
                    "severity": "warning",
                    "location": loc,
                    "category": "missing_answer",
                    "message": f"โจทย์ '{prompt}' ยังไม่มีเฉลยคำตอบ",
                })

            # ตรวจโจทย์ซ้ำ
            norm_key = re.sub(r"\s+", " ", prompt.lower())
            if norm_key in seen_prompts:
                duplicate_count += 1
                issues.append({
                    "severity": "warning",
                    "location": loc,
                    "category": "duplicate",
                    "message": f"โจทย์ซ้ำกับ {seen_prompts[norm_key]} ('{prompt}')",
                })
            else:
                seen_prompts[norm_key] = loc

            # ตรวจคำตอบคณิตศาสตร์อัตโนมัติ
            expected_num = _try_eval_math_expression(prompt)
            actual_num = _parse_number(answer)
            if expected_num is not None and actual_num is not None:
                checked_math += 1
                if abs(expected_num - actual_num) > 1e-6:
                    math_errors += 1
                    exp_fmt = int(expected_num) if expected_num.is_integer() else round(expected_num, 4)
                    act_fmt = int(actual_num) if actual_num.is_integer() else round(actual_num, 4)
                    issues.append({
                        "severity": "error",
                        "location": loc,
                        "category": "math_mismatch",
                        "message": f"เฉลยคลาดเคลื่อน: '{prompt}' ควรได้ {exp_fmt} แต่เฉลยเป็น {act_fmt}",
                    })

    # คำนวณคะแนนเบื้องต้น (0 - 100)
    score = 100
    for iss in issues:
        if iss["severity"] == "error":
            score -= 10
        elif iss["severity"] == "warning":
            score -= 2
    score = max(0, min(100, score))

    return {
        "rule_score": score,
        "total_problems": total_problems,
        "checked_math": checked_math,
        "math_errors": math_errors,
        "duplicate_count": duplicate_count,
        "issues": issues,
    }


# ---------------------------------------------------------
# 2. ตรวจคุณภาพรูปภาพใบงานแต่ละหน้า (Image Layout Check)
# ---------------------------------------------------------
def audit_images_rule_based(images: List[Image.Image]) -> List[Dict[str, Any]]:
    """ตรวจความละเอียด ความสว่าง และความสมดุลของภาพแต่ละหน้า"""
    img_issues: List[Dict[str, Any]] = []

    for idx, img in enumerate(images, start=1):
        rgb = img.convert("RGB")
        w, h = rgb.size
        loc = f"หน้า {idx}"

        # ตรวจความละเอียด (แนะนำอย่างน้อย ~1200px สำหรับพิมพ์ US Letter 150-300 DPI)
        if max(w, h) < 1000:
            img_issues.append({
                "severity": "warning",
                "location": loc,
                "category": "low_resolution",
                "message": f"ความละเอียดภาพค่อนข้างต่ำ ({w}x{h} px) อาจไม่คมชัดเมื่อนำไปพิมพ์",
            })

        arr = np.array(rgb, dtype=np.float32)
        mean_brightness = float(arr.mean())

        if mean_brightness < 140:
            img_issues.append({
                "severity": "warning",
                "location": loc,
                "category": "too_dark",
                "message": f"ภาพมืดหรือสีทึบเกินไป (ค่าความสว่างเฉลี่ย {mean_brightness:.1f}/255) อาจเปลืองหมึกพิมพ์",
            })
        elif mean_brightness > 252:
            img_issues.append({
                "severity": "warning",
                "location": loc,
                "category": "too_blank",
                "message": "หน้าใบงานเกือบขาวล้วน อาจมีเนื้อหาหรือเส้นกรอบขาดหาย",
            })

    return img_issues


# ---------------------------------------------------------
# 3. ตรวจเชิงพาณิชย์และคุณภาพการสอนด้วย Gemini
# ---------------------------------------------------------
def audit_with_gemini(
    api_key: str,
    title: str = "",
    description: str = "",
    grade_level: str = "",
    num_pages: int = 0,
    sample_images: Optional[List[Image.Image]] = None,
    rule_summary: Optional[Dict[str, Any]] = None,
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """
    ให้ Gemini ประเมินความพร้อมในการวางขายบน TpT พร้อมชี้จุดบกพร่องและแนะนำราคา
    """
    client = genai.Client(api_key=api_key)

    contents: List[Any] = []
    if sample_images:
        for im in sample_images[:3]:
            contents.append(im.convert("RGB"))

    prompt = f"""
You are a senior Teachers Pay Teachers (TpT) curriculum quality reviewer and product strategist.
Evaluate this printable educational resource before listing it for sale.

Metadata:
- Title: {title or "(Not provided)"}
- Grade Level: {grade_level or "(Not specified)"}
- Page Count: {num_pages}
- Description excerpt: {(description or "")[:800]}
- Automated rule-based check summary: {json.dumps(rule_summary or {}, ensure_ascii=False)}

Return STRICT JSON with this exact schema:
{{
  "sellability_score": 85,
  "readiness_verdict": "Ready to List | Needs Minor Fixes | Needs Major Revision",
  "suggested_price_usd": "$3.50",
  "strengths": ["point 1", "point 2"],
  "defects_to_fix": [
    {{
      "severity": "high | medium | low",
      "issue": "what is wrong or risky",
      "fix_action": "exact action to fix it"
    }}
  ],
  "listing_improvements": ["actionable tip 1", "actionable tip 2"]
}}
"""
    contents.append(prompt)

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    raw_text = response.text or "{}"
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return {
            "sellability_score": 0,
            "readiness_verdict": "Needs Minor Fixes",
            "suggested_price_usd": "$3.00",
            "strengths": [],
            "defects_to_fix": [{
                "severity": "medium",
                "issue": "ไม่สามารถแปลงผลลัพธ์ JSON จาก AI ได้สมบูรณ์",
                "fix_action": "ลองกดตรวจสอบอีกครั้ง",
            }],
            "listing_improvements": [],
        }
