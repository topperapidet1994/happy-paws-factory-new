import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image, ImageDraw
from google import genai
from google.genai import types

from worksheet_cloner import (
    analyze_worksheet_layout,
    create_clean_template,
    generate_cloned_problems,
    render_cloned_page,
    export_cloned_pdf,
    build_grid_slot_layout,
    scan_detected_elements_layout,
    scan_worksheet_slots_exact,
    generate_problems_no_ai,
    draw_debug_slots,
    erase_slots_and_images,
    render_page_no_ai,
    pages_to_us_letter_pdf,
    analyze_worksheet_pattern,
    generate_fresh_items_from_pattern,
    render_fresh_worksheet_page,
)
from qa_auditor import (
    audit_problems_rule_based,
    audit_images_rule_based,
    audit_with_gemini,
)


LOGO_REPO_PATH = "assets/store_logo.png"
LOCAL_LOGO_CACHE = ".cache_store_logo.png"
DEFAULT_TEXT_MODEL = "gemini-3.5-flash-lite"


def _get_active_gemini_model() -> Optional[str]:
    conn_state = st.session_state.get("gemini_conn_state") or {}
    mdl = conn_state.get("model")
    if isinstance(mdl, str) and mdl.strip():
        return mdl.strip().removeprefix("models/")
    return None


def _norm_box_to_px(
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


def _draw_layout_debug_boxes(
    base_img: Image.Image,
    layout_data: Dict[str, Any],
) -> Image.Image:
    """วาดกรอบพิกัด slots และ image_box ทับบนภาพเพื่อตรวจความแม่นยำก่อนเจนจริง"""
    canvas = base_img.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    img_w, img_h = canvas.size

    for item in layout_data.get("items", []):
        item_id = item.get("id", "?")

        img_px = _norm_box_to_px(item.get("image_box"), img_w, img_h)
        if img_px:
            ix1, iy1, ix2, iy2 = img_px
            draw.rectangle([ix1, iy1, ix2, iy2], outline=(140, 40, 200), width=2)
            draw.text((ix1 + 2, max(0, iy1 - 12)), f"IMG#{item_id}", fill=(140, 40, 200))

        slots = item.get("slots") or []
        if isinstance(slots, list) and len(slots) > 0:
            for idx, sl in enumerate(slots, start=1):
                px = _norm_box_to_px(sl.get("box"), img_w, img_h)
                if not px:
                    continue
                x1, y1, x2, y2 = px
                is_blank = bool(sl.get("is_blank", False))
                color = (230, 110, 0) if is_blank else (0, 102, 220)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                slot_no = sl.get("slot_index", idx)
                tag = f"{item_id}:{slot_no}{'B' if is_blank else ''}"
                draw.text((x1 + 2, max(0, y1 - 12)), tag, fill=color)
        else:
            px = _norm_box_to_px(item.get("problem_box"), img_w, img_h)
            if px:
                x1, y1, x2, y2 = px
                draw.rectangle([x1, y1, x2, y2], outline=(16, 150, 72), width=2)
                draw.text((x1 + 2, max(0, y1 - 12)), f"#{item_id}", fill=(16, 150, 72))

    return canvas


def save_logo_persistently(
    logo_bytes: bytes,
    gh_manager: Any = None,
) -> bool:
    try:
        img = Image.open(io.BytesIO(logo_bytes)).convert("RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        st.session_state["persistent_logo_bytes"] = png_bytes
        st.session_state["persistent_logo_image"] = img.copy()
        st.session_state.pop("generated_gemini_cover", None)

        with open(LOCAL_LOGO_CACHE, "wb") as f:
            f.write(png_bytes)

        if gh_manager is not None and getattr(gh_manager, "is_configured", lambda: False)():
            gh_manager.upload_file(
                repo_path=LOGO_REPO_PATH,
                content_bytes=png_bytes,
                commit_message="Update persistent TpT store logo",
            )
        return True
    except Exception as e:
        st.warning(f"บันทึกโลโก้ไม่สมบูรณ์: {e}")
        return False


def load_logo_persistently(gh_manager: Any = None) -> Optional[Image.Image]:
    if isinstance(st.session_state.get("persistent_logo_image"), Image.Image):
        return st.session_state["persistent_logo_image"].copy()

    if isinstance(st.session_state.get("persistent_logo_bytes"), (bytes, bytearray)):
        img = Image.open(io.BytesIO(st.session_state["persistent_logo_bytes"])).convert("RGBA")
        st.session_state["persistent_logo_image"] = img.copy()
        return img

    if os.path.exists(LOCAL_LOGO_CACHE):
        try:
            with open(LOCAL_LOGO_CACHE, "rb") as f:
                data = f.read()
            img = Image.open(io.BytesIO(data)).convert("RGBA")
            st.session_state["persistent_logo_bytes"] = data
            st.session_state["persistent_logo_image"] = img.copy()
            return img
        except Exception:
            pass

    if gh_manager is not None and getattr(gh_manager, "is_configured", lambda: False)():
        try:
            data = gh_manager.download_file(LOGO_REPO_PATH)
            if data:
                img = Image.open(io.BytesIO(data)).convert("RGBA")
                st.session_state["persistent_logo_bytes"] = data
                st.session_state["persistent_logo_image"] = img.copy()
                with open(LOCAL_LOGO_CACHE, "wb") as f:
                    f.write(data)
                return img
        except Exception:
            pass

    return None


def clear_logo_persistently(gh_manager: Any = None) -> None:
    st.session_state.pop("persistent_logo_bytes", None)
    st.session_state.pop("persistent_logo_image", None)
    st.session_state.pop("generated_gemini_cover", None)
    if os.path.exists(LOCAL_LOGO_CACHE):
        try:
            os.remove(LOCAL_LOGO_CACHE)
        except Exception:
            pass
    if gh_manager is not None and getattr(gh_manager, "is_configured", lambda: False)():
        try:
            if hasattr(gh_manager, "delete_file"):
                gh_manager.delete_file(LOGO_REPO_PATH, commit_message="Remove store logo")
        except Exception:
            pass


def generate_real_cover_with_gemini(
    api_key: str,
    title: str,
    grade_level: str,
    theme_style: str,
    sample_pages: Optional[List[Image.Image]] = None,
    logo_img: Optional[Image.Image] = None,
    aspect_ratio: str = "1:1",
) -> Tuple[Optional[Image.Image], str]:
    if not api_key:
        return None, "กรุณาระบุ Gemini API Key ก่อนสร้างภาพปก"

    client = genai.Client(api_key=api_key)
    models_to_try = [
        "gemini-nano-banana-3",
        "gemini-3.1-flash-image",
        "gemini-3-pro-image",
    ]

    prompt = (
        f"Create a clean, vibrant Teachers Pay Teachers educational cover background in '{theme_style}' style "
        f"for {grade_level or 'elementary students'}, topic '{title or 'Math & Literacy Worksheets'}'. "
        f"Soft pastel/bright classroom colors, subtle cute educational doodles around the edges, "
        f"a clean open center area for worksheet previews, NO gibberish text or watermarks."
    )

    bg_image: Optional[Image.Image] = None
    last_err = ""

    for m_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                ),
            )
            for cand in getattr(resp, "candidates", []) or []:
                content = getattr(cand, "content", None)
                for part in getattr(content, "parts", []) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        bg_image = Image.open(io.BytesIO(inline.data)).convert("RGB")
                        break
                if bg_image:
                    break
            if bg_image:
                break
        except Exception as e:
            last_err = f"{m_name}: {e}"
            continue

    if bg_image is None:
        return None, f"ไม่สามารถเจนภาพจาก Gemini Image ได้ ({last_err})"

    canvas = bg_image.resize((1200, 1200), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)

    if sample_pages:
        p1 = sample_pages[0].convert("RGB")
        pw, ph = 420, 540
        p1_r = p1.resize((pw, ph), Image.Resampling.LANCZOS)
        x1, y1 = 150, 390
        canvas.paste(p1_r, (x1, y1))
        draw.rectangle([x1 - 3, y1 - 3, x1 + pw + 3, y1 + ph + 3], outline=(40, 40, 40), width=3)

        if len(sample_pages) > 1:
            p2 = sample_pages[1].convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
            x2, y2 = 630, 390
            canvas.paste(p2, (x2, y2))
            draw.rectangle([x2 - 3, y2 - 3, x2 + pw + 3, y2 + ph + 3], outline=(40, 40, 40), width=3)

    if logo_img is not None:
        lg = logo_img.convert("RGBA")
        lg.thumbnail((170, 170), Image.Resampling.LANCZOS)
        canvas.paste(lg, (990, 35), mask=lg)

    return canvas, "สร้างภาพปกด้วย Gemini Image สำเร็จ"


def build_complete_tpt_listing(
    api_key: str,
    topic: str,
    grade_level: str,
    num_pages: int,
    sample_summary: str = "",
    model_name: str = DEFAULT_TEXT_MODEL,
) -> Dict[str, Any]:
    client = genai.Client(api_key=api_key)
    prompt = f"""
Create a high-converting Teachers Pay Teachers (TpT) listing for a printable resource.
Details:
- Topic / Title hint: {topic}
- Grade level: {grade_level}
- Total pages: {num_pages}
- Worksheet content summary: {sample_summary or "Practice pages with answer key"}

Return STRICT JSON:
{{
  "title": "SEO-friendly title under 95 characters",
  "hook": "1-2 punchy sentences grabbing teachers' attention",
  "description": "engaging multi-paragraph teacher-facing description in English",
  "whats_included": [
    "{num_pages} printable US Letter pages",
    "Complete Answer Key included",
    "No-prep print and go format"
  ],
  "skills_and_outcomes": [
    "Skill/outcome 1",
    "Skill/outcome 2",
    "Skill/outcome 3"
  ],
  "sub_areas": ["Sub Area 1", "Sub Area 2"],
  "tags": ["tag1", "tag2"]
}}
Rules:
- `sub_areas` max 3 items.
- `tags` max 20 items, lowercase, concise TpT search keywords.
"""
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.5,
        ),
    )
    raw = resp.text or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0)) if m else {}

    data["sub_areas"] = list(data.get("sub_areas", []))[:3]
    data["tags"] = list(data.get("tags", []))[:20]
    return data


def render_single_page_tpt_listing_ui(
    api_key: str,
    topic: str,
    grade_level: str,
    num_pages: int,
    sample_summary: str = "",
) -> None:
    st.subheader("TpT Listing Generator (ครบจบในหน้าเดียว)")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        custom_topic = st.text_input("หัวข้อ / คีย์เวิร์ดหลัก", value=topic, key="tpt_single_topic")
    with col_b:
        custom_grade = st.text_input("ระดับชั้น", value=grade_level, key="tpt_single_grade")

    if st.button("สร้างข้อมูล Listing ครบชุด", type="primary", key="btn_gen_tpt_single"):
        if not api_key:
            st.error("กรุณากรอก Gemini API Key")
        else:
            try:
                with st.spinner("กำลังวิเคราะห์ใบงานและเรียบเรียง Listing..."):
                    new_data = build_complete_tpt_listing(
                        api_key=api_key,
                        topic=custom_topic,
                        grade_level=custom_grade,
                        num_pages=num_pages,
                        sample_summary=sample_summary,
                        model_name=_get_active_gemini_model() or DEFAULT_TEXT_MODEL,
                    )
                    st.session_state["tpt_single_data"] = new_data
                    ver = int(st.session_state.get("tpt_single_ver", 0)) + 1
                    st.session_state["tpt_single_ver"] = ver
                    st.session_state[f"tpt_out_title_{ver}"] = new_data.get("title", "")
                    st.session_state[f"tpt_out_hook_{ver}"] = new_data.get("hook", "")
                    st.session_state[f"tpt_out_desc_{ver}"] = new_data.get("description", "")
                    st.session_state[f"tpt_out_inc_{ver}"] = "\n".join(f"- {x}" for x in new_data.get("whats_included", []))
                    st.session_state[f"tpt_out_skills_{ver}"] = "\n".join(f"- {x}" for x in new_data.get("skills_and_outcomes", []))
                    st.session_state[f"tpt_out_tags_{ver}"] = ", ".join(new_data.get("tags", []))
            except Exception as e:
                st.error(f"สร้างข้อมูล Listing ไม่สำเร็จ: {e}")

    data = st.session_state.get("tpt_single_data")
    if not data:
        return

    ver = int(st.session_state.get("tpt_single_ver", 0))
    st.markdown("### 1. ชื่อสินค้า (Title) & คำโปรยดึงดูด (Hook)")
    st.text_input("Title (SEO)", value=data.get("title", ""), key=f"tpt_out_title_{ver}")
    st.text_area("Hook / คำโปรยเปิดใจครู", value=data.get("hook", ""), height=75, key=f"tpt_out_hook_{ver}")

    st.markdown("### 2. รายละเอียดสินค้า (Description)")
    st.text_area("Description", value=data.get("description", ""), height=180, key=f"tpt_out_desc_{ver}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 3. สิ่งที่ได้รับในชุด (What's Included)")
        inc_text = "\n".join(f"- {x}" for x in data.get("whats_included", []))
        st.text_area("What's Included", value=inc_text, height=140, key=f"tpt_out_inc_{ver}")
    with c2:
        st.markdown("### 4. ทักษะและผลลัพธ์ที่ได้ (Skills & Outcomes)")
        sk_text = "\n".join(f"- {x}" for x in data.get("skills_and_outcomes", []))
        st.text_area("Skills & Outcomes", value=sk_text, height=140, key=f"tpt_out_skills_{ver}")

    st.markdown("### 5. Sub Areas (สูงสุด 3) & Tags (สูงสุด 20)")
    st.write("**Sub Areas:**", ", ".join(data.get("sub_areas", [])) or "-")
    st.text_input("Tags (คั่นด้วยจุลภาค)", value=", ".join(data.get("tags", [])), key=f"tpt_out_tags_{ver}")


def ai_edit_page_items(
    api_key: str,
    current_items: List[Dict[str, Any]],
    instruction: str,
    model_name: str = DEFAULT_TEXT_MODEL,
) -> List[Dict[str, Any]]:
    client = genai.Client(api_key=api_key)
    prompt = f"""
Modify this worksheet page's problem items according to the teacher's instruction.
Instruction: {instruction}

Current items JSON:
{json.dumps(current_items, ensure_ascii=False)}

Keep the same item count and structure. Update `prompt` and `answer` accurately.
Return STRICT JSON:
{{
  "items": [ ... ]
}}
"""
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    raw = resp.text or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"items": current_items}
    return parsed.get("items", current_items)


def render_logo_and_cover_studio_ui(
    api_key: str,
    gh_manager: Any = None,
    sample_pages: Optional[List[Image.Image]] = None,
    default_title: str = "Math Practice Pack",
    default_grade: str = "Grade 1-2",
) -> None:
    st.subheader("โลโก้ร้านถาวร & สร้างปกด้วย Gemini Image")

    current_logo = load_logo_persistently(gh_manager=gh_manager)
    col_l1, col_l2 = st.columns([1, 2])
    with col_l1:
        if current_logo is not None:
            st.image(current_logo, caption="โลโก้ร้านที่ใช้งานอยู่", width=160)
            if st.button("ลบโลโก้ถาวร", key="btn_clear_persistent_logo"):
                clear_logo_persistently(gh_manager=gh_manager)
                st.rerun()
        else:
            st.info("ยังไม่มีโลโก้ร้านที่บันทึกไว้")

    with col_l2:
        logo_up = st.file_uploader(
            "อัปโหลดโลโก้ร้าน (บันทึกถาวรผ่าน GitHub + เครื่อง)",
            type=["png", "jpg", "jpeg", "webp"],
            key="persistent_logo_uploader",
        )
        if logo_up is not None and st.button("บันทึกโลโก้ถาวร", key="btn_save_persistent_logo"):
            if save_logo_persistently(logo_up.getvalue(), gh_manager=gh_manager):
                st.success("บันทึกโลโก้ถาวรเรียบร้อย!")
                st.rerun()

    st.divider()
    c_t, c_g, c_s = st.columns(3)
    with c_t:
        cov_title = st.text_input("ชื่อชุดบนปก", value=default_title, key="cov_gen_title")
    with c_g:
        cov_grade = st.text_input("ระดับชั้นบนปก", value=default_grade, key="cov_gen_grade")
    with c_s:
        cov_style = st.selectbox(
            "สไตล์ภาพปก",
            ["Cute Pastel Classroom", "Modern Clean Minimalist", "Playful Kids Cartoon", "Nature & Woodland"],
            key="cov_gen_style",
        )

    if st.button("เจนภาพปกด้วย Gemini Image", type="primary", key="btn_gen_real_cover"):
        active_logo = load_logo_persistently(gh_manager=gh_manager)
        with st.spinner("กำลังเจนภาพปกด้วย Gemini Image..."):
            cover_img, msg = generate_real_cover_with_gemini(
                api_key=api_key,
                title=cov_title,
                grade_level=cov_grade,
                theme_style=cov_style,
                sample_pages=sample_pages,
                logo_img=active_logo,
                aspect_ratio="1:1",
            )
        if cover_img is not None:
            st.session_state["generated_gemini_cover"] = cover_img
            st.success(msg)
        else:
            st.error(msg)

    if isinstance(st.session_state.get("generated_gemini_cover"), Image.Image):
        st.image(st.session_state["generated_gemini_cover"], caption="ภาพปกที่สร้างจาก Gemini Image", width=420)
        buf = io.BytesIO()
        st.session_state["generated_gemini_cover"].save(buf, format="PNG")
        st.download_button(
            "ดาวน์โหลดภาพปก (PNG)",
            data=buf.getvalue(),
            file_name="tpt_cover_gemini.png",
            mime="image/png",
        )


def _parse_blank_indices(raw_str: str, max_cols: int) -> List[int]:
    out: List[int] = []
    for part in str(raw_str or "").replace(";", ",").split(","):
        p = part.strip()
        if p.isdigit():
            val = int(p)
            if 1 <= val <= max_cols and val not in out:
                out.append(val)
    return out or ([2, 4] if max_cols >= 4 else ([1] if max_cols >= 1 else []))


def _apply_pattern_to_widget_state(pattern: Dict[str, Any], ver: int) -> None:
    st.session_state[f"fp_title_{ver}"] = str(pattern.get("worksheet_title", "Math Practice Worksheet"))
    st.session_state[f"fp_grade_{ver}"] = str(pattern.get("grade_level", "Kindergarten - Grade 1"))
    st.session_state[f"fp_activity_{ver}"] = str(pattern.get("activity_type", "sequence")).lower()
    st.session_state[f"fp_items_per_page_{ver}"] = int(pattern.get("items_per_page", 6))
    st.session_state[f"fp_slots_per_item_{ver}"] = int(pattern.get("slots_per_item", 5))
    blanks_default = ", ".join(str(x) for x in (pattern.get("blank_positions") or [3, 5]))
    st.session_state[f"fp_blanks_{ver}"] = blanks_default
    st.session_state[f"fp_min_{ver}"] = int(pattern.get("min_value", 1))
    st.session_state[f"fp_max_{ver}"] = max(2, int(pattern.get("max_value", 20)))
    st.session_state[f"fp_step_{ver}"] = int(pattern.get("step", 1)) or 1
    st.session_state[f"fp_inst_{ver}"] = str(pattern.get("instructions", "Complete each item carefully."))


def render_clone_worksheet_ui(
    api_key: str,
    force_reanalyze: bool = False,
    reanalyze_counter: int = 0,
) -> None:
    st.subheader("Worksheet Pattern & New Sheet Generator")
    st.caption("อัปโหลดใบงาน -> วิเคราะห์รูปแบบและกติกา -> สร้างหน้าใบงานใหม่บนกระดาษ US Letter (8.5\" x 11\") พร้อมเฉลย")

    clone_mode = st.radio(
        "โหมดการทำงาน",
        [
            "สร้างใบงานใหม่จากรูปแบบ (วิเคราะห์แล้วสร้างใหม่)",
            "โหมดไม่ใช้ AI (สแกนจุดจริง & สุ่มโจทย์เอง)",
            "โหมด AI (วิเคราะห์กรอบและเจนโจทย์ด้วย Gemini)",
        ],
        index=0,
        horizontal=True,
        key="clone_work_mode_radio",
    )
    is_fresh_pattern_mode = clone_mode.startswith("สร้างใบงานใหม่จากรูปแบบ")
    is_no_ai_mode = clone_mode.startswith("โหมดไม่ใช้ AI")

    uploaded_file = st.file_uploader(
        "อัปโหลดภาพใบงานต้นฉบับ (PNG / JPG)",
        type=["png", "jpg", "jpeg", "webp"],
        key="clone_src_uploader",
    )
    if not uploaded_file:
        return

    raw_bytes = uploaded_file.getvalue()
    file_fingerprint = f"{uploaded_file.name}:{len(raw_bytes)}:{reanalyze_counter}"

    if st.session_state.get("clone_active_fingerprint") != file_fingerprint:
        st.session_state["clone_active_fingerprint"] = file_fingerprint
        for k in (
            "fresh_pattern",
            "clone_layout",
            "clone_clean_tpl",
            "clone_rendered_pages",
            "clone_pdf_bytes",
            "clone_pages_probs",
            "clone_auto_scanned_for",
        ):
            st.session_state.pop(k, None)
        st.session_state["fp_form_ver"] = int(st.session_state.get("fp_form_ver", 0)) + 1

    src_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    st.image(src_img, caption=f"ภาพใบงานต้นฉบับ ({uploaded_file.name})", width=360)

    active_model = _get_active_gemini_model()

    # ---------------------------------------------------------
    # โหมดหลักใหม่: วิเคราะห์รูปแบบแล้วสร้างใบงานใหม่ขึ้นมาเลย
    # ---------------------------------------------------------
    if is_fresh_pattern_mode:
        if st.button(
            "1. วิเคราะห์รูปแบบจากใบงานต้นฉบับ",
            type="primary" if not st.session_state.get("fresh_pattern") else "secondary",
            key="btn_analyze_fresh_pattern",
        ):
            with st.spinner("กำลังวิเคราะห์รูปแบบ กติกา และช่วงตัวเลขของใบงาน..."):
                pat = analyze_worksheet_pattern(
                    src_img,
                    api_key=api_key,
                    model_name=active_model,
                )
                ver = int(st.session_state.get("fp_form_ver", 0)) + 1
                st.session_state["fp_form_ver"] = ver
                st.session_state["fresh_pattern"] = pat
                for old_k in ("clone_rendered_pages", "clone_pdf_bytes", "clone_pages_probs"):
                    st.session_state.pop(old_k, None)
                _apply_pattern_to_widget_state(pat, ver)
                st.rerun()

        pattern = st.session_state.get("fresh_pattern")
        if not pattern:
            with st.spinner("กำลังวิเคราะห์รูปแบบจากใบงานที่อัปโหลด..."):
                pattern = analyze_worksheet_pattern(
                    src_img,
                    api_key=api_key,
                    model_name=active_model,
                )
                ver = int(st.session_state.get("fp_form_ver", 0)) + 1
                st.session_state["fp_form_ver"] = ver
                st.session_state["fresh_pattern"] = pattern
                _apply_pattern_to_widget_state(pattern, ver)

        if pattern.get("_analysis_status"):
            st.info(str(pattern["_analysis_status"]))

        ver = int(st.session_state.get("fp_form_ver", 0))
        st.markdown("#### ปรับแต่งรูปแบบที่วิเคราะห์ได้ก่อนสร้างหน้าใหม่")
        p_c1, p_c2, p_c3 = st.columns(3)
        with p_c1:
            fp_title = st.text_input(
                "ชื่อใบงาน",
                value=str(pattern.get("worksheet_title", "Math Practice Worksheet")),
                key=f"fp_title_{ver}",
            )
            fp_grade = st.text_input(
                "ระดับชั้น",
                value=str(pattern.get("grade_level", "Kindergarten - Grade 1")),
                key=f"fp_grade_{ver}",
            )
        with p_c2:
            act_options = ["sequence", "addition", "subtraction", "count_match"]
            cur_act = str(pattern.get("activity_type", "sequence")).lower()
            act_idx = act_options.index(cur_act) if cur_act in act_options else 0
            fp_activity = st.selectbox(
                "รูปแบบกิจกรรม",
                act_options,
                index=act_idx,
                key=f"fp_activity_{ver}",
            )
            fp_items_per_page = int(
                st.number_input(
                    "จำนวนข้อต่อหน้า",
                    min_value=3,
                    max_value=12,
                    value=int(pattern.get("items_per_page", 6)),
                    key=f"fp_items_per_page_{ver}",
                )
            )
        with p_c3:
            fp_slots_per_item = int(
                st.number_input(
                    "จำนวนช่องต่อข้อ",
                    min_value=2,
                    max_value=7,
                    value=int(pattern.get("slots_per_item", 5)),
                    key=f"fp_slots_per_item_{ver}",
                )
            )
            blanks_default = ", ".join(str(x) for x in (pattern.get("blank_positions") or [3, 5]))
            fp_blanks_str = st.text_input(
                "ตำแหน่งช่องว่าง (เริ่มที่ 1)",
                value=blanks_default,
                key=f"fp_blanks_{ver}",
            )

        v_c1, v_c2, v_c3 = st.columns(3)
        with v_c1:
            fp_min = int(
                st.number_input(
                    "ค่าต่ำสุด",
                    min_value=0,
                    max_value=999,
                    value=int(pattern.get("min_value", 1)),
                    key=f"fp_min_{ver}",
                )
            )
        with v_c2:
            fp_max = int(
                st.number_input(
                    "ค่าสูงสุด",
                    min_value=1,
                    max_value=999,
                    value=max(2, int(pattern.get("max_value", 20))),
                    key=f"fp_max_{ver}",
                )
            )
        with v_c3:
            fp_step = int(
                st.number_input(
                    "ระยะห่าง (Step)",
                    min_value=-20,
                    max_value=20,
                    value=int(pattern.get("step", 1)) or 1,
                    key=f"fp_step_{ver}",
                )
            )

        fp_inst = st.text_input(
            "คำชี้แจงบนใบงาน",
            value=str(pattern.get("instructions", "Complete each item carefully.")),
            key=f"fp_inst_{ver}",
        )

        active_pattern = {
            **pattern,
            "worksheet_title": fp_title,
            "grade_level": fp_grade,
            "activity_type": fp_activity,
            "items_per_page": fp_items_per_page,
            "slots_per_item": fp_slots_per_item,
            "blank_positions": _parse_blank_indices(fp_blanks_str, fp_slots_per_item),
            "min_value": fp_min,
            "max_value": max(fp_min + 1, fp_max),
            "step": fp_step if fp_step != 0 else 1,
            "instructions": fp_inst,
        }
        st.session_state["fresh_pattern"] = active_pattern

        col1, col2 = st.columns(2)
        with col1:
            num_pages = st.number_input(
                "จำนวนหน้าใบงานใหม่",
                min_value=1,
                max_value=30,
                value=5,
                key=f"fresh_num_pages_{ver}",
            )
        with col2:
            include_ans_key = st.checkbox(
                "สร้างหน้าเฉลย (Answer Key) ต่อท้าย",
                value=True,
                key=f"fresh_inc_key_{ver}",
            )

        if st.button("2. สร้างชุดใบงานใหม่ & Export PDF", type="primary", key=f"btn_fresh_generate_{ver}"):
            try:
                for old_k in ("clone_rendered_pages", "clone_pdf_bytes", "clone_pages_probs"):
                    st.session_state.pop(old_k, None)
                gen_seed = int(st.session_state.get("fresh_gen_seed", 0)) + 101
                st.session_state["fresh_gen_seed"] = gen_seed

                with st.spinner("กำลังสร้างหน้าใบงานใหม่จากรูปแบบที่วิเคราะห์..."):
                    pages_probs = generate_fresh_items_from_pattern(
                        pattern=active_pattern,
                        num_pages=int(num_pages),
                        seed=gen_seed,
                    )
                    total_p = len(pages_probs)
                    rendered_pages = [
                        render_fresh_worksheet_page(
                            pattern=active_pattern,
                            page_items=p_probs,
                            page_number=i + 1,
                            total_pages=total_p,
                            is_answer_key=False,
                        )
                        for i, p_probs in enumerate(pages_probs)
                    ]
                    if include_ans_key:
                        for i, p_probs in enumerate(pages_probs):
                            rendered_pages.append(
                                render_fresh_worksheet_page(
                                    pattern=active_pattern,
                                    page_items=p_probs,
                                    page_number=i + 1,
                                    total_pages=total_p,
                                    is_answer_key=True,
                                )
                            )
                    pdf_bytes = export_cloned_pdf(rendered_pages, dpi=200)
                    st.session_state["clone_rendered_pages"] = rendered_pages
                    st.session_state["clone_pdf_bytes"] = pdf_bytes
                    st.session_state["clone_pages_probs"] = pages_probs
            except Exception as e:
                st.error(f"สร้างชุดใบงานใหม่ไม่สำเร็จ: {e}")

        if st.session_state.get("clone_pdf_bytes"):
            st.download_button(
                label="ดาวน์โหลดไฟล์ PDF (US Letter 8.5\" x 11\")",
                data=st.session_state["clone_pdf_bytes"],
                file_name="fresh_worksheet_pack.pdf",
                mime="application/pdf",
                type="primary",
            )
            preview_list = st.session_state.get("clone_rendered_pages", [])
            if preview_list:
                st.image(preview_list[0], caption="ตัวอย่างหน้าแรกที่สร้างใหม่", width=420)
        return

    # ---------------------------------------------------------
    # โหมดเดิม (สแกนจุดจริง / โหมด AI แบบลบทับบนแม่แบบ)
    # ---------------------------------------------------------
    replace_imgs = st.checkbox(
        "เปลี่ยนรูปภาพประกอบในกรอบ IMG# ด้วยรูปที่อัปโหลดเอง",
        value=False,
        key="clone_replace_slot_imgs",
    )
    uploaded_slot_imgs: List[Image.Image] = []
    if replace_imgs:
        img_files = st.file_uploader(
            "อัปโหลดรูปภาพใหม่สำหรับสล็อตภาพประกอบ (เลือกได้หลายรูป)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="clone_slot_img_files",
        )
        if img_files:
            uploaded_slot_imgs = [Image.open(f).convert("RGBA") for f in img_files]

    scan_tag = f"{uploaded_file.name}:{len(raw_bytes)}:{src_img.size}:{bool(replace_imgs and uploaded_slot_imgs)}:{reanalyze_counter}"
    if is_no_ai_mode and (force_reanalyze or st.session_state.get("clone_auto_scanned_for") != scan_tag):
        scanned_layout = scan_detected_elements_layout(src_img)
        if scanned_layout.get("items"):
            st.session_state["clone_layout"] = scanned_layout
            st.session_state["clone_clean_tpl"] = erase_slots_and_images(
                src_img,
                scanned_layout,
                erase_images=bool(replace_imgs and uploaded_slot_imgs),
            )
            st.session_state["clone_auto_scanned_for"] = scan_tag

    scan_strategy = "auto_scan_elements"
    grid_rows = 4
    grid_cols = 5
    blank_raw = "2, 4"
    grid_ymin = 240.0
    grid_xmin = 120.0
    grid_ymax = 880.0
    grid_xmax = 880.0
    no_ai_prob_mode = "sequence"
    no_ai_min_val = 1
    no_ai_max_val = 30
    no_ai_step = 1
    no_ai_offset_x = 0
    no_ai_offset_y = 0
    no_ai_font_scale = 1.0

    if is_no_ai_mode:
        st.markdown("#### ปรับแต่งผลสแกน / กติกาการสุ่มโจทย์ (ไม่ใช้ AI)")
        scan_strategy = st.selectbox(
            "วิธีหาจุดสล็อต",
            [
                "auto_scan_elements (สแกนชิ้นส่วนจริงในภาพอัตโนมัติ)",
                "exact_row_scan (สแกนแถว+ช่องตามจำนวนแถว/ช่อง)",
                "manual_grid (กำหนดกรอบตารางเอง)",
            ],
            index=0,
            key="noai_scan_strategy",
        )
        g1, g2, g3 = st.columns(3)
        with g1:
            grid_rows = int(st.number_input("จำนวนแถว (Rows)", min_value=1, max_value=15, value=4, key="noai_rows"))
        with g2:
            grid_cols = int(st.number_input("จำนวนช่องต่อแถว (Cols)", min_value=1, max_value=10, value=5, key="noai_cols"))
        with g3:
            blank_raw = st.text_input("ตำแหน่งช่องว่าง (เริ่มที่ 1)", value="2, 4", key="noai_blanks")

        if scan_strategy == "manual_grid (กำหนดกรอบตารางเอง)":
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                grid_ymin = float(st.number_input("ขอบบนตาราง (0-1000)", min_value=0.0, max_value=950.0, value=240.0, step=10.0, key="noai_ymin"))
            with p2:
                grid_xmin = float(st.number_input("ขอบซ้ายตาราง (0-1000)", min_value=0.0, max_value=950.0, value=120.0, step=10.0, key="noai_xmin"))
            with p3:
                grid_ymax = float(st.number_input("ขอบล่างตาราง (0-1000)", min_value=50.0, max_value=1000.0, value=880.0, step=10.0, key="noai_ymax"))
            with p4:
                grid_xmax = float(st.number_input("ขอบขวาตาราง (0-1000)", min_value=50.0, max_value=1000.0, value=880.0, step=10.0, key="noai_xmax"))

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            no_ai_prob_mode = st.selectbox("รูปแบบโจทย์", ["sequence", "addition", "subtraction"], index=0, key="noai_mode")
        with m2:
            no_ai_min_val = int(st.number_input("ค่าต่ำสุด", min_value=0, max_value=999, value=1, key="noai_min"))
        with m3:
            no_ai_max_val = int(st.number_input("ค่าสูงสุด", min_value=1, max_value=999, value=30, key="noai_max"))
        with m4:
            no_ai_step = int(st.number_input("ระยะห่างลำดับ (Step)", min_value=-20, max_value=20, value=1, key="noai_step"))

        o1, o2, o3 = st.columns(3)
        with o1:
            no_ai_offset_x = int(st.slider("ขยับแกน X (px)", min_value=-80, max_value=80, value=0, step=2, key="noai_off_x"))
        with o2:
            no_ai_offset_y = int(st.slider("ขยับแกน Y (px)", min_value=-80, max_value=80, value=0, step=2, key="noai_off_y"))
        with o3:
            no_ai_font_scale = float(st.slider("สเกลขนาดตัวเลข", min_value=0.6, max_value=1.6, value=1.0, step=0.05, key="noai_fscale"))

    analyze_btn_label = (
        "1. สแกนหาจุดและสร้างแม่แบบใหม่ (ไม่ใช้ AI)"
        if is_no_ai_mode
        else "1. วิเคราะห์กรอบสล็อตและสร้างแม่แบบ"
    )
    if st.button(analyze_btn_label, key="btn_clone_analyze"):
        try:
            st.session_state.pop("clone_layout", None)
            st.session_state.pop("clone_clean_tpl", None)
            st.session_state.pop("clone_rendered_pages", None)
            st.session_state.pop("clone_pdf_bytes", None)
            if is_no_ai_mode:
                parsed_blanks = _parse_blank_indices(blank_raw, max(1, grid_cols))
                if scan_strategy.startswith("auto_scan_elements"):
                    layout = scan_detected_elements_layout(src_img)
                elif scan_strategy.startswith("exact_row_scan"):
                    layout = scan_worksheet_slots_exact(
                        src_img,
                        expected_rows=grid_rows,
                        expected_slots_per_row=grid_cols,
                        blank_indices=parsed_blanks,
                    )
                else:
                    layout = build_grid_slot_layout(
                        rows=grid_rows,
                        cols_per_row=grid_cols,
                        grid_box_norm=(grid_ymin, grid_xmin, max(grid_ymin + 20.0, grid_ymax), max(grid_xmin + 20.0, grid_xmax)),
                        blank_indices=parsed_blanks,
                        has_image_slot_per_row=bool(replace_imgs),
                    )
                clean_tpl = erase_slots_and_images(
                    src_img,
                    layout,
                    erase_images=bool(replace_imgs and uploaded_slot_imgs),
                )
                st.session_state["clone_layout"] = layout
                st.session_state["clone_clean_tpl"] = clean_tpl
                st.rerun()
            else:
                if not api_key:
                    st.error("กรุณากรอก Gemini API Key ก่อน")
                else:
                    with st.spinner("กำลังให้ Gemini Vision วิเคราะห์กรอบสล็อต..."):
                        layout = analyze_worksheet_layout(
                            src_img,
                            api_key=api_key,
                            model_name=active_model,
                        )
                        clean_tpl = create_clean_template(
                            src_img,
                            layout,
                            erase_image_slots=bool(replace_imgs and uploaded_slot_imgs),
                        )
                        st.session_state["clone_layout"] = layout
                        st.session_state["clone_clean_tpl"] = clean_tpl
                        st.rerun()
        except Exception as e:
            st.error(f"วิเคราะห์ใบงานไม่สำเร็จ: {e}")

    layout = st.session_state.get("clone_layout")
    clean_tpl = st.session_state.get("clone_clean_tpl")

    if layout and clean_tpl:
        st.success(
            f"ตรวจพบโจทย์ {len(layout.get('items', []))} ข้อ | ประเภท: {layout.get('worksheet_type', '-')}"
        )
        st.image(clean_tpl, caption="แม่แบบที่ลบเฉพาะจุดที่ต้องการเปลี่ยนแล้ว", width=360)

        show_boxes_key = "clone_show_debug_boxes"
        if show_boxes_key not in st.session_state:
            st.session_state[show_boxes_key] = False

        if st.button("🔍 แสดง/ซ่อนกรอบสล็อตบนภาพ", key="btn_toggle_slot_boxes"):
            st.session_state[show_boxes_key] = not st.session_state[show_boxes_key]

        if st.session_state[show_boxes_key]:
            debug_img = draw_debug_slots(src_img, layout) if is_no_ai_mode else _draw_layout_debug_boxes(src_img, layout)
            st.image(
                debug_img,
                caption="กรอบสล็อต (ฟ้า = ตัวเลขเดิม, ส้ม = ช่องว่าง, ม่วง = สล็อตภาพประกอบ, เขียว = กล่องโจทย์)",
                width=420,
            )

        col1, col2 = st.columns(2)
        with col1:
            num_pages = st.number_input("จำนวนหน้าใบงานใหม่", min_value=1, max_value=30, value=5, key="clone_num_pages")
        with col2:
            include_ans_key = st.checkbox("สร้างหน้าเฉลย (Answer Key) ต่อท้าย", value=True, key="clone_inc_key")

        extra_inst = st.text_input(
            "คำสั่งเพิ่มเติมสำหรับโจทย์ใหม่ (เช่น เปลี่ยนเป็นตัวเลขไม่เกิน 50 หรือเว้นช่องว่างแบบอื่น)",
            key="clone_extra_inst",
        )

        if st.button("2. สร้างชุดใบงานใหม่ & Export PDF", type="primary", key="btn_clone_generate"):
            try:
                st.session_state.pop("clone_rendered_pages", None)
                st.session_state.pop("clone_pdf_bytes", None)
                with st.spinner("กำลังเจนโจทย์ใหม่และวาดลงกรอบสล็อต..."):
                    active_slot_imgs = uploaded_slot_imgs if (replace_imgs and uploaded_slot_imgs) else None

                    if is_no_ai_mode:
                        pages_probs = generate_problems_no_ai(
                            layout_data=layout,
                            num_pages=int(num_pages),
                            mode=no_ai_prob_mode,
                            min_val=no_ai_min_val,
                            max_val=max(no_ai_min_val, no_ai_max_val),
                            step=no_ai_step,
                        )
                        rendered_pages = [
                            render_page_no_ai(
                                clean_template=clean_tpl,
                                layout_data=layout,
                                page_probs=p_probs,
                                is_answer_key=False,
                                slot_images=active_slot_imgs,
                                offset_x=no_ai_offset_x,
                                offset_y=no_ai_offset_y,
                                font_scale=no_ai_font_scale,
                            )
                            for p_probs in pages_probs
                        ]
                        if include_ans_key:
                            for p_probs in pages_probs:
                                rendered_pages.append(
                                    render_page_no_ai(
                                        clean_template=clean_tpl,
                                        layout_data=layout,
                                        page_probs=p_probs,
                                        is_answer_key=True,
                                        slot_images=active_slot_imgs,
                                        offset_x=no_ai_offset_x,
                                        offset_y=no_ai_offset_y,
                                        font_scale=no_ai_font_scale,
                                    )
                                )
                        pdf_bytes = pages_to_us_letter_pdf(rendered_pages, dpi=200)
                    else:
                        if not api_key:
                            st.error("กรุณากรอก Gemini API Key ก่อนใช้งานโหมด AI")
                            return
                        pages_probs = generate_cloned_problems(
                            layout_data=layout,
                            num_pages=int(num_pages),
                            api_key=api_key,
                            custom_instruction=extra_inst,
                            model_name=active_model,
                        )
                        rendered_pages = []
                        for idx, p_probs in enumerate(pages_probs, start=1):
                            rendered_pages.append(
                                render_cloned_page(
                                    clean_template=clean_tpl,
                                    layout_data=layout,
                                    page_problems=p_probs,
                                    is_answer_key=False,
                                    page_label=f"Page {idx}",
                                    slot_images=active_slot_imgs,
                                )
                            )
                        if include_ans_key:
                            for idx, p_probs in enumerate(pages_probs, start=1):
                                rendered_pages.append(
                                    render_cloned_page(
                                        clean_template=clean_tpl,
                                        layout_data=layout,
                                        page_problems=p_probs,
                                        is_answer_key=True,
                                        page_label=f"Answer Key - Page {idx}",
                                        slot_images=active_slot_imgs,
                                    )
                                )
                        pdf_bytes = export_cloned_pdf(rendered_pages, dpi=200)

                    st.session_state["clone_rendered_pages"] = rendered_pages
                    st.session_state["clone_pdf_bytes"] = pdf_bytes
                    st.session_state["clone_pages_probs"] = pages_probs
            except Exception as e:
                st.error(f"สร้างชุดใบงานใหม่ไม่สำเร็จ: {e}")

    if st.session_state.get("clone_pdf_bytes"):
        st.download_button(
            label="ดาวน์โหลดไฟล์ PDF (US Letter 8.5\" x 11\")",
            data=st.session_state["clone_pdf_bytes"],
            file_name="cloned_worksheet_pack.pdf",
            mime="application/pdf",
            type="primary",
        )
        preview_list = st.session_state.get("clone_rendered_pages", [])
        if preview_list:
            st.image(preview_list[0], caption="ตัวอย่างหน้าแรกที่สร้างเสร็จ", width=360)


def render_qa_audit_ui(
    api_key: str,
    pages_items: Optional[List[List[Dict[str, str]]]] = None,
    sample_images: Optional[List[Image.Image]] = None,
    title: str = "",
    description: str = "",
    grade_level: str = "",
) -> None:
    st.subheader("QA & Sales Audit (ตรวจคุณภาพและวิเคราะห์ความพร้อมขาย)")

    items_to_check = pages_items or st.session_state.get("clone_pages_probs") or []
    imgs_to_check = sample_images or st.session_state.get("clone_rendered_pages") or []

    if st.button("เริ่มตรวจสอบคุณภาพทั้งหมด", type="primary", key="btn_run_qa_audit"):
        rule_res = audit_problems_rule_based(items_to_check) if items_to_check else {
            "rule_score": 100,
            "total_problems": 0,
            "checked_math": 0,
            "math_errors": 0,
            "duplicate_count": 0,
            "issues": [],
        }
        img_issues = audit_images_rule_based(imgs_to_check) if imgs_to_check else []

        ai_res = None
        if api_key:
            try:
                with st.spinner("กำลังตรวจสมการ ตัวเลขซ้ำ คุณภาพภาพ และประเมินความน่าขายด้วย AI..."):
                    ai_res = audit_with_gemini(
                        api_key=api_key,
                        title=title,
                        description=description,
                        grade_level=grade_level,
                        num_pages=len(imgs_to_check) or len(items_to_check),
                        sample_images=imgs_to_check[:3],
                        rule_summary={**rule_res, "image_issues": img_issues},
                    )
            except Exception as e:
                st.warning(f"ตรวจด้วย AI ไม่สำเร็จ (แสดงผลตรวจกฎอัตโนมัติแทน): {e}")

        st.session_state["qa_rule_res"] = rule_res
        st.session_state["qa_img_issues"] = img_issues
        st.session_state["qa_ai_res"] = ai_res

    rule_res = st.session_state.get("qa_rule_res")
    if not rule_res:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("คะแนนตรวจกฎ (Rule Score)", f"{rule_res.get('rule_score', 0)}/100")
    c2.metric("ตรวจสมการคณิตศาสตร์", rule_res.get("checked_math", 0))
    c3.metric("เฉลยคลาดเคลื่อน", rule_res.get("math_errors", 0))
    c4.metric("โจทย์ซ้ำกัน", rule_res.get("duplicate_count", 0))

    all_rule_issues = list(rule_res.get("issues", [])) + list(st.session_state.get("qa_img_issues", []))
    if all_rule_issues:
        st.markdown("### รายการข้อบกพร่องที่ตรวจพบจากระบบ")
        for iss in all_rule_issues:
            icon = "🔴" if iss.get("severity") == "error" else "🟡"
            st.write(f"{icon} **[{iss.get('location')}]** {iss.get('message')}")
    else:
        st.success("ไม่พบข้อบกพร่องจากการตรวจกฎอัตโนมัติ!")

    ai_res = st.session_state.get("qa_ai_res")
    if ai_res:
        st.markdown("### การประเมินความพร้อมวางขายโดย AI")
        m1, m2 = st.columns(2)
        m1.metric("คะแนนความน่าขาย (Sellability)", f"{ai_res.get('sellability_score', 0)}/100")
        m2.metric("ราคาแนะนำ (Suggested Price)", ai_res.get("suggested_price_usd", "$3.00"))
        st.info(f"**สถานะ:** {ai_res.get('readiness_verdict', '-')}")

        for d in ai_res.get("defects_to_fix", []):
            st.warning(f"**[{d.get('severity', 'medium').upper()}]** {d.get('issue')} -> *วิธีแก้: {d.get('fix_action')}*")
