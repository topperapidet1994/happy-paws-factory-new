import base64
import copy
import inspect
import io
import json
import math
import os
import random
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(
    page_title="Happy Paws Learning — Worksheet Studio",
    page_icon="🐾",
    layout="wide",
)

import worksheet_generator as wg
from gemini_studio_qa import (
    LATEST_GEMINI_MODEL,
    CoverDesignPlan,
    ListingDesignPlan,
    generate_creative_math_pack_with_gemini,
    generate_gemini_cover_and_listing,
    test_and_cache_gemini_connection,
    verify_worksheet_packet,
)
from studio_pro_features import (
    save_logo_persistently,
    load_logo_persistently,
    clear_logo_persistently,
    generate_real_cover_with_gemini,
    render_single_page_tpt_listing_ui,
    ai_edit_page_items,
    render_clone_worksheet_ui,
    render_qa_audit_ui,
)

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as rl_canvas
except Exception:
    letter = None
    rl_canvas = None


class GitHubImageManager:
    """จัดการไฟล์ภาพบน GitHub Repository ผ่าน GitHub Contents API (ใช้ urllib ในตัว Python)"""

    def __init__(self, token: str, repo: str, branch: str = "main", base_folder: str = "assets/animals"):
        self.token = (token or "").strip()
        self.repo = (repo or "").strip()
        self.branch = (branch or "main").strip()
        self.base_folder = (base_folder or "").strip("/")
        self.api_base = f"https://api.github.com/repos/{self.repo}/contents"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "HappyPaws-WorksheetStudio",
        }

    def _request_json(self, method: str, url: str, payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GitHub API error {e.code}: {body}") from e

    def list_files(self, folder: str | None = None) -> list[dict]:
        target_dir = (self.base_folder if folder is None else folder).strip("/")
        base_url = f"{self.api_base}/{target_dir}" if target_dir else self.api_base
        query = urllib.parse.urlencode({"ref": self.branch})
        status, data = self._request_json("GET", f"{base_url}?{query}")
        if status == 404 or not isinstance(data, list):
            return []
        return [item for item in data if item.get("type") == "file"]

    def search_files(self, keyword: str, folder: str | None = None) -> list[dict]:
        kw = (keyword or "").strip().lower()
        files = self.list_files(folder)
        if not kw:
            return files
        return [
            f
            for f in files
            if kw in str(f.get("name", "")).lower() or kw in str(f.get("path", "")).lower()
        ]

    def _get_file_sha(self, file_path: str) -> str | None:
        clean_path = file_path.strip("/")
        query = urllib.parse.urlencode({"ref": self.branch})
        status, data = self._request_json("GET", f"{self.api_base}/{clean_path}?{query}")
        if status == 404 or not isinstance(data, dict):
            return None
        return data.get("sha")

    def upload_file(
        self,
        filename: str,
        file_bytes: bytes,
        folder: str | None = None,
        message: str | None = None,
    ) -> dict:
        target_dir = (self.base_folder if folder is None else folder).strip("/")
        clean_name = filename.strip().lstrip("/")
        path = f"{target_dir}/{clean_name}" if target_dir else clean_name
        sha = self._get_file_sha(path)

        payload: dict = {
            "message": message or f"Upload/update image: {clean_name}",
            "content": base64.b64encode(file_bytes).decode("utf-8"),
            "branch": self.branch,
        }
        if sha:
            payload["sha"] = sha

        _, data = self._request_json("PUT", f"{self.api_base}/{path}", payload=payload)
        return data or {}

    def delete_file(self, file_path: str, message: str | None = None) -> bool:
        clean_path = file_path.strip("/")
        sha = self._get_file_sha(clean_path)
        if not sha:
            return False

        payload = {
            "message": message or f"Delete image: {clean_path}",
            "sha": sha,
            "branch": self.branch,
        }
        self._request_json("DELETE", f"{self.api_base}/{clean_path}", payload=payload)
        return True

    def delete_folder(self, folder: str | None = None) -> int:
        files = self.list_files(folder)
        deleted_count = 0
        for f in files:
            fpath = f.get("path")
            if fpath and self.delete_file(fpath, message=f"Delete folder item: {fpath}"):
                deleted_count += 1
        return deleted_count


def _wg(name: str, fallback=None):
    return getattr(wg, name, fallback)


@dataclass
class _FallbackPage:
    page_num: int = 1
    title: str = "US Math Worksheet"
    instruction: str = "Solve each problem carefully."
    format_kind: str = "add_row"
    layout_id: int = 0
    accent_hex: str = "#1E3A8A"
    tint_hex: str = "#EFF6FF"
    badge_src: tuple[str, str | None] = ("cat", None)
    items: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


@dataclass
class _FallbackConfig:
    grade_level: str = "Kindergarten (Ages 5-6)"
    subject: str = "Math"
    topic_choice: str = "ALL_IN_GRADE"
    custom_topic: str = ""
    difficulty: str = "Medium"
    selected_topics: list[str] = field(default_factory=list)
    selected_categories: list[str] = field(default_factory=list)
    total_pages: int = 25
    seed: int = 2026
    variant_offset: int = 0
    topic_order_mode: str = "Varied Every Page"
    include_answer_key: bool = True
    frame_style: str = "Auto (Varied)"
    font_choice: str = "Auto (Default)"


GRADE_LEVELS = _wg(
    "GRADE_LEVELS",
    {
        "Pre-K (Ages 3-4)": {"min_n": 1, "max_n": 5, "max_add": 5, "grade_tag": "Pre-K"},
        "Kindergarten (Ages 5-6)": {"min_n": 1, "max_n": 10, "max_add": 10, "grade_tag": "Kindergarten"},
        "Grade 1 (Ages 6-7)": {"min_n": 1, "max_n": 15, "max_add": 15, "grade_tag": "Grade 1"},
        "Grade 2 (Ages 7-8)": {"min_n": 2, "max_n": 20, "max_add": 20, "grade_tag": "Grade 2"},
        "Grade 3 (Ages 8-9)": {"min_n": 3, "max_n": 25, "max_add": 25, "grade_tag": "Grade 3"},
    },
)
DIFFICULTY_PROFILES = _wg(
    "DIFFICULTY_PROFILES",
    {
        "Easy": {"label": "Easy", "scale": 0.7},
        "Medium": {"label": "Medium", "scale": 1.0},
        "Challenge": {"label": "Challenge", "scale": 1.25},
    },
)
FRAME_OPTIONS = _wg(
    "FRAME_OPTIONS",
    {
        "Auto (Varied)": -1,
        "Rounded Frame": 0,
        "Double Dashed Frame": 1,
        "Pill Frame": 2,
        "Top-Bottom Bar Frame": 3,
        "Starburst Corner Frame": 4,
        "Scallop Ribbon Frame": 5,
        "Notebook Stitch Frame": 6,
        "Polka Border Frame": 7,
        "Dotted Pastel Frame": 8,
    },
)
WorksheetConfig = _wg("WorksheetConfig", _FallbackConfig)


def _generate_fresh_seed() -> int:
    return random.SystemRandom().randint(100000, 9999999)


def _topic_cycle_key(
    grade_level: str,
    topic_choice: str,
    custom_topic: str,
    selected_topics: list[str] | tuple[str, ...],
) -> tuple:
    return (
        str(grade_level),
        str(topic_choice),
        str(custom_topic or "").strip().lower(),
        tuple(selected_topics or ()),
    )


def _get_variant_offset(cycle_key: tuple) -> int:
    offsets = st.session_state.setdefault("topic_variant_offsets", {})
    return int(offsets.get(cycle_key, 0))


def _advance_variant_offset(cycle_key: tuple, step: int = 1) -> int:
    offsets = st.session_state.setdefault("topic_variant_offsets", {})
    cur = int(offsets.get(cycle_key, 0))
    nxt = cur + max(1, int(step))
    offsets[cycle_key] = nxt
    return nxt


def _fallback_get_topics_for_grade(grade_level: str) -> dict[str, tuple[str, str, str]]:
    grade_topics = _wg("GRADE_TOPICS", {})
    if isinstance(grade_topics, dict) and grade_level in grade_topics:
        return dict(grade_topics[grade_level])
    topics_all = _wg("TOPICS", {})
    if isinstance(topics_all, dict) and topics_all:
        return dict(topics_all)
    return {
        "t_add": ("Add Within 10 (K.OA.A.2)", "Solve each addition problem.", "add_row"),
        "t_sub": ("Subtract Within 10 (K.OA.A.2)", "Solve each subtraction problem.", "sub_row"),
    }


def _fallback_discover_fonts(extra_font_path=None) -> dict[str, str]:
    out: dict[str, str] = {}
    if extra_font_path and Path(extra_font_path).exists():
        p = Path(extra_font_path)
        out[f"✨ {p.stem}"] = str(p)
    return out


def _fallback_scan_images(extra_category_dirs=None) -> dict[str, list[Path]]:
    cats: dict[str, list[Path]] = {}
    for base_d in [Path("assets"), Path("images")]:
        if base_d.exists() and base_d.is_dir():
            imgs = [p for p in sorted(base_d.rglob("*")) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
            if imgs:
                cats[base_d.name.title()] = imgs
    if extra_category_dirs:
        for cat_name, folder in extra_category_dirs.items():
            fp = Path(folder)
            if fp.exists() and fp.is_dir():
                imgs = [p for p in sorted(fp.rglob("*")) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
                if imgs:
                    cats[cat_name] = imgs
    return cats


def _fallback_generate_packet_data(cfg, categories_map):
    g_info = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])
    max_n = int(g_info.get("max_add", g_info.get("max_n", 10)))
    topic_map = _fallback_get_topics_for_grade(cfg.grade_level)
    t_keys = list(cfg.selected_topics) if getattr(cfg, "selected_topics", None) else list(topic_map.keys())
    if not t_keys:
        t_keys = list(topic_map.keys())

    v_offset = int(getattr(cfg, "variant_offset", 0) or 0)
    seed_val = int(getattr(cfg, "seed", _generate_fresh_seed()))
    rng = random.Random(seed_val + v_offset * 7919)
    accents = ["#1E3A8A", "#0F766E", "#B45309", "#7E22CE", "#BE123C"]
    pages_out = []
    n_pages = max(1, int(getattr(cfg, "total_pages", 25)))
    order_mode = str(getattr(cfg, "topic_order_mode", "Varied Every Page"))
    is_custom = getattr(cfg, "topic_choice", "") == "CUSTOM_TOPIC" and bool(str(getattr(cfg, "custom_topic", "")).strip())
    custom_title = str(getattr(cfg, "custom_topic", "")).strip()

    pool_imgs: list[tuple[str, str]] = []
    sel_cats = getattr(cfg, "selected_categories", None) or list(categories_map.keys())
    for cname in sel_cats:
        for ip in categories_map.get(cname, []):
            pool_imgs.append((cname, str(ip)))
    if not pool_imgs:
        for cname, ilist in categories_map.items():
            for ip in ilist:
                pool_imgs.append((cname, str(ip)))

    for p_idx in range(n_pages):
        rotated_p = p_idx + v_offset
        if order_mode == "Grouped by Topic":
            grp_size = max(1, math.ceil(n_pages / max(1, len(t_keys))))
            tk = t_keys[min(len(t_keys) - 1, (rotated_p % max(1, n_pages)) // grp_size)]
        else:
            tk = t_keys[rotated_p % len(t_keys)]

        t_title, t_inst, f_kind = topic_map.get(tk, ("US Math Practice", "Solve each problem.", "add_row"))
        if is_custom:
            t_title = custom_title
            t_inst = f"Practice {custom_title} and show your work."
            if "sub" in custom_title.lower() or "minus" in custom_title.lower() or "-" in custom_title:
                f_kind = "sub_row"
            else:
                f_kind = "add_row"

        items = []
        used_sigs = set()
        for q_i in range(1, 11):
            chosen_src = rng.choice(pool_imgs) if pool_imgs else ("cat", None)
            it = {"idx": q_i, "src": chosen_src, "op_sym": "+", "left_n": 1, "right_n": 1, "answer": "2"}
            for _ in range(80):
                if f_kind == "sub_row":
                    hi = rng.randint(3, max(4, max_n))
                    lo = rng.randint(1, max(1, hi - 1))
                    it = {"idx": q_i, "src": chosen_src, "op_sym": "-", "left_n": hi, "right_n": lo, "answer": str(hi - lo)}
                else:
                    a = rng.randint(1, max(1, max_n - 1))
                    b = rng.randint(1, max(1, max_n - a))
                    it = {"idx": q_i, "src": chosen_src, "op_sym": "+", "left_n": a, "right_n": b, "answer": str(a + b)}
                sig = f"{f_kind}:{it.get('op_sym')}:{it.get('left_n')}:{it.get('right_n')}"
                if sig not in used_sigs:
                    used_sigs.add(sig)
                    break
            items.append(it)

        pages_out.append(
            _FallbackPage(
                page_num=p_idx + 1,
                title=t_title,
                instruction=t_inst,
                format_kind=f_kind,
                layout_id=(rotated_p + rng.randint(0, 8)) % 9,
                accent_hex=accents[rotated_p % len(accents)],
                badge_src=rng.choice(pool_imgs) if pool_imgs else ("cat", None),
                items=items,
                extra={"variant_offset": v_offset},
            )
        )
    return pages_out


def _fallback_render_pdf(pages, cfg, custom_font_path=None, page_subset=None, include_answer_key=True) -> bytes:
    if not rl_canvas or not letter:
        return b""
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    subset_set = set(page_subset) if page_subset else None

    target_pages = [p for p in pages if (subset_set is None or getattr(p, "page_num", 0) in subset_set)]
    for p in target_pages:
        c.setFont("Helvetica-Bold", 15)
        c.drawString(48, h - 54, f"Page {getattr(p, 'page_num', 1)}: {getattr(p, 'title', 'Worksheet')}")
        c.setFont("Helvetica", 11)
        c.drawString(48, h - 74, str(getattr(p, 'instruction', "")))
        y = h - 108
        for idx, it in enumerate(getattr(p, "items", []), start=1):
            eq = f"{it.get('left_n', '')} {it.get('op_sym', '+')} {it.get('right_n', '')} ="
            c.setFont("Helvetica-Bold", 12)
            c.drawString(56, y, f"{idx}.  {eq}  [   ]")
            y -= 34
            if y < 70:
                break
        c.showPage()

    if include_answer_key and not subset_set:
        for p in target_pages:
            c.setFont("Helvetica-Bold", 15)
            c.drawString(48, h - 54, f"[ANSWER KEY] Page {getattr(p, 'page_num', 1)}: {getattr(p, 'title', 'Worksheet')}")
            y = h - 96
            for idx, it in enumerate(getattr(p, "items", []), start=1):
                eq = f"{it.get('left_n', '')} {it.get('op_sym', '+')} {it.get('right_n', '')} ="
                c.setFont("Helvetica-Bold", 12)
                c.drawString(56, y, f"{idx}.  {eq}  {it.get('answer', '')}")
                y -= 32
                if y < 70:
                    break
            c.showPage()

    c.save()
    return buf.getvalue()


def _fallback_rebind(page, categories_map, selected_categories, seed_salt=2026):
    rng = random.Random(int(seed_salt))
    pool = []
    cats = selected_categories or list(categories_map.keys())
    for c in cats:
        for p in categories_map.get(c, []):
            pool.append((c, str(p)))
    if not pool:
        for c, plist in categories_map.items():
            for p in plist:
                pool.append((c, str(p)))
    if pool:
        page.badge_src = rng.choice(pool)
        for it in getattr(page, "items", []):
            if isinstance(it, dict):
                it["src"] = rng.choice(pool)
                if "left_src" in it:
                    it["left_src"] = rng.choice(pool)
                if "right_src" in it:
                    it["right_src"] = rng.choice(pool)
    return page


def _fallback_patch(pages, p_target, i_target, act_choice, txt_in, n1_in, n2_in, cfg, categories_map):
    if not pages:
        return pages, "ไม่มีหน้าให้แก้ไข"
    p_idx = max(0, min(len(pages) - 1, int(p_target) - 1))
    pg = pages[p_idx]
    if "หัวข้อ" in act_choice:
        pg.title = txt_in.strip() or pg.title
    elif "คำสั่ง" in act_choice:
        pg.instruction = txt_in.strip() or pg.instruction
    elif "ตัวเลข" in act_choice and getattr(pg, "items", None):
        i_idx = max(0, min(len(pg.items) - 1, int(i_target) - 1))
        it = pg.items[i_idx]
        if pg.format_kind == "sub_row":
            hi, lo = max(int(n1_in), int(n2_in) + 1), int(n2_in)
            it["left_n"], it["right_n"], it["answer"] = hi, lo, str(hi - lo)
        else:
            a, b = int(n1_in), int(n2_in)
            it["left_n"], it["right_n"], it["answer"] = a, b, str(a + b)
    return pages, "อัปเดตเรียบร้อยแล้ว"


TPT_MATH_SUB_AREAS = [
    "Algebra",
    "Algebra 2",
    "Applied Math",
    "Arithmetic",
    "Basic Operations",
    "Calculus",
    "Decimals",
    "Financial Literacy",
    "Fractions",
    "Geometry",
    "Graphing",
    "Math Test Prep",
    "Measurement",
    "Mental Math",
    "Money Math",
    "Numbers",
    "Order of Operations",
    "Place Value",
    "PreCalculus",
    "Statistics",
    "Telling Time",
    "Other (Math)",
]


def _inspect_actual_worksheet_packet(pages: list) -> dict:
    """สแกนใบงานจริงทุกหน้าอย่างละเอียด เพื่อสรุปชนิดโจทย์ หัวข้อจริง รูปแบบเลย์เอาต์ และตัวอย่างโจทย์"""
    kind_counts: dict[str, int] = {}
    actual_titles: list[str] = []
    logizz_styles: list[str] = []
    sample_clues: list[str] = []
    page_breakdowns: list[dict] = []
    total_items = 0

    for idx_p, p in enumerate(pages or [], start=1):
        p_num = int(getattr(p, "page_num", idx_p) or idx_p)
        fkind = str(getattr(p, "format_kind", "") or "add_row").strip()
        kind_counts[fkind] = kind_counts.get(fkind, 0) + 1

        raw_t = str(getattr(p, "title", "") or "").strip()
        clean_t = re.sub(r"\s*\([^)]*\)\s*", "", raw_t).strip()
        clean_t = re.sub(r"\s*-\s*Set\s*#\d+\s*$", "", clean_t, flags=re.I).strip()
        if clean_t and clean_t not in actual_titles:
            actual_titles.append(clean_t)

        inst_t = str(getattr(p, "instruction", "") or "").strip()
        lay_id = getattr(p, "layout_id", 0)

        extra = getattr(p, "extra", None)
        st_name = ""
        if isinstance(extra, dict):
            st_name = str(extra.get("logizz_style") or "").strip()
            if st_name and st_name not in logizz_styles:
                logizz_styles.append(st_name)

        p_items = getattr(p, "items", None) or []
        item_cnt = len(p_items)
        total_items += item_cnt

        first_sample = ""
        last_sample = ""
        for i_pos, it in enumerate(p_items):
            if not isinstance(it, dict):
                continue
            pr = str(it.get("prompt") or it.get("clue") or "").strip()
            if pr and pr not in sample_clues and len(sample_clues) < 6:
                sample_clues.append(pr)

            if "left_n" in it and "right_n" in it:
                op_s = str(it.get("op_sym") or it.get("kind") or "+").strip()
                desc_it = f"{it.get('left_n')} {op_s} {it.get('right_n')} = {it.get('answer', '?')}"
            elif "count" in it:
                src_lbl = it.get("src", ("item", ""))
                src_name = src_lbl[0] if isinstance(src_lbl, (list, tuple)) and src_lbl else "item"
                desc_it = f"{src_name} x{it.get('count')} -> {it.get('answer', '?')}"
            elif pr:
                desc_it = f"{pr} [ans: {it.get('answer', '?')}]"
            elif "tokens" in it and isinstance(it["tokens"], list):
                tok_txt = " ".join(str(v) for _, v in it["tokens"] if str(v).strip())
                desc_it = f"{tok_txt} [ans: {it.get('answer', '?')}]"
            else:
                desc_it = f"Q{i_pos + 1} [ans: {it.get('answer', '?')}]"

            if i_pos == 0:
                first_sample = desc_it
            if i_pos == len(p_items) - 1:
                last_sample = desc_it

        page_breakdowns.append({
            "page_num": p_num,
            "raw_title": raw_t or clean_t or "Math Worksheet",
            "clean_title": clean_t or "Math Worksheet",
            "instruction": inst_t,
            "format_kind": fkind,
            "layout_id": lay_id,
            "logizz_style": st_name,
            "item_count": item_cnt,
            "first_sample": first_sample,
            "last_sample": last_sample,
        })

    return {
        "page_count": len(pages or []),
        "total_items": total_items,
        "kind_counts": kind_counts,
        "actual_titles": actual_titles,
        "logizz_styles": logizz_styles,
        "sample_clues": sample_clues[:6],
        "page_breakdowns": page_breakdowns,
    }


def _analyze_tpt_listing_metadata(cfg, pages: list, listing_plan: ListingDesignPlan | None = None) -> dict:
    """วิเคราะห์ใบงานจริงทุกหน้าอย่างละเอียด แล้วสร้าง Math Sub Areas (สูงสุด 3), Title, Tags และ Description แบบละเอียดยิบ"""
    g_tag = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"]).get("grade_tag", "Kindergarten")
    diff_lbl = str(getattr(cfg, "difficulty", "Medium") or "Medium")
    order_mode = str(getattr(cfg, "topic_order_mode", "Varied Every Page") or "Varied Every Page")
    frame_lbl = str(getattr(cfg, "frame_style", "Auto (Varied)") or "Auto (Varied)")
    font_lbl = str(getattr(cfg, "font_choice", "Auto (Default)") or "Auto (Default)")
    has_ak = bool(getattr(cfg, "include_answer_key", True))
    seed_val = getattr(cfg, "seed", "")

    scan = _inspect_actual_worksheet_packet(pages)
    n_pages = scan["page_count"]
    total_items = scan["total_items"]
    kcounts = scan["kind_counts"]
    actual_titles = scan["actual_titles"]
    logizz_styles = scan["logizz_styles"]
    sample_clues = scan["sample_clues"]
    page_breakdowns = scan["page_breakdowns"]
    joined_titles_lower = " ".join(actual_titles).lower()

    candidates: list[tuple[int, str, str]] = []

    logic_n = kcounts.get("logic_grid", 0)
    ops_n = (
        kcounts.get("add_row", 0)
        + kcounts.get("sub_row", 0)
        + kcounts.get("g3_multi_add", 0)
        + kcounts.get("g3_high_sub", 0)
    )
    num_n = (
        kcounts.get("count_box", 0)
        + kcounts.get("match_num", 0)
        + kcounts.get("prek_spot_count", 0)
        + kcounts.get("g1_tenframe_count", 0)
        + kcounts.get("seq_5_fill2", 0)
        + kcounts.get("prek_neighbor_1_5", 0)
        + kcounts.get("compare_sym", 0)
        + kcounts.get("pick_max", 0)
        + kcounts.get("pick_min", 0)
        + kcounts.get("maze_path", 0)
    )

    if logic_n > 0:
        style_desc = ", ".join(logizz_styles) if logizz_styles else "logic clues"
        candidates.append((
            logic_n * 10 + 25,
            "Mental Math",
            f"พบหน้า logic_grid {logic_n} หน้า ({style_desc}) ที่ฝึกคิดคำนวณและหาค่าตัวเลขในใจจากความสัมพันธ์ของภาพ",
        ))
        candidates.append((
            logic_n * 8 + 12,
            "Arithmetic",
            f"มีการคำนวณผลบวกและค่าตัวเลขจริงในโจทย์ {logic_n} หน้า",
        ))

    if ops_n > 0:
        candidates.append((
            ops_n * 10 + 20,
            "Basic Operations",
            f"พบหน้าโจทย์การคำนวณ/บวกลบ {ops_n} หน้าในชุดใบงานจริง",
        ))
        candidates.append((
            ops_n * 7 + 10,
            "Arithmetic",
            f"ฝึกทักษะเลขคณิตพื้นฐานตามโจทย์จริง {ops_n} หน้า",
        ))

    if num_n > 0:
        candidates.append((
            num_n * 10 + 20,
            "Numbers",
            f"พบหน้าเกี่ยวกับจำนวน/การนับ/ลำดับตัวเลข/เปรียบเทียบ {num_n} หน้าในชุดใบงานจริง",
        ))

    if "place value" in joined_titles_lower or "tens" in joined_titles_lower or "ones" in joined_titles_lower:
        candidates.append((35, "Place Value", "พบหัวข้อเกี่ยวกับค่าประจำหลัก (Place Value / Tens & Ones) ในใบงานจริง"))
    if "time" in joined_titles_lower or "clock" in joined_titles_lower:
        candidates.append((35, "Telling Time", "พบหัวข้อเกี่ยวกับการบอกเวลา (Telling Time) ในใบงานจริง"))
    if "money" in joined_titles_lower or "coin" in joined_titles_lower:
        candidates.append((35, "Money Math", "พบหัวข้อเกี่ยวกับเงินและเหรียญ (Money Math) ในใบงานจริง"))
    if "fraction" in joined_titles_lower:
        candidates.append((35, "Fractions", "พบหัวข้อเกี่ยวกับเศษส่วน (Fractions) ในใบงานจริง"))
    if "geometry" in joined_titles_lower or "shape" in joined_titles_lower:
        candidates.append((35, "Geometry", "พบหัวข้อเกี่ยวกับรูปทรงเรขาคณิต (Geometry) ในใบงานจริง"))
    if "measure" in joined_titles_lower:
        candidates.append((35, "Measurement", "พบหัวข้อเกี่ยวกับการวัด (Measurement) ในใบงานจริง"))
    if "graph" in joined_titles_lower or "tally" in joined_titles_lower:
        candidates.append((35, "Graphing", "พบหัวข้อเกี่ยวกับแผนภูมิ/การนับข้อมูล (Graphing) ในใบงานจริง"))

    if not candidates:
        candidates.append((10, "Arithmetic", f"ชุดใบงานคณิตศาสตร์ระดับ {g_tag} จำนวน {n_pages} หน้า"))

    candidates.sort(key=lambda x: x[0], reverse=True)
    picked_details: list[dict[str, str]] = []
    picked_names: list[str] = []
    for _, sub_name, reason in candidates:
        if sub_name in TPT_MATH_SUB_AREAS and sub_name not in picked_names:
            picked_names.append(sub_name)
            picked_details.append({"subject": sub_name, "reason": reason})
        if len(picked_names) >= 3:
            break

    if len(actual_titles) == 1:
        focus_topic = actual_titles[0]
    elif len(actual_titles) >= 2:
        focus_topic = f"{actual_titles[0]} & {actual_titles[1]}"
    else:
        focus_topic = "Math Practice"
    focus_topic = re.sub(r"\s+", " ", focus_topic).strip()
    auto_title = f"{g_tag} {focus_topic} ({n_pages} Pages, {diff_lbl}) - Printable Math"[:100].strip()

    tags_list = [
        f"{g_tag.lower()} math",
        f"{g_tag.lower()} math worksheets",
        f"{diff_lbl.lower()} math",
        "printable math worksheets",
        "no prep math",
        "answer key included",
        "happy paws learning",
    ]
    for sub_n in picked_names:
        tags_list.append(sub_n.lower())
    for t_name in actual_titles[:6]:
        tags_list.append(t_name.lower()[:40])
    for f_kind in kcounts.keys():
        tags_list.append(f_kind.replace("_", " ").lower()[:40])
    if logic_n > 0:
        tags_list.extend(["logic clues", "picture equations", "number puzzles"])
    if ops_n > 0:
        tags_list.extend(["addition and subtraction", "basic math operations"])
    if num_n > 0:
        tags_list.extend(["number sense", "counting and numbers"])

    dedup_tags: list[str] = []
    for tg in tags_list:
        t_clean = re.sub(r"\s+", " ", tg).strip()
        if t_clean and t_clean not in dedup_tags:
            dedup_tags.append(t_clean)
    auto_tags = ", ".join(dedup_tags[:20])

    format_summary_lines = [
        f"• {fk}: {cnt} page(s) ({round(cnt * 100 / max(1, n_pages), 1)}% of packet)"
        for fk, cnt in sorted(kcounts.items(), key=lambda x: (-x[1], x[0]))
    ]
    format_summary_block = "\n".join(format_summary_lines) if format_summary_lines else "• Standard Math Layout"

    page_detail_lines = []
    for pb in page_breakdowns:
        extra_bits = []
        if pb["logizz_style"]:
            extra_bits.append(f"style={pb['logizz_style']}")
        if pb["layout_id"] is not None:
            extra_bits.append(f"layout={pb['layout_id']}")
        if pb["first_sample"]:
            extra_bits.append(f"start: {pb['first_sample']}")
        if pb["last_sample"] and pb["last_sample"] != pb["first_sample"]:
            extra_bits.append(f"end: {pb['last_sample']}")
        meta_tail = f" [{' | '.join(extra_bits)}]" if extra_bits else ""
        inst_part = f" — Instruction: \"{pb['instruction']}\"" if pb["instruction"] else ""
        page_detail_lines.append(
            f"Page {pb['page_num']}: {pb['clean_title']} ({pb['format_kind']}, {pb['item_count']} problems){inst_part}{meta_tail}"
        )
    page_detail_block = "\n".join(page_detail_lines) if page_detail_lines else "• No worksheet pages detected."

    clue_block = ""
    if sample_clues:
        clue_lines = "\n".join(f"  - {c}" for c in sample_clues)
        clue_block = f"\nSAMPLE CLUES / PROMPTS FROM ACTUAL PAGES:\n{clue_lines}\n"

    ak_line = (
        f"• Complete {n_pages}-Page Answer Key included (matches Page 1–{n_pages} problem-by-problem)"
        if has_ak
        else "• Student worksheet packet (Answer Key disabled in current export)"
    )

    sub_area_summary = ", ".join(picked_names)
    auto_desc = (
        f"====================================================\n"
        f"HAPPY PAWS LEARNING — DETAILED WORKSHEET PACKET GUIDE\n"
        f"====================================================\n"
        f"• Grade Level: {g_tag} ({cfg.grade_level})\n"
        f"• Difficulty Level: {diff_lbl}\n"
        f"• Total Student Pages: {n_pages}\n"
        f"• Total Problems Across Packet: {total_items}\n"
        f"• Page Ordering Mode: {order_mode}\n"
        f"• Visual Frame Style: {frame_lbl} | Font: {font_lbl}\n"
        f"• Packet Seed ID: {seed_val}\n"
        f"• TpT Math Sub Areas (Max 3): {sub_area_summary}\n\n"
        f"PROBLEM FORMAT BREAKDOWN (BY ACTUAL PAGES):\n"
        f"{format_summary_block}\n"
        f"{clue_block}\n"
        f"PAGE-BY-PAGE CONTENTS & PROBLEM DETAILS (PAGES 1–{n_pages}):\n"
        f"{page_detail_block}\n\n"
        f"WHAT IS INCLUDED IN THIS DOWNLOAD:\n"
        f"• {n_pages} Printable US Letter (8.5\" x 11\") Student Worksheet Pages\n"
        f"• {total_items} Practice Items total across all {n_pages} pages\n"
        f"{ak_line}\n"
        f"• Ready-to-print PDF format (No Prep required)\n\n"
        f"CLASSROOM & HOME USE IDEAS:\n"
        f"• Morning work, bell ringers, and daily math warm-ups for {g_tag}\n"
        f"• Math centers, stations, partner work, and small-group intervention\n"
        f"• Early finisher tasks, homework packets, and homeschool practice\n\n"
        f"Thank you for supporting Happy Paws Learning!"
    )

    final_title = (getattr(listing_plan, "title", "") or auto_title).strip()[:100]
    final_tags = (getattr(listing_plan, "tags", "") or auto_tags).strip()
    final_desc = (getattr(listing_plan, "description", "") or auto_desc).strip()

    return {
        "subject_areas": picked_names,
        "analysis": {"details": picked_details, "scan": scan},
        "title": final_title,
        "tags": final_tags,
        "description": final_desc,
    }


def _fallback_listing_kit(cfg, pages):
    meta = _analyze_tpt_listing_metadata(cfg, pages, None)
    return {
        "subject_areas": meta["subject_areas"],
        "title": meta["title"],
        "tags": meta["tags"],
        "description": meta["description"],
    }


def _fallback_zip(full_pdf, preview_pdf, cover_png, preview_pngs, listing_dict, seed_val):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"worksheets_seed_{seed_val}.pdf", full_pdf or b"")
        zf.writestr("tpt_preview_4_pages.pdf", preview_pdf or b"")
        zf.writestr("cover_1x1_square.png", cover_png or b"")
        zf.writestr("tpt_listing.json", json.dumps(listing_dict, ensure_ascii=False, indent=2))
        txt_summary = (
            f"MATH SUB AREAS (Max 3):\n{', '.join(listing_dict.get('subject_areas', []))}\n\n"
            f"TITLE:\n{listing_dict.get('title', '')}\n\n"
            f"TAGS:\n{listing_dict.get('tags', '')}\n\n"
            f"DESCRIPTION:\n{listing_dict.get('description', '')}\n"
        )
        zf.writestr("tpt_listing_copy_paste.txt", txt_summary)
    return buf.getvalue()


get_topics_for_grade = _wg("get_topics_for_grade", _fallback_get_topics_for_grade)
discover_available_fonts = _wg("discover_available_fonts", _fallback_discover_fonts)
scan_categorized_images = _wg("scan_categorized_images", _fallback_scan_images)
rebind_page_to_categories = _wg("rebind_page_to_categories", _fallback_rebind)
_wg_apply_real_patch = _wg("apply_real_patch_to_pages", _fallback_patch)
build_tpt_listing_kit = _wg("build_tpt_listing_kit", _fallback_listing_kit)
build_zip_bundle = _wg("build_zip_bundle", _fallback_zip)
_wg_generate_packet_data = _wg("generate_packet_data")
_wg_render_pdf_from_pages = _wg("render_pdf_from_pages")
select_4_preview_pages = _wg("select_4_preview_pages", lambda pages: [1, 2, 3, 4][: len(pages)])


def apply_real_patch_to_pages(pages, p_target, i_target, act_choice, txt_in, n1_in, n2_in, cfg, categories_map):
    if callable(_wg_apply_real_patch):
        try:
            return _wg_apply_real_patch(
                pages, p_target, i_target, act_choice, txt_in, n1_in, n2_in, cfg, categories_map
            )
        except TypeError:
            try:
                return _wg_apply_real_patch(pages, p_target, i_target, act_choice, txt_in, n1_in, n2_in)
            except Exception:
                pass
        except Exception:
            pass
    return _fallback_patch(pages, p_target, i_target, act_choice, txt_in, n1_in, n2_in, cfg, categories_map)


def _randomize_images_across_pages(pages_list, categories_map, selected_categories, seed_salt: int):
    rng = random.Random(int(seed_salt))
    pool = []
    cats = selected_categories or list(categories_map.keys())
    for c in cats:
        for p in categories_map.get(c, []):
            pool.append((p.stem, str(p)))
    if not pool:
        for c, plist in categories_map.items():
            for p in plist:
                pool.append((p.stem, str(p)))
    if not pool:
        return pages_list

    for p in pages_list:
        rng.shuffle(pool)
        try:
            p.badge_src = pool[0]
        except Exception:
            pass
        for idx_i, it in enumerate(getattr(p, "items", [])):
            if not isinstance(it, dict):
                continue
            s1 = pool[idx_i % len(pool)]
            s2 = pool[(idx_i + 1) % len(pool)]
            s3 = pool[(idx_i + 2) % len(pool)]
            if "src" in it:
                it["src"] = s1
            if "left_src" in it:
                it["left_src"] = s1
            if "right_src" in it:
                it["right_src"] = s1 if getattr(p, "format_kind", "") == "sub_row" else s2
            if getattr(p, "format_kind", "") == "pattern_abc":
                ptype = idx_i % 3
                if ptype == 0:
                    seq, correct = [s1, s2, s1, s2], s1
                elif ptype == 1:
                    seq, correct = [s1, s1, s2, s1], s1
                else:
                    seq, correct = [s1, s2, s2, s1], s2
                choices = [s1, s2, s3]
                rng.shuffle(choices)
                c_idx = choices.index(correct)
                it["seq"] = seq
                it["choices"] = choices
                it["correct_idx"] = c_idx
                it["answer"] = f"{['A', 'B', 'C'][c_idx]} ({str(correct[0])[:8]})"
    return pages_list


def generate_packet_data(cfg, categories_map):
    salt = int(getattr(cfg, "seed", _generate_fresh_seed()))
    v_off = int(getattr(cfg, "variant_offset", 0) or 0)
    res = None
    if callable(_wg_generate_packet_data):
        try:
            sig_params = inspect.signature(_wg_generate_packet_data).parameters
            if "variant_offset" in sig_params:
                res = _wg_generate_packet_data(cfg, categories_map, variant_offset=v_off)
            else:
                res = _wg_generate_packet_data(cfg, categories_map)
        except Exception:
            res = None
    if not res:
        res = _fallback_generate_packet_data(cfg, categories_map)
    return _randomize_images_across_pages(res, categories_map, getattr(cfg, "selected_categories", []), salt + v_off * 101)


def render_pdf_from_pages(pages, cfg, custom_font_path=None, page_subset=None, include_answer_key=True):
    if callable(_wg_render_pdf_from_pages):
        try:
            pdf_b = _wg_render_pdf_from_pages(
                pages,
                cfg,
                custom_font_path=custom_font_path,
                page_subset=page_subset,
                include_answer_key=include_answer_key,
            )
            if pdf_b:
                return pdf_b
        except Exception:
            pass
    return _fallback_render_pdf(
        pages,
        cfg,
        custom_font_path=custom_font_path,
        page_subset=page_subset,
        include_answer_key=include_answer_key,
    )


UPLOAD_TEMP_DIR = Path(tempfile.gettempdir()) / "happy_paws_uploads"
UPLOAD_TEMP_DIR.mkdir(parents=True, exist_ok=True)

PERSISTENT_CAT_ROOT = Path(tempfile.gettempdir()) / "happy_paws_persistent_categories"
PERSISTENT_CAT_ROOT.mkdir(parents=True, exist_ok=True)
PERSISTENT_CAT_META_FILE = PERSISTENT_CAT_ROOT / "categories_meta.json"

PERSISTENT_LOGO_DIR = Path(tempfile.gettempdir()) / "happy_paws_persistent_logo"
PERSISTENT_LOGO_DIR.mkdir(parents=True, exist_ok=True)
PERSISTENT_LOGO_FILE = PERSISTENT_LOGO_DIR / "active_logo.png"

FONT_CACHE_DIR = Path(tempfile.gettempdir()) / "happy_paws_tpt_fonts"
FONT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

PERSIST_STATE_FILE = Path(tempfile.gettempdir()) / "happy_paws_persisted_session.json"

DEFAULT_LOGO_CANDIDATES = [
    Path("31154102_2.jpg"),
    Path("31154102.jpg"),
    Path("assets/31154102_2.jpg"),
    Path("assets/31154102.jpg"),
    Path("assets/happy_paws_logo.png"),
    Path("assets/logo.png"),
    Path("logo.png"),
]

TPT_15_FONTS: list[tuple[str, str]] = [
    ("✨ Fredoka (TpT Cute Rounded)", "Fredoka:wght@700"),
    ("✨ Baloo 2 (TpT Playful Kids)", "Baloo+2:wght@700"),
    ("✨ Nunito (TpT Friendly Clean)", "Nunito:wght@800"),
    ("✨ Quicksand (TpT Soft Modern)", "Quicksand:wght@700"),
    ("✨ Patrick Hand (TpT Handwriting)", "Patrick+Hand"),
    ("✨ Comfortaa (TpT Bubble Round)", "Comfortaa:wght@700"),
    ("✨ Indie Flower (TpT Sketchy Fun)", "Indie+Flower"),
    ("✨ Caveat (TpT Marker Note)", "Caveat:wght@700"),
    ("✨ Chewy (TpT Bold Cartoon)", "Chewy"),
    ("✨ Gloria Hallelujah (TpT Classroom)", "Gloria+Hallelujah"),
    ("✨ Bubblegum Sans (TpT Comic Fun)", "Bubblegum+Sans"),
    ("✨ Shadows Into Light (TpT Neat Print)", "Shadows+Into+Light"),
    ("✨ Luckiest Guy (TpT Bold Display)", "Luckiest+Guy"),
    ("✨ Comic Neue (TpT Friendly Bold)", "Comic+Neue:wght@700"),
    ("✨ Sour Gummy (TpT Sweet Primary)", "Sour+Gummy:wght@700"),
]


def _load_persisted_state() -> dict:
    try:
        if PERSIST_STATE_FILE.exists():
            data = json.loads(PERSIST_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_persisted_state(updates: dict):
    try:
        cur = _load_persisted_state()
        cur.update(updates)
        PERSIST_STATE_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _save_persistent_logo_bytes(raw_bytes: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        PERSISTENT_LOGO_DIR.mkdir(parents=True, exist_ok=True)
        PERSISTENT_LOGO_FILE.write_bytes(bytes(raw_bytes))
        _save_persisted_state({
            "logo_removed": False,
            "logo_b64": base64.b64encode(bytes(raw_bytes)).decode("ascii"),
        })
        gh_mgr = _get_github_manager(folder="assets")
        if gh_mgr is not None:
            try:
                gh_mgr.upload_file("store_logo.png", bytes(raw_bytes), folder="assets", message="Update persistent store logo")
            except Exception:
                pass
        return True
    except Exception:
        return False


def _clear_persistent_logo():
    try:
        if PERSISTENT_LOGO_FILE.exists():
            PERSISTENT_LOGO_FILE.unlink()
    except Exception:
        pass
    _save_persisted_state({
        "logo_removed": True,
        "logo_b64": "",
    })
    gh_mgr = _get_github_manager(folder="assets")
    if gh_mgr is not None:
        try:
            gh_mgr.delete_file("assets/store_logo.png", message="Remove persistent store logo")
        except Exception:
            pass


def _load_persistent_logo_bytes() -> bytes | None:
    persisted = _load_persisted_state()
    if persisted.get("logo_removed") is True:
        return None

    try:
        if PERSISTENT_LOGO_FILE.exists() and PERSISTENT_LOGO_FILE.stat().st_size > 100:
            return PERSISTENT_LOGO_FILE.read_bytes()
    except Exception:
        pass

    b64_str = str(persisted.get("logo_b64") or "").strip()
    if b64_str:
        try:
            decoded = base64.b64decode(b64_str.encode("ascii"))
            if len(decoded) > 100:
                PERSISTENT_LOGO_DIR.mkdir(parents=True, exist_ok=True)
                PERSISTENT_LOGO_FILE.write_bytes(decoded)
                return decoded
        except Exception:
            pass

    gh_mgr = _get_github_manager(folder="assets")
    if gh_mgr is not None:
        try:
            files = gh_mgr.list_files(folder="assets")
            for f_item in files:
                if f_item.get("name") == "store_logo.png" and f_item.get("download_url"):
                    with urllib.request.urlopen(f_item["download_url"], timeout=15) as resp:
                        data = resp.read()
                    if len(data) > 100:
                        PERSISTENT_LOGO_DIR.mkdir(parents=True, exist_ok=True)
                        PERSISTENT_LOGO_FILE.write_bytes(data)
                        _save_persisted_state({"logo_b64": base64.b64encode(data).decode("ascii")})
                        return data
        except Exception:
            pass

    for cand in DEFAULT_LOGO_CANDIDATES:
        try:
            if cand.exists() and cand.is_file():
                data = cand.read_bytes()
                if len(data) > 100:
                    _save_persistent_logo_bytes(data)
                    return data
        except Exception:
            continue

    return None


def _load_persistent_categories_meta() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        if PERSISTENT_CAT_META_FILE.exists():
            raw = json.loads(PERSISTENT_CAT_META_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for cname, dpath in raw.items():
                    dp = Path(str(dpath))
                    dp.mkdir(parents=True, exist_ok=True)
                    out[str(cname)] = str(dp)
    except Exception:
        pass
    for sub in sorted(PERSISTENT_CAT_ROOT.iterdir()) if PERSISTENT_CAT_ROOT.exists() else []:
        if sub.is_dir() and sub.name.startswith("cat_"):
            cname = sub.name[4:].replace("_", " ").strip() or sub.name
            if cname not in out:
                out[cname] = str(sub)
    return out


def _save_persistent_categories_meta(cat_map: dict[str, str]):
    try:
        PERSISTENT_CAT_ROOT.mkdir(parents=True, exist_ok=True)
        PERSISTENT_CAT_META_FILE.write_text(json.dumps(cat_map, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _create_persistent_category(cat_name: str) -> tuple[bool, str]:
    clean_name = re.sub(r"\s+", " ", (cat_name or "").strip())
    if not clean_name:
        return False, "กรุณาพิมพ์ชื่อหมวดหมู่ก่อนกดเพิ่ม"
    meta = _load_persistent_categories_meta()
    if clean_name in meta:
        return True, f"มีหมวดหมู่ '{clean_name}' อยู่แล้ว เลือกอัปโหลดรูปได้เลย"
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", clean_name).strip("_") or "custom"
    folder = PERSISTENT_CAT_ROOT / f"cat_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    meta[clean_name] = str(folder)
    _save_persistent_categories_meta(meta)
    return True, f"เพิ่มหมวดหมู่ '{clean_name}' และบันทึกถาวรเรียบร้อยแล้ว"


def _save_files_to_persistent_category(uploaded_files, cat_name: str) -> int:
    if not uploaded_files or not cat_name:
        return 0
    meta = _load_persistent_categories_meta()
    if cat_name not in meta:
        _create_persistent_category(cat_name)
        meta = _load_persistent_categories_meta()
    target_dir = Path(meta[cat_name])
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_n = 0
    for uf in uploaded_files:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", uf.name)
        dest = target_dir / safe_name
        dest.write_bytes(uf.getvalue())
        saved_n += 1
    return saved_n


def _load_bold_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if font_path and Path(font_path).exists():
        candidates.append(str(font_path))
    for sys_p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]:
        if Path(sys_p).exists():
            candidates.append(sys_p)

    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size=max(16, int(size)))
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font,
    fill=(255, 255, 255),
    stroke_fill=(24, 48, 92),
    stroke_width: int = 5,
):
    x, y = xy
    if stroke_width > 0:
        for dx in range(-stroke_width, stroke_width + 1):
            for dy in range(-stroke_width, stroke_width + 1):
                if dx == 0 and dy == 0:
                    continue
                if dx * dx + dy * dy <= stroke_width * stroke_width + 1:
                    draw.text((x + dx, y + dy), text, font=font, fill=stroke_fill)
    draw.text((x, y), text, font=font, fill=fill)


def _paste_circular_logo(
    canvas: Image.Image,
    logo_bytes: bytes | None,
    cx: int,
    cy: int,
    diameter: int = 98,
    border_rgb: tuple[int, int, int] = (20, 46, 96),
) -> bool:
    if not isinstance(logo_bytes, (bytes, bytearray)) or len(logo_bytes) <= 100:
        return False
    try:
        with Image.open(io.BytesIO(bytes(logo_bytes))) as im:
            rgba = im.convert("RGBA")
        iw, ih = rgba.size
        side = min(iw, ih)
        left = (iw - side) // 2
        top = (ih - side) // 2
        sq = rgba.crop((left, top, left + side, top + side)).resize(
            (diameter, diameter), Image.Resampling.LANCZOS
        )

        mask = Image.new("L", (diameter, diameter), 0)
        mdraw = ImageDraw.Draw(mask)
        mdraw.ellipse([0, 0, diameter - 1, diameter - 1], fill=255)

        badge_bg = Image.new("RGBA", (diameter, diameter), (255, 255, 255, 255))
        badge_bg.paste(sq, (0, 0), sq)
        badge_bg.putalpha(mask)

        x0 = cx - diameter // 2
        y0 = cy - diameter // 2

        shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow_layer)
        sdraw.ellipse([x0 - 4, y0 + 2, x0 + diameter + 4, y0 + diameter + 8], fill=(15, 23, 42, 55))
        sdraw.ellipse(
            [x0 - 5, y0 - 5, x0 + diameter + 5, y0 + diameter + 5],
            fill=(255, 255, 255, 255),
            outline=(*border_rgb, 255),
            width=5,
        )
        canvas.alpha_composite(shadow_layer)
        canvas.alpha_composite(badge_bg, (x0, y0))
        return True
    except Exception:
        return False


def _render_bold_tpt_cover_png(
    cover_plan: CoverDesignPlan,
    preview_pngs: list[tuple[int, bytes]],
    font_path: Path | None = None,
    total_pages_count: int = 25,
    headline_scale: float = 1.15,
    subheadline_scale: float = 1.1,
    size_px: int = 1200,
    logo_bytes: bytes | None = None,
) -> bytes:
    w = h = int(size_px)
    canvas = Image.new("RGBA", (w, h), (222, 245, 255, 255))
    draw = ImageDraw.Draw(canvas)

    top_c = getattr(cover_plan, "bg_top_rgb", None) or (214, 243, 255)
    bot_c = getattr(cover_plan, "bg_bot_rgb", None) or (255, 246, 224)
    acc_c = getattr(cover_plan, "accent_rgb", None) or (20, 110, 150)

    for y in range(h):
        t = y / max(1, h - 1)
        r = int(top_c[0] * (1 - t) + bot_c[0] * t)
        g = int(top_c[1] * (1 - t) + bot_c[1] * t)
        b = int(top_c[2] * (1 - t) + bot_c[2] * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b, 255))

    pad = 32
    draw.rounded_rectangle(
        [pad, pad, w - pad, h - pad],
        radius=46,
        fill=(255, 255, 255, 228),
        outline=(*acc_c, 255),
        width=10,
    )

    h1_size = int(84 * headline_scale)
    h2_size = int(38 * subheadline_scale)
    font_h1 = _load_bold_font(font_path, h1_size)
    font_h2 = _load_bold_font(font_path, h2_size)
    font_noprep = _load_bold_font(font_path, 38)
    font_pages = _load_bold_font(font_path, 42)
    font_brand = _load_bold_font(font_path, 44)

    headline_txt = str(getattr(cover_plan, "headline", "KINDERGARTEN MATH") or "KINDERGARTEN MATH").upper()
    sub_txt = str(getattr(cover_plan, "subheadline", "US Curriculum • Medium") or "US Curriculum • Medium")
    noprep_txt = str(getattr(cover_plan, "badge_text", "NO PREP PRINTABLE") or "NO PREP PRINTABLE").upper()
    pages_txt = f"{int(total_pages_count)} PAGES"
    brand_txt = "Happy Paws Learning"

    while getattr(font_h1, "size", h1_size) > 46:
        bbox = draw.textbbox((0, 0), headline_txt, font=font_h1)
        if (bbox[2] - bbox[0]) <= (w - 150):
            break
        font_h1 = _load_bold_font(font_path, int(getattr(font_h1, "size", h1_size) * 0.9))

    h1_x, h1_y = 70, 50
    _draw_outlined_text(
        draw,
        (h1_x, h1_y),
        headline_txt,
        font=font_h1,
        fill=(255, 214, 46, 255),
        stroke_fill=(20, 46, 96, 255),
        stroke_width=7,
    )
    h1_box = draw.textbbox((h1_x, h1_y), headline_txt, font=font_h1)

    h2_x = 74
    h2_y = int(h1_box[3]) + 16
    _draw_outlined_text(
        draw,
        (h2_x, h2_y),
        sub_txt,
        font=font_h2,
        fill=(255, 255, 255, 255),
        stroke_fill=(30, 68, 122, 255),
        stroke_width=5,
    )
    h2_box = draw.textbbox((h2_x, h2_y), sub_txt, font=font_h2)

    bar_y0 = max(225, int(h2_box[3]) + 16)
    bar_y1 = bar_y0 + 70
    draw.rounded_rectangle(
        [70, bar_y0, 742, bar_y1],
        radius=18,
        fill=(255, 86, 86, 255),
        outline=(255, 255, 255, 255),
        width=5,
    )
    nb = draw.textbbox((0, 0), noprep_txt, font=font_noprep)
    draw.text(
        (70 + (742 - 70 - (nb[2] - nb[0])) // 2, bar_y0 + (bar_y1 - bar_y0 - (nb[3] - nb[1])) // 2 - 3),
        noprep_txt,
        font=font_noprep,
        fill=(255, 255, 255, 255),
    )

    draw.rounded_rectangle(
        [764, bar_y0, w - 70, bar_y1],
        radius=18,
        fill=(22, 163, 74, 255),
        outline=(255, 255, 255, 255),
        width=5,
    )
    pb = draw.textbbox((0, 0), pages_txt, font=font_pages)
    draw.text(
        (764 + ((w - 70) - 764 - (pb[2] - pb[0])) // 2, bar_y0 + (bar_y1 - bar_y0 - (pb[3] - pb[1])) // 2 - 4),
        pages_txt,
        font=font_pages,
        fill=(255, 255, 255, 255),
    )

    footer_x0 = 185
    footer_x1 = w - 185
    footer_y0 = 1024
    footer_y1 = 1144
    footer_w = footer_x1 - footer_x0
    footer_h = footer_y1 - footer_y0

    draw.rounded_rectangle(
        [footer_x0, footer_y0, footer_x1, footer_y1],
        radius=26,
        fill=(255, 252, 240, 248),
        outline=(20, 46, 96, 255),
        width=5,
    )

    logo_diam = 88
    gap_between = 20
    has_raw_logo = isinstance(logo_bytes, (bytes, bytearray)) and len(logo_bytes) > 100

    max_text_w = (footer_w - 60 - (logo_diam + gap_between)) if has_raw_logo else (footer_w - 60)
    while getattr(font_brand, "size", 44) > 26:
        bb = draw.textbbox((0, 0), brand_txt, font=font_brand)
        if (bb[2] - bb[0]) <= max_text_w:
            break
        font_brand = _load_bold_font(font_path, int(getattr(font_brand, "size", 44) * 0.92))

    bb = draw.textbbox((0, 0), brand_txt, font=font_brand)
    brand_w = bb[2] - bb[0]
    brand_h = bb[3] - bb[1]

    if has_raw_logo:
        group_w = brand_w + gap_between + logo_diam
        group_start_x = footer_x0 + (footer_w - group_w) // 2
        brand_x = group_start_x
        brand_y = footer_y0 + (footer_h - brand_h) // 2 - 3
        _draw_outlined_text(
            draw,
            (brand_x, brand_y),
            brand_txt,
            font=font_brand,
            fill=(20, 46, 96, 255),
            stroke_fill=(255, 255, 255, 255),
            stroke_width=4,
        )
        logo_cx = group_start_x + brand_w + gap_between + (logo_diam // 2)
        logo_cy = footer_y0 + footer_h // 2
        _paste_circular_logo(canvas, logo_bytes, cx=logo_cx, cy=logo_cy, diameter=logo_diam)
    else:
        brand_x = footer_x0 + (footer_w - brand_w) // 2
        brand_y = footer_y0 + (footer_h - brand_h) // 2 - 3
        _draw_outlined_text(
            draw,
            (brand_x, brand_y),
            brand_txt,
            font=font_brand,
            fill=(20, 46, 96, 255),
            stroke_fill=(255, 255, 255, 255),
            stroke_width=4,
        )

    letter_ratio = 8.5 / 11.0
    back_h = max(560, min(610, (footer_y0 - 22) - (bar_y1 + 40)))
    back_w = int(back_h * letter_ratio)
    back_y0 = bar_y1 + 36
    back_y1 = back_y0 + back_h

    back_slots = [
        (74, back_y0, 74 + back_w, back_y1, "PAGE 1", 5),
        (w - 74 - back_w, back_y0, w - 74, back_y1, "PAGE 2", 5),
    ]

    for idx, (x0, y0, x1, y1, fallback_lbl, bw) in enumerate(back_slots):
        draw.rounded_rectangle(
            [x0 - 5, y0 + 5, x1 + 5, y1 + 5],
            radius=18,
            fill=(15, 23, 42, 45),
        )
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=16,
            fill=(255, 255, 255, 255),
            outline=(51, 85, 135, 255),
            width=bw,
        )
        placed = False
        if idx < len(preview_pngs):
            try:
                p_im = Image.open(io.BytesIO(preview_pngs[idx][1])).convert("RGBA")
                target_box = p_im.resize((x1 - x0 - 12, y1 - y0 - 12), Image.Resampling.LANCZOS)
                canvas.alpha_composite(target_box, (x0 + 6, y0 + 6))
                placed = True
            except Exception:
                placed = False

        if not placed:
            f_s = _load_bold_font(font_path, 34)
            sb = draw.textbbox((0, 0), fallback_lbl, font=f_s)
            draw.text(
                (x0 + ((x1 - x0) - (sb[2] - sb[0])) // 2, y0 + ((y1 - y0) - (sb[3] - sb[1])) // 2),
                fallback_lbl,
                font=f_s,
                fill=(51, 85, 135, 255),
            )

    hero_h = back_h + 24
    hero_w = int(hero_h * letter_ratio)
    hero_x0 = (w - hero_w) // 2
    hero_x1 = hero_x0 + hero_w
    hero_y0 = back_y0 - 22
    hero_y1 = hero_y0 + hero_h

    draw.rounded_rectangle(
        [hero_x0 - 8, hero_y0 + 10, hero_x1 + 8, hero_y1 + 12],
        radius=22,
        fill=(15, 23, 42, 85),
    )
    draw.rounded_rectangle(
        [hero_x0 - 6, hero_y0 - 6, hero_x1 + 6, hero_y1 + 6],
        radius=20,
        fill=(255, 214, 46, 255),
        outline=(20, 46, 96, 255),
        width=7,
    )

    hero_placed = False
    if len(preview_pngs) >= 3:
        try:
            h_im = Image.open(io.BytesIO(preview_pngs[2][1])).convert("RGBA")
            h_box = h_im.resize((hero_w - 14, hero_h - 14), Image.Resampling.LANCZOS)
            canvas.alpha_composite(h_box, (hero_x0 + 7, hero_y0 + 7))
            hero_placed = True
        except Exception:
            hero_placed = False

    if not hero_placed:
        f_h = _load_bold_font(font_path, 42)
        hb = draw.textbbox((0, 0), "PAGE 3", font=f_h)
        draw.text(
            (hero_x0 + (hero_w - (hb[2] - hb[0])) // 2, hero_y0 + (hero_h - (hb[3] - hb[1])) // 2),
            "PAGE 3",
            font=f_h,
            fill=(20, 46, 96, 255),
        )

    out_buf = io.BytesIO()
    canvas.convert("RGB").save(out_buf, format="PNG")
    return out_buf.getvalue()


def _generate_real_ai_cover_image(
    cfg,
    cover_plan: CoverDesignPlan,
    api_key: str,
    model_name: str,
    custom_prompt: str = "",
    mascot_img_bytes: bytes | None = None,
    font_path: Path | None = None,
    logo_bytes: bytes | None = None,
) -> tuple[bytes | None, str]:
    local_plan = copy.deepcopy(cover_plan)
    if custom_prompt and custom_prompt.strip():
        local_plan.subheadline = custom_prompt.strip()[:48]
    local_plan.source = "Gemini Free Mode (3-Sheet + Happy Paws Learning)"

    preview_list: list[tuple[int, bytes]] = []
    cur_art = st.session_state.get("std_artifacts")
    if isinstance(cur_art, dict) and cur_art.get("preview_pngs"):
        preview_list = list(cur_art["preview_pngs"])[:3]

    pages_now = st.session_state.get("std_pages_data") or []
    pages_cnt = len(pages_now) if pages_now else int(getattr(cfg, "total_pages", 25))
    effective_logo = logo_bytes if logo_bytes is not None else mascot_img_bytes

    rendered_png = _render_bold_tpt_cover_png(
        cover_plan=local_plan,
        preview_pngs=preview_list,
        font_path=font_path,
        total_pages_count=pages_cnt,
        headline_scale=float(st.session_state.get("cover_headline_scale", 1.15)),
        subheadline_scale=float(st.session_state.get("cover_subheadline_scale", 1.1)),
        size_px=1200,
        logo_bytes=effective_logo,
    )
    return rendered_png, f"สร้างภาพปก 1:1 สำเร็จ (Happy Paws Learning + โลโก้มุมล่างขวา • {pages_cnt} PAGES)"


def _ensure_valid_image_bytes(
    raw_bytes,
    fallback_title: str = "KINDERGARTEN MATH",
    fallback_sub: str = "US Curriculum • Medium",
    font_path: Path | None = None,
    logo_bytes: bytes | None = None,
) -> bytes:
    if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > 100:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.verify()
            return bytes(raw_bytes)
        except Exception:
            pass
    return _render_bold_tpt_cover_png(
        CoverDesignPlan(headline=fallback_title, subheadline=fallback_sub),
        preview_pngs=[],
        font_path=font_path,
        logo_bytes=logo_bytes,
    )


def _download_tpt_font_ttf(label: str, css_family: str) -> Path | None:
    try:
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "tpt_font"
        dest = FONT_CACHE_DIR / f"{safe_stem}.ttf"
        if dest.exists() and dest.stat().st_size > 8000:
            return dest

        css_url = f"https://fonts.googleapis.com/css2?family={css_family}&display=swap"
        req = urllib.request.Request(
            css_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 6.1; WOW64; rv:40.0) Gecko/20100101 Firefox/40.0"
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            css_text = resp.read().decode("utf-8", errors="ignore")

        ttf_url = None
        for line in css_text.splitlines():
            if "src:" in line and "https://fonts.gstatic.com/" in line:
                start = line.find("https://fonts.gstatic.com/")
                end = line.find(")", start)
                if start != -1 and end != -1:
                    cand = line[start:end].strip("'\"")
                    if cand:
                        ttf_url = cand
                        break

        if not ttf_url:
            return None

        f_req = urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(f_req, timeout=10) as f_resp:
            content = f_resp.read()
        if len(content) > 8000:
            dest.write_bytes(content)
            return dest
    except Exception:
        return None
    return None


@st.cache_data(show_spinner=False)
def _prepare_tpt_15_fonts_cached() -> dict[str, str]:
    ready: dict[str, str] = {}
    local_fonts = discover_available_fonts()
    local_norm = {
        re.sub(r"[^a-z0-9]+", "", k.lower()): v
        for k, v in local_fonts.items()
    }
    for label, css_fam in TPT_15_FONTS:
        fam_key = re.sub(r"[^a-z0-9]+", "", css_fam.split(":")[0].lower())
        matched = None
        for nk, npath in local_norm.items():
            if fam_key and fam_key in nk and Path(npath).exists():
                matched = npath
                break
        if matched:
            ready[label] = matched
            continue
        dl = _download_tpt_font_ttf(label, css_fam)
        if dl and dl.exists():
            ready[label] = str(dl)
    return ready


def _resolve_font_override(
    font_choice: str,
    custom_font_path: Path | None,
    tpt_ready_map: dict[str, str],
) -> Path | None:
    if custom_font_path and Path(custom_font_path).exists():
        return Path(custom_font_path)
    if font_choice in tpt_ready_map and Path(tpt_ready_map[font_choice]).exists():
        return Path(tpt_ready_map[font_choice])
    for lbl, css_fam in TPT_15_FONTS:
        if lbl == font_choice:
            dl = _download_tpt_font_ttf(lbl, css_fam)
            if dl and dl.exists():
                return dl
    return None


def _save_uploaded_files(uploaded_files, subdir: str) -> list[Path]:
    saved: list[Path] = []
    if not uploaded_files:
        return saved
    target_dir = UPLOAD_TEMP_DIR / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    for uf in uploaded_files:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", uf.name)
        dest = target_dir / safe_name
        dest.write_bytes(uf.getvalue())
        saved.append(dest)
    return saved


def _render_pdf_to_png_bytes_list(
    pdf_bytes: bytes,
    zoom: float = 1.2,
    page_indices: list[int] | None = None,
) -> list[tuple[int, bytes]]:
    if not fitz or not pdf_bytes:
        return []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        return []
    out: list[tuple[int, bytes]] = []
    mat = fitz.Matrix(zoom, zoom)
    total = len(doc)
    indices = page_indices if page_indices is not None else list(range(total))
    for idx in indices:
        if 0 <= idx < total:
            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            out.append((idx + 1, _ensure_valid_image_bytes(pix.tobytes("png"), fallback_title=f"Page {idx + 1}")))
    doc.close()
    return out


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


def _get_github_manager(folder: str = "assets/animals") -> GitHubImageManager | None:
    token = _get_secret("GITHUB_TOKEN", "").strip()
    repo = _get_secret("GITHUB_REPO", "").strip()
    branch = _get_secret("GITHUB_BRANCH", "main").strip() or "main"
    if not token or not repo:
        return None
    return GitHubImageManager(token=token, repo=repo, branch=branch, base_folder=folder)


def _build_safe_config(**kwargs):
    try:
        valid_keys = set(inspect.signature(WorksheetConfig).parameters.keys())
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        cfg_obj = WorksheetConfig(**filtered)
    except Exception:
        cfg_obj = _FallbackConfig()
    for k, v in kwargs.items():
        try:
            setattr(cfg_obj, k, v)
        except Exception:
            pass
    return cfg_obj


def _item_sig(page_kind: str, item: dict) -> str:
    if "count" in item and page_kind in ("count_box", "match_num", "prek_spot_count", "g1_tenframe_count"):
        return f"{page_kind}:cnt={item.get('count')}:src={item.get('src', ('', ''))[0]}"
    if "left_n" in item and "right_n" in item:
        return f"{page_kind}:{item.get('op_sym', item.get('kind', ''))}:{item.get('left_n')}:{item.get('right_n')}"
    if "tokens" in item and isinstance(item["tokens"], list):
        tok_str = " ".join(str(v) for _, v in item["tokens"] if str(v).strip())
        return f"{page_kind}:tok={tok_str}:ans={item.get('answer', '')}"
    if "seq" in item and isinstance(item["seq"], list):
        seq_str = ",".join((s[0] if isinstance(s, (list, tuple)) else str(s)) for s in item["seq"])
        return f"{page_kind}:seq={seq_str}:ans={item.get('answer', '')}"
    compact = {
        k: (str(v)[:60] if not isinstance(v, (dict, list)) else str(v)[:100])
        for k, v in sorted(item.items())
        if k != "idx"
    }
    return f"{page_kind}:raw={json.dumps(compact, ensure_ascii=False, sort_keys=True)}"


def _mutate_item_non_duplicate(
    page,
    item: dict,
    cfg,
    rng: random.Random,
    forbidden_in_page: set[str],
    forbidden_global: set[str],
    attempt_salt: int = 1,
) -> tuple[dict, bool]:
    grade_tag = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])["grade_tag"]
    max_num = 5 if grade_tag == "Pre-K" else (10 if grade_tag == "Kindergarten" else 25)
    kind = str(getattr(page, "format_kind", "add_row"))
    best_cand = copy.deepcopy(item)

    for allow_global_dup in (False, True):
        for _ in range(220):
            cand = copy.deepcopy(item)
            if "count" in cand and kind in ("count_box", "match_num", "prek_spot_count", "g1_tenframe_count"):
                new_cnt = rng.randint(1, max_num)
                cand["count"] = new_cnt
                cand["answer"] = str(new_cnt)
            elif "left_n" in cand and "right_n" in cand:
                op = str(cand.get("op_sym", "+"))
                if op == "-":
                    hi = rng.randint(3, max(5, max_num))
                    lo = rng.randint(1, max(1, hi - 1))
                    cand["left_n"] = hi
                    cand["right_n"] = lo
                    cand["answer"] = str(hi - lo)
                elif op == "+":
                    a = rng.randint(1, max(1, max_num - 1))
                    b = rng.randint(1, max(1, max_num - a))
                    cand["left_n"] = a
                    cand["right_n"] = b
                    cand["answer"] = str(a + b)
                else:
                    a = rng.randint(1, max_num)
                    b = rng.randint(1, max_num)
                    cand["left_n"] = a
                    cand["right_n"] = b
                    if kind == "compare_sym":
                        cand["answer"] = ">" if a > b else ("<" if a < b else "=")
                    elif kind in ("pick_max", "prek_more_less"):
                        ask_max = cand.get("ask_max", kind == "pick_max")
                        cand["answer"] = str(max(a, b) if ask_max else min(a, b))
                    elif kind == "pick_min":
                        cand["answer"] = str(min(a, b))
            elif "tokens" in cand and isinstance(cand["tokens"], list):
                toks = list(cand["tokens"])
                if len(toks) == 2 and toks[0][0] == "txt" and toks[1][0] == "box":
                    m_op = re.match(r"^\s*(\d+)\s*([+-])\s*(\d+)\s*=\s*$", str(toks[0][1]))
                    m_after = re.match(r"^\s*(\d+)\s*,\s*$", str(toks[0][1]))
                    m_eo = re.match(r"^\s*(\d+)\s*->\s*$", str(toks[0][1]))
                    if m_op:
                        op_ch = m_op.group(2)
                        if op_ch == "+":
                            a = rng.randint(1, max(1, max_num - 1))
                            b = rng.randint(1, max(1, max_num - a))
                            toks[0] = ("txt", f"{a} + {b} =")
                            cand["answer"] = str(a + b)
                        else:
                            hi = rng.randint(3, max(5, max_num))
                            lo = rng.randint(1, max(1, hi - 1))
                            toks[0] = ("txt", f"{hi} - {lo} =")
                            cand["answer"] = str(hi - lo)
                    elif m_after:
                        n_after = rng.randint(1, max(2, max_num - 1))
                        toks[0] = ("txt", f"{n_after},")
                        cand["answer"] = str(n_after + 1)
                    elif m_eo:
                        n_eo = rng.randint(1, max_num)
                        toks[0] = ("txt", f"{n_eo} ->")
                        cand["answer"] = "EVEN" if n_eo % 2 == 0 else "ODD"
                    else:
                        v1 = rng.randint(1, max(4, max_num))
                        toks[0] = ("txt", f"{v1} =")
                        cand["answer"] = str(v1)
                elif len(toks) == 2 and toks[0][0] == "box" and toks[1][0] == "txt":
                    m_bef = re.match(r"^\s*,\s*(\d+)\s*$", str(toks[1][1]))
                    if m_bef:
                        n_bef = rng.randint(2, max(3, max_num))
                        toks[1] = ("txt", f", {n_bef}")
                        cand["answer"] = str(n_bef - 1)
                    else:
                        v2 = rng.randint(2, max(4, max_num))
                        toks[1] = ("txt", f" = {v2}")
                        cand["answer"] = str(v2)
                elif len(toks) == 3 and toks[1][0] == "box":
                    m_add_p = re.match(r"^\s*(\d+)\s*\+\s*$", str(toks[0][1]))
                    m_eq_p = re.match(r"^\s*=\s*(\d+)\s*$", str(toks[2][1]))
                    m_sub_p = re.match(r"^\s*(\d+)\s*-\s*$", str(toks[0][1]))
                    if m_add_p and m_eq_p:
                        pa = rng.randint(1, max(1, max_num - 2))
                        pb = rng.randint(1, max(1, max_num - pa))
                        toks[0] = ("txt", f"{pa} +")
                        toks[2] = ("txt", f"= {pa + pb}")
                        cand["answer"] = str(pb)
                    elif m_sub_p and m_eq_p:
                        hi = rng.randint(3, max(5, max_num))
                        sub_v = rng.randint(1, max(1, hi - 1))
                        toks[0] = ("txt", f"{hi} -")
                        toks[2] = ("txt", f"= {hi - sub_v}")
                        cand["answer"] = str(sub_v)
                    else:
                        pa = rng.randint(1, max(2, max_num))
                        pb = rng.randint(1, max(2, max_num))
                        toks[0] = ("txt", f"{pa} +")
                        toks[2] = ("txt", f"= {pa + pb}")
                        cand["answer"] = str(pb)
                cand["tokens"] = toks
            elif kind in ("pattern_abc", "prek_ab_copy") and "seq" in cand and "choices" in cand:
                seq = list(cand["seq"])
                if len(seq) >= 2:
                    seq.reverse()
                    cand["seq"] = seq
                    correct = seq[0]
                    choices = list(cand["choices"])
                    if correct not in choices and choices:
                        choices[0] = correct
                    rng.shuffle(choices)
                    c_idx = choices.index(correct)
                    cand["choices"] = choices
                    cand["correct_idx"] = c_idx
                    labels = ["A", "B"] if kind == "prek_ab_copy" else ["A", "B", "C"]
                    cand["answer"] = f"{labels[c_idx]} ({str(correct[0])[:8]})"

            best_cand = cand
            sig = _item_sig(kind, cand)
            g_sig = f"{kind}|{sig}"
            in_page_dup = sig in forbidden_in_page
            in_glob_dup = (not allow_global_dup) and (g_sig in forbidden_global)
            if not in_page_dup and not in_glob_dup:
                return cand, True

    return best_cand, True


def _enforce_strict_dedup(
    pages: list,
    cfg,
    categories_map: dict[str, list[Path]],
    seed_val: int,
) -> tuple[list, int]:
    rng = random.Random(int(seed_val) + 9091)
    changed_count = 0

    for round_i in range(6):
        seen_global: set[str] = set()
        round_changes = 0

        for p in pages:
            seen_in_page: set[str] = set()
            for i, it in enumerate(getattr(p, "items", [])):
                sig = _item_sig(p.format_kind, it)
                g_sig = f"{p.format_kind}|{sig}"
                if sig in seen_in_page or g_sig in seen_global:
                    fixed_it, _ = _mutate_item_non_duplicate(
                        p,
                        it,
                        cfg,
                        rng,
                        forbidden_in_page=seen_in_page,
                        forbidden_global=seen_global,
                        attempt_salt=round_i + 1,
                    )
                    p.items[i] = fixed_it
                    round_changes += 1
                    changed_count += 1
                    sig = _item_sig(p.format_kind, fixed_it)
                    g_sig = f"{p.format_kind}|{sig}"
                seen_in_page.add(sig)
                seen_global.add(g_sig)

            if getattr(p, "format_kind", "") == "match_num" and getattr(p, "items", []):
                if not isinstance(p.extra, dict):
                    p.extra = {}
                p.extra["right_nums"] = [it.get("count", idx + 1) for idx, it in enumerate(p.items)]
                rng.shuffle(p.extra["right_nums"])

        w_now, c_now = _count_duplicate_issues(pages)
        if w_now == 0 and c_now == 0:
            break
        if round_changes == 0 and round_i >= 2:
            break

    return pages, changed_count


def _count_duplicate_issues(pages: list) -> tuple[int, int]:
    within_page_dups = 0
    cross_page_dups = 0
    seen_all: set[str] = set()
    for p in pages:
        seen_in_page: set[str] = set()
        for it in getattr(p, "items", []):
            sig = _item_sig(p.format_kind, it)
            if sig in seen_in_page:
                within_page_dups += 1
            else:
                seen_in_page.add(sig)

            g_sig = f"{p.format_kind}|{sig}"
            if g_sig in seen_all:
                cross_page_dups += 1
            else:
                seen_all.add(g_sig)
    return within_page_dups, cross_page_dups


def _audit_packet_full(pages: list) -> dict:
    seen_all: set[str] = set()
    total_items = 0
    unique_items = 0
    within_page_dups = 0
    cross_page_dups = 0
    per_page_rows: list[dict] = []

    for p in pages:
        seen_in_page: set[str] = set()
        p_items = getattr(p, "items", []) or []
        p_w_dup = 0
        p_c_dup = 0
        for it in p_items:
            total_items += 1
            sig = _item_sig(p.format_kind, it)
            if sig in seen_in_page:
                within_page_dups += 1
                p_w_dup += 1
            else:
                seen_in_page.add(sig)

            g_sig = f"{p.format_kind}|{sig}"
            if g_sig in seen_all:
                cross_page_dups += 1
                p_c_dup += 1
            else:
                seen_all.add(g_sig)
                unique_items += 1

        per_page_rows.append({
            "หน้า": getattr(p, "page_num", 0),
            "หัวข้อ": getattr(p, "title", ""),
            "รูปแบบ": getattr(p, "format_kind", ""),
            "จำนวนข้อ": len(p_items),
            "ซ้ำในหน้า": p_w_dup,
            "ซ้ำข้ามหน้า": p_c_dup,
        })

    return {
        "total_pages": len(pages),
        "total_items": total_items,
        "unique_items": unique_items,
        "within_page_dups": within_page_dups,
        "cross_page_dups": cross_page_dups,
        "total_dups": within_page_dups + cross_page_dups,
        "per_page": per_page_rows,
    }


def _build_standard_artifacts(
    pages_data: list,
    cfg,
    effective_font_path: Path | None,
    include_answer_key: bool,
    categories_map: dict[str, list[Path]],
    seed_val: int,
    cover_plan: CoverDesignPlan,
    listing_plan: ListingDesignPlan,
    ai_cover_bytes: bytes | None = None,
    headline_scale: float = 1.15,
    subheadline_scale: float = 1.1,
    logo_bytes: bytes | None = None,
) -> dict:
    full_pdf = render_pdf_from_pages(
        pages_data,
        cfg,
        custom_font_path=effective_font_path,
        include_answer_key=include_answer_key,
    )
    ws_only_pdf = render_pdf_from_pages(
        pages_data,
        cfg,
        custom_font_path=effective_font_path,
        include_answer_key=False,
    )
    preview_page_nums = select_4_preview_pages(pages_data)
    preview_pdf = render_pdf_from_pages(
        pages_data,
        cfg,
        custom_font_path=effective_font_path,
        page_subset=preview_page_nums,
        include_answer_key=False,
    )
    cover_first_3 = _render_pdf_to_png_bytes_list(ws_only_pdf, zoom=1.2, page_indices=[0, 1, 2])
    if ai_cover_bytes:
        cover_png = _ensure_valid_image_bytes(
            ai_cover_bytes,
            font_path=effective_font_path,
            logo_bytes=logo_bytes,
        )
    else:
        raw_cover = _render_bold_tpt_cover_png(
            cover_plan=cover_plan,
            preview_pngs=cover_first_3,
            font_path=effective_font_path,
            total_pages_count=len(pages_data),
            headline_scale=headline_scale,
            subheadline_scale=subheadline_scale,
            size_px=1200,
            logo_bytes=logo_bytes,
        )
        cover_png = _ensure_valid_image_bytes(
            raw_cover,
            fallback_title=getattr(cover_plan, "headline", "KINDERGARTEN MATH"),
            fallback_sub=getattr(cover_plan, "subheadline", "US Curriculum • Medium"),
            font_path=effective_font_path,
            logo_bytes=logo_bytes,
        )

    preview_pngs: list[tuple[int, bytes]] = []
    if fitz and ws_only_pdf:
        try:
            doc_full = fitz.open(stream=ws_only_pdf, filetype="pdf")
            for p_num in preview_page_nums:
                if 1 <= p_num <= len(doc_full):
                    pix = doc_full[p_num - 1].get_pixmap(matrix=fitz.Matrix(1.3, 1.3), alpha=False)
                    preview_pngs.append((p_num, _ensure_valid_image_bytes(pix.tobytes("png"), fallback_title=f"Page {p_num}")))
            doc_full.close()
        except Exception:
            preview_pngs = []

    tpt_meta_now = st.session_state.get("tpt_listing_meta") or _analyze_tpt_listing_metadata(cfg, pages_data, listing_plan)
    listing_dict = {
        "subject_areas": tpt_meta_now.get("subject_areas", ["Arithmetic"]),
        "title": getattr(listing_plan, "title", ""),
        "tags": getattr(listing_plan, "tags", ""),
        "description": getattr(listing_plan, "description", ""),
    }
    zip_bytes = build_zip_bundle(full_pdf, preview_pdf, cover_png, preview_pngs, listing_dict, int(seed_val))
    return {
        "full_pdf": full_pdf,
        "preview_pdf": preview_pdf,
        "preview_page_nums": preview_page_nums,
        "cover_png": cover_png,
        "preview_pngs": preview_pngs,
        "listing_kit": listing_dict,
        "zip_bytes": zip_bytes,
    }


def _clear_clone_session_keys(keep_counter: bool = True) -> None:
    keys_to_clear = {
        "fresh_pattern",
        "clone_layout",
        "clone_clean_tpl",
        "clone_rendered_pages",
        "clone_pdf_bytes",
        "clone_pages_probs",
        "clone_auto_scanned_for",
        "clone_active_fingerprint",
    }
    for k in list(st.session_state.keys()):
        ks = str(k)
        if k in keys_to_clear or ks.startswith(("fp_title_", "fp_grade_", "fp_activity_", "fp_items_per_page_", "fp_slots_per_item_", "fp_blanks_", "fp_min_", "fp_max_", "fp_step_", "fp_inst_", "fresh_num_pages_", "fresh_inc_key_", "btn_fresh_generate_")):
            if keep_counter and k == "clone_reanalyze_counter":
                continue
            st.session_state.pop(k, None)


def _sync_clone_state_when_file_or_reanalyze_changes() -> int:
    reanalyze_cnt = int(st.session_state.get("clone_reanalyze_counter", 0))
    file_sig = ""
    for k, v in st.session_state.items():
        if hasattr(v, "name") and hasattr(v, "size"):
            try:
                file_sig += f"{k}:{getattr(v, 'name', '')}:{getattr(v, 'size', 0)};"
            except Exception:
                pass
        elif isinstance(v, list) and v and hasattr(v[0], "name") and hasattr(v[0], "size"):
            try:
                for uf in v:
                    file_sig += f"{k}:{getattr(uf, 'name', '')}:{getattr(uf, 'size', 0)};"
            except Exception:
                pass

    cur_sig = f"{file_sig}|run={reanalyze_cnt}"
    if st.session_state.get("last_clone_upload_sig") != cur_sig:
        st.session_state["last_clone_upload_sig"] = cur_sig
        _clear_clone_session_keys(keep_counter=True)
        st.session_state.pop("std_art_cache_key", None)
    return reanalyze_cnt


def _invoke_clone_worksheet_ui(
    api_key: str,
    reanalyze_counter: int = 0,
    force_reanalyze: bool = False,
):
    try:
        sig = inspect.signature(render_clone_worksheet_ui)
        kwargs: dict = {}
        if "api_key" in sig.parameters:
            kwargs["api_key"] = api_key
        if "force_reanalyze" in sig.parameters:
            kwargs["force_reanalyze"] = bool(force_reanalyze)
        if "reanalyze_counter" in sig.parameters:
            kwargs["reanalyze_counter"] = int(reanalyze_counter)
        return render_clone_worksheet_ui(**kwargs)
    except TypeError:
        return render_clone_worksheet_ui(api_key=api_key)


persisted_init = _load_persisted_state()
secret_gemini_key = _get_secret("GEMINI_API_KEY", "").strip()
saved_gemini_key = str(persisted_init.get("gemini_api_key") or "").strip()
saved_gemini_model = str(persisted_init.get("gemini_model") or LATEST_GEMINI_MODEL).strip()
if "2.5" in saved_gemini_model:
    saved_gemini_model = LATEST_GEMINI_MODEL
saved_gemini_ok = bool(persisted_init.get("gemini_connected") and (saved_gemini_key or secret_gemini_key))

if "std_seed_val" not in st.session_state:
    st.session_state["std_seed_val"] = _generate_fresh_seed()
if "auto_run_counter" not in st.session_state:
    st.session_state["auto_run_counter"] = 1
if "topic_variant_offsets" not in st.session_state:
    st.session_state["topic_variant_offsets"] = {}
if "active_font_choice" not in st.session_state:
    saved_font = str(persisted_init.get("active_font_choice") or TPT_15_FONTS[0][0])
    st.session_state["active_font_choice"] = saved_font
if "active_frame_choice" not in st.session_state:
    saved_frame = str(persisted_init.get("active_frame_choice") or list(FRAME_OPTIONS.keys())[0])
    st.session_state["active_frame_choice"] = saved_frame if saved_frame in FRAME_OPTIONS else list(FRAME_OPTIONS.keys())[0]
if "gemini_conn_state" not in st.session_state:
    initial_key = saved_gemini_key or secret_gemini_key
    st.session_state["gemini_conn_state"] = {
        "connected": saved_gemini_ok,
        "api_key": initial_key,
        "model": saved_gemini_model,
        "message": (
            f"เชื่อมต่อ {saved_gemini_model} สำเร็จแล้ว (จำค่าไว้ข้ามเซสชัน)"
            if saved_gemini_ok
            else "ยังไม่เชื่อมต่อ Gemini API"
        ),
    }
if "ai_cover_png_bytes" not in st.session_state:
    st.session_state["ai_cover_png_bytes"] = None
if "ai_cover_msg" not in st.session_state:
    st.session_state["ai_cover_msg"] = ""
if "cover_headline_scale" not in st.session_state:
    st.session_state["cover_headline_scale"] = 1.15
if "cover_subheadline_scale" not in st.session_state:
    st.session_state["cover_subheadline_scale"] = 1.1
if "dedup_status_msg" not in st.session_state:
    st.session_state["dedup_status_msg"] = ""
if "idea_mix_msg" not in st.session_state:
    st.session_state["idea_mix_msg"] = ""
if "gemini_pack_msg" not in st.session_state:
    st.session_state["gemini_pack_msg"] = ""
if "cat_manage_msg" not in st.session_state:
    st.session_state["cat_manage_msg"] = ""
if "logo_manage_msg" not in st.session_state:
    st.session_state["logo_manage_msg"] = ""
if "gh_manage_msg" not in st.session_state:
    st.session_state["gh_manage_msg"] = ""
if "clone_reanalyze_counter" not in st.session_state:
    st.session_state["clone_reanalyze_counter"] = 0
if "clone_force_next_run" not in st.session_state:
    st.session_state["clone_force_next_run"] = False

try:
    from studio_patches import apply_studio_patches
    apply_studio_patches()
except Exception:
    pass

active_logo_bytes = _load_persistent_logo_bytes()

st.markdown("## 🐾 Happy Paws Learning — Worksheet Studio")
st.caption(
    '8.5" x 11" US Letter • เปิดหน้าหรือเปลี่ยนเรื่อง/ตั้งค่าเมื่อไร โจทย์และภาพสุ่มเปลี่ยนใหม่เสมอไม่ซ้ำของเก่า • '
    "หน้าปกแสดงใบงานใหญ่ 3 ภาพเรียงไม่ทับกัน + Happy Paws Learning ซ้ายและโลโก้มุมล่างขวา"
)

initial_key_input = st.session_state["gemini_conn_state"]["api_key"] or secret_gemini_key

with st.sidebar:
    st.header("1. เชื่อมต่อ Gemini API (จำถาวรข้ามการเข้าออกเว็บ)")
    user_gemini_key = st.text_input(
        "GEMINI_API_KEY",
        value=initial_key_input,
        type="password",
        key="gemini_key_input",
    )
    active_gemini_key = (user_gemini_key or secret_gemini_key).strip()
    conn_state = st.session_state["gemini_conn_state"]

    if active_gemini_key and (not conn_state["connected"] or conn_state["api_key"] != active_gemini_key):
        ok, mdl, msg = test_and_cache_gemini_connection(active_gemini_key)
        st.session_state["gemini_conn_state"] = {
            "connected": ok,
            "api_key": active_gemini_key,
            "model": mdl,
            "message": msg,
        }
        conn_state = st.session_state["gemini_conn_state"]
        if ok:
            _save_persisted_state({
                "gemini_api_key": active_gemini_key,
                "gemini_model": mdl,
                "gemini_connected": True,
            })

    c_conn1, c_conn2 = st.columns([2, 1])
    with c_conn1:
        if conn_state["connected"]:
            st.success(f"✅ {conn_state['model']}")
        else:
            st.caption(conn_state["message"])
    with c_conn2:
        if st.button("รีเช็ก", key="recheck_gemini_btn"):
            ok, mdl, msg = test_and_cache_gemini_connection(active_gemini_key)
            st.session_state["gemini_conn_state"] = {
                "connected": ok,
                "api_key": active_gemini_key,
                "model": mdl,
                "message": msg,
            }
            if ok:
                _save_persisted_state({
                    "gemini_api_key": active_gemini_key,
                    "gemini_model": mdl,
                    "gemini_connected": True,
                })
            st.rerun()

    st.divider()
    st.header("2. เพิ่มหมวดหมู่ก่อน & อัปโหลดภาพ (บันทึกถาวร)")

    persisted_cats_meta = _load_persistent_categories_meta()
    new_cat_name = st.text_input(
        "พิมพ์ชื่อหมวดหมู่ใหม่ก่อน",
        value="",
        placeholder="เช่น Animals, Fruits, Dinosaurs",
        key="new_cat_name_input",
    )
    if st.button("➕ เพิ่มหมวดหมู่และบันทึกถาวร", key="add_cat_btn", use_container_width=True):
        ok_cat, msg_cat = _create_persistent_category(new_cat_name)
        st.session_state["cat_manage_msg"] = msg_cat
        if ok_cat and new_cat_name.strip():
            st.session_state["selected_upload_cat"] = new_cat_name.strip()
        st.rerun()

    if st.session_state["cat_manage_msg"]:
        st.caption(st.session_state["cat_manage_msg"])

    cat_names_list = list(persisted_cats_meta.keys())
    if not cat_names_list:
        _create_persistent_category("General Uploaded")
        persisted_cats_meta = _load_persistent_categories_meta()
        cat_names_list = list(persisted_cats_meta.keys())

    if st.session_state.get("selected_upload_cat") not in cat_names_list:
        st.session_state["selected_upload_cat"] = cat_names_list[0]

    target_upload_cat = st.selectbox(
        "เลือกหมวดหมู่ที่ต้องการอัปโหลดรูปเข้า",
        cat_names_list,
        key="selected_upload_cat",
    )

    uploaded_imgs = st.file_uploader(
        f"อัปโหลดรูปภาพลงหมวด '{target_upload_cat}' (บันทึกถาวร)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key=f"uploader_for_{target_upload_cat}",
    )
    if uploaded_imgs:
        saved_cnt = _save_files_to_persistent_category(uploaded_imgs, target_upload_cat)
        if saved_cnt > 0:
            st.session_state["cat_manage_msg"] = f"บันทึกรูปภาพ {saved_cnt} ไฟล์ลงหมวด '{target_upload_cat}' แบบถาวรแล้ว"
            st.session_state["std_seed_val"] = _generate_fresh_seed()
            st.session_state["auto_run_counter"] += 1
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    uploaded_fonts = st.file_uploader(
        "อัปโหลดฟอนต์เพิ่มเติม (.ttf)",
        type=["ttf"],
        accept_multiple_files=True,
    )

    saved_user_fonts = _save_uploaded_files(uploaded_fonts, "custom_fonts")
    custom_font_path: Path | None = saved_user_fonts[0] if saved_user_fonts else None

    extra_cat_dirs: dict[str, Path] = {cname: Path(dpath) for cname, dpath in persisted_cats_meta.items()}
    categories_map = scan_categorized_images(extra_category_dirs=extra_cat_dirs or None)
    all_cats = list(categories_map.keys())
    selected_categories = st.multiselect(
        "หมวดรูปภาพโจทย์ (ปล่อยว่าง = ใช้ทุกหมวด)",
        all_cats,
        default=all_cats,
    )

    st.divider()
    st.header("3. ตั้งค่าชุดใบงาน (US Curriculum) & กรอบ")
    grade_level = st.selectbox("ระดับชั้น (US Grade Level)", list(GRADE_LEVELS.keys()), index=1)
    subject = st.selectbox("วิชา (Subject)", ["Math"], index=0)
    grade_topic_map = get_topics_for_grade(grade_level)

    topic_mode_ui = st.radio(
        "โหมดเลือกหัวข้อ",
        [
            "ใช้ทุกหัวข้อในระดับชั้น (All 30)",
            "เลือกผสมหลายหัวข้อ (Mix Topics)",
            "เลือกหัวข้อเดียว (Single Topic)",
            "✏️ พิมพ์หัวข้อเอง (Custom Topic)",
        ],
        index=0,
    )
    custom_topic_text = st.text_input(
        "พิมพ์หัวข้อที่ต้องการ (เมื่อเลือก Custom Topic)",
        value="",
        placeholder="เช่น Missing Numbers 1-20, Subtraction Within 10, Skip Counting by 5s",
        key="custom_topic_input_box",
    )

    all_t_keys = list(grade_topic_map.keys())
    if topic_mode_ui == "✏️ พิมพ์หัวข้อเอง (Custom Topic)" and custom_topic_text.strip():
        topic_choice = "CUSTOM_TOPIC"
        selected_topics = ["CUSTOM_TOPIC"]
    elif topic_mode_ui == "เลือกหัวข้อเดียว (Single Topic)":
        topic_choice = "SINGLE_TOPIC"
        single_t = st.selectbox("เลือกหัวข้อ", all_t_keys, format_func=lambda k: grade_topic_map[k][0])
        selected_topics = [single_t]
    elif topic_mode_ui == "เลือกผสมหลายหัวข้อ (Mix Topics)":
        topic_choice = "MIX_TOPICS"
        selected_topics = st.multiselect(
            "เลือกหัวข้อที่ต้องการผสม",
            all_t_keys,
            default=all_t_keys[:6],
            format_func=lambda k: grade_topic_map[k][0],
        )
        if not selected_topics:
            selected_topics = all_t_keys
    else:
        topic_choice = "ALL_IN_GRADE"
        selected_topics = all_t_keys

    if "frame_dropdown_main" not in st.session_state or st.session_state["frame_dropdown_main"] not in FRAME_OPTIONS:
        st.session_state["frame_dropdown_main"] = (
            st.session_state["active_frame_choice"]
            if st.session_state["active_frame_choice"] in FRAME_OPTIONS
            else list(FRAME_OPTIONS.keys())[0]
        )

    frame_style = st.selectbox(
        "สไตล์กรอบ (Frame Style — แสดงผลทันที)",
        list(FRAME_OPTIONS.keys()),
        key="frame_dropdown_main",
    )
    if frame_style != st.session_state["active_frame_choice"]:
        st.session_state["active_frame_choice"] = frame_style
        _save_persisted_state({"active_frame_choice": frame_style})
        st.session_state.pop("std_art_cache_key", None)

    difficulty = st.selectbox("ระดับความยาก (Difficulty)", list(DIFFICULTY_PROFILES.keys()), index=1)
    total_pages = st.slider("จำนวนหน้าใบงาน (สูงสุด 100 หน้า)", min_value=1, max_value=100, value=25)

    selection_signature = (
        grade_level,
        difficulty,
        topic_choice,
        custom_topic_text.strip(),
        tuple(selected_topics),
        tuple(selected_categories),
        int(total_pages),
    )
    if st.session_state.get("last_selection_signature") != selection_signature:
        st.session_state["last_selection_signature"] = selection_signature
        st.session_state["std_seed_val"] = _generate_fresh_seed()
        st.session_state["auto_run_counter"] += 1
        st.session_state["idea_mix_msg"] = ""

    active_cycle_key = _topic_cycle_key(grade_level, topic_choice, custom_topic_text, selected_topics)
    active_variant_offset = _get_variant_offset(active_cycle_key)
    seed = int(st.session_state["std_seed_val"])
    st.caption(
        f"🎲 รหัสชุดโจทย์ปัจจุบัน: `{seed}` • รอบรูปแบบเรื่องนี้: `#{active_variant_offset + 1}` "
        "(เปลี่ยนใหม่ทุกครั้งที่เปิดหน้าหรือเลือกเรื่อง/ตั้งค่าใหม่)"
    )

    topic_order_mode = st.selectbox("การเรียงลำดับหน้า", ["Varied Every Page", "Grouped by Topic"], index=0)
    include_answer_key = st.checkbox("รวมหน้าเฉลย (Answer Key Overlay)", value=True)


tpt_15_map = _prepare_tpt_15_fonts_cached()
other_fonts_map = discover_available_fonts(extra_font_path=custom_font_path)
combined_font_names: list[str] = []
for lbl, _ in TPT_15_FONTS:
    if lbl not in combined_font_names:
        combined_font_names.append(lbl)
for k in other_fonts_map.keys():
    if k not in combined_font_names:
        combined_font_names.append(k)
if "Auto (Default)" not in combined_font_names:
    combined_font_names.append("Auto (Default)")

current_font_choice = st.session_state["active_font_choice"]
if current_font_choice not in combined_font_names:
    current_font_choice = combined_font_names[0]
    st.session_state["active_font_choice"] = current_font_choice

effective_font_path = _resolve_font_override(current_font_choice, custom_font_path, tpt_15_map)

cfg = _build_safe_config(
    grade_level=grade_level,
    subject=subject,
    topic_choice=topic_choice,
    custom_topic=custom_topic_text.strip(),
    difficulty=difficulty,
    selected_topics=selected_topics,
    selected_categories=selected_categories,
    total_pages=total_pages,
    seed=int(seed),
    variant_offset=int(active_variant_offset),
    topic_order_mode=topic_order_mode,
    include_answer_key=include_answer_key,
    frame_style=frame_style,
    font_choice=current_font_choice,
)

cfg_key = (
    cfg.grade_level,
    cfg.difficulty,
    cfg.topic_choice,
    cfg.custom_topic,
    tuple(cfg.selected_topics),
    tuple(cfg.selected_categories),
    cfg.total_pages,
    cfg.seed,
    int(getattr(cfg, "variant_offset", 0) or 0),
    cfg.topic_order_mode,
    st.session_state["auto_run_counter"],
)

if "std_pages_data" not in st.session_state or st.session_state.get("std_last_cfg_key") != cfg_key:
    fresh_pages = generate_packet_data(cfg, categories_map)
    fresh_pages, _ = _enforce_strict_dedup(fresh_pages, cfg, categories_map, seed_val=int(seed))
    st.session_state["std_pages_data"] = fresh_pages
    st.session_state["std_last_cfg_key"] = cfg_key
    st.session_state["dedup_status_msg"] = ""
    st.session_state.pop("std_art_cache_key", None)

pages_data = st.session_state["std_pages_data"]

grade_short = GRADE_LEVELS.get(cfg.grade_level, {}).get("grade_tag", cfg.grade_level)

if "cover_plan" not in st.session_state or st.session_state.get("cover_plan_grade") != grade_short:
    st.session_state["cover_plan"] = CoverDesignPlan(
        headline=f"{grade_short.upper()} MATH",
        subheadline=f"US Curriculum • {cfg.difficulty}",
        badge_text="NO PREP PRINTABLE",
        story_caption=f"NO PREP PRINTABLE • {len(pages_data)} PAGES",
        source="Standard Local Design",
    )
    st.session_state["cover_plan_grade"] = grade_short

listing_sig = (
    grade_short,
    cfg.difficulty,
    cfg.topic_choice,
    cfg.custom_topic,
    cfg.topic_order_mode,
    cfg.frame_style,
    cfg.font_choice,
    cfg.include_answer_key,
    cfg.seed,
    len(pages_data),
    tuple((getattr(p, "format_kind", ""), getattr(p, "title", ""), len(getattr(p, "items", []) or [])) for p in pages_data),
)
if "listing_plan" not in st.session_state or st.session_state.get("listing_plan_key") != listing_sig:
    analyzed_meta = _analyze_tpt_listing_metadata(cfg, pages_data, None)
    st.session_state["listing_plan"] = ListingDesignPlan(
        title=analyzed_meta["title"],
        tags=analyzed_meta["tags"],
        description=analyzed_meta["description"],
        source="Analyzed From Actual Pages",
    )
    st.session_state["tpt_listing_meta"] = analyzed_meta
    st.session_state["listing_plan_key"] = listing_sig

cover_plan: CoverDesignPlan = st.session_state["cover_plan"]
listing_plan: ListingDesignPlan = st.session_state["listing_plan"]


def _force_mutate_duplicates_and_refresh(current_pages: list) -> tuple[list, int, str]:
    pgs = copy.deepcopy(current_pages)
    rng = random.SystemRandom()
    changed = 0

    for round_i in range(8):
        seen_global: set[str] = set()
        round_changes = 0
        for p in pgs:
            seen_in_page: set[str] = set()
            for idx, it in enumerate(getattr(p, "items", [])):
                sig = _item_sig(p.format_kind, it)
                g_sig = f"{p.format_kind}|{sig}"
                if sig in seen_in_page or g_sig in seen_global:
                    mutated, _ = _mutate_item_non_duplicate(
                        p,
                        it,
                        cfg,
                        rng,
                        forbidden_in_page=seen_in_page,
                        forbidden_global=seen_global,
                        attempt_salt=round_i * 100 + idx + 1,
                    )
                    p.items[idx] = mutated
                    round_changes += 1
                    changed += 1
                    sig = _item_sig(p.format_kind, mutated)
                    g_sig = f"{p.format_kind}|{sig}"
                seen_in_page.add(sig)
                seen_global.add(g_sig)

            if getattr(p, "format_kind", "") == "match_num" and getattr(p, "items", []):
                if not isinstance(p.extra, dict):
                    p.extra = {}
                p.extra["right_nums"] = [it.get("count", k + 1) for k, it in enumerate(p.items)]
                rng.shuffle(p.extra["right_nums"])

        w_chk, c_chk = _count_duplicate_issues(pgs)
        if w_chk == 0 and c_chk == 0:
            break
        if round_changes == 0 and round_i >= 2:
            break

    pgs = _randomize_images_across_pages(pgs, categories_map, selected_categories, rng.randint(1, 9999999))
    w_after, c_after = _count_duplicate_issues(pgs)
    msg = f"แก้ไขโจทย์ซ้ำและสุ่มภาพ/ตัวเลขใหม่แล้ว ({changed} ข้อ) — ซ้ำในหน้าเดียวกัน: {w_after} จุด, ซ้ำข้ามหน้า: {c_after} จุด"
    return pgs, changed, msg


def _run_one_click_dedup():
    new_pgs, _, msg = _force_mutate_duplicates_and_refresh(st.session_state["std_pages_data"])
    st.session_state["std_pages_data"] = new_pgs
    st.session_state.pop("std_art_cache_key", None)
    st.session_state["dedup_status_msg"] = msg


col_a1, col_a2, col_a3, col_a4 = st.columns([1.05, 1.15, 1.05, 1.95])
with col_a1:
    if st.button("🎲 สร้างชุดโจทย์ใหม่ทั้งหมด", use_container_width=True):
        next_seed = _generate_fresh_seed()
        next_offset = _advance_variant_offset(active_cycle_key, step=1)
        st.session_state["std_seed_val"] = next_seed
        st.session_state["auto_run_counter"] += 1
        cfg.seed = next_seed
        cfg.variant_offset = next_offset
        new_cfg_key = (
            cfg.grade_level,
            cfg.difficulty,
            cfg.topic_choice,
            cfg.custom_topic,
            tuple(cfg.selected_topics),
            tuple(cfg.selected_categories),
            cfg.total_pages,
            cfg.seed,
            next_offset,
            cfg.topic_order_mode,
            st.session_state["auto_run_counter"],
        )
        fresh = generate_packet_data(cfg, categories_map)
        fresh, _ = _enforce_strict_dedup(fresh, cfg, categories_map, seed_val=next_seed + next_offset * 17)
        st.session_state["std_pages_data"] = fresh
        st.session_state["std_last_cfg_key"] = new_cfg_key
        st.session_state["dedup_status_msg"] = ""
        st.session_state["idea_mix_msg"] = ""
        st.session_state.pop("std_art_cache_key", None)
        st.rerun()

with col_a2:
    if st.button("✨ Idea Mix / Surprise Mode", type="primary", use_container_width=True):
        sys_rng = random.SystemRandom()
        grade_keys_now = list(get_topics_for_grade(cfg.grade_level).keys())
        mix_count = sys_rng.randint(min(2, len(grade_keys_now)), len(grade_keys_now))
        mixed_topics = sys_rng.sample(grade_keys_now, mix_count)
        sys_rng.shuffle(mixed_topics)
        next_seed = _generate_fresh_seed()
        mix_cycle_key = _topic_cycle_key(cfg.grade_level, "MIX_TOPICS", cfg.custom_topic, mixed_topics)
        next_offset = _advance_variant_offset(mix_cycle_key, step=1)

        st.session_state["std_seed_val"] = next_seed
        st.session_state["auto_run_counter"] += 1
        cfg.seed = next_seed
        cfg.variant_offset = next_offset
        cfg.topic_choice = "MIX_TOPICS"
        cfg.selected_topics = mixed_topics
        cfg.topic_order_mode = "Varied Every Page"

        mix_cfg_key = (
            cfg.grade_level,
            cfg.difficulty,
            cfg.topic_choice,
            cfg.custom_topic,
            tuple(cfg.selected_topics),
            tuple(cfg.selected_categories),
            cfg.total_pages,
            cfg.seed,
            next_offset,
            cfg.topic_order_mode,
            st.session_state["auto_run_counter"],
        )
        fresh_mix = generate_packet_data(cfg, categories_map)
        fresh_mix, _ = _enforce_strict_dedup(fresh_mix, cfg, categories_map, seed_val=next_seed + next_offset * 17)
        st.session_state["std_pages_data"] = fresh_mix
        st.session_state["std_last_cfg_key"] = mix_cfg_key
        st.session_state["dedup_status_msg"] = ""
        st.session_state["idea_mix_msg"] = (
            f"โหมด Idea Mix / Surprise Mode: สุ่มผสม {len(mixed_topics)} รูปแบบโจทย์ในระดับ {grade_short} "
            f"(รอบที่ #{next_offset + 1} • Seed {next_seed}) เรียบร้อยแล้ว"
        )
        st.session_state.pop("std_art_cache_key", None)
        st.rerun()

with col_a3:
    if st.button("🖼️ เปลี่ยนภาพโจทย์ทั้งชุด", use_container_width=True):
        st.session_state["std_pages_data"] = [
            rebind_page_to_categories(p, categories_map, selected_categories, seed_salt=random.SystemRandom().randint(10, 9999999))
            for p in pages_data
        ]
        st.session_state.pop("std_art_cache_key", None)
        st.rerun()

with col_a4:
    with st.expander("✏️ แก้ไขหน้าใบงาน / กรอบ / โจทย์ แบบเรียลไทม์ & ให้ Gemini คิดโจทย์อิสระ"):
        p_target = st.number_input("เลือกหน้าใบงาน", min_value=1, max_value=max(1, len(pages_data)), value=1, key="rt_page_num")
        current_pg = pages_data[int(p_target) - 1] if pages_data else None
        st.caption(
            f"หน้า {int(p_target)} ปัจจุบัน: **{getattr(current_pg, 'title', '-')}** | "
            f"กรอบ: `{cfg.frame_style}` | ฟอนต์: `{cfg.font_choice}`"
        )

        st.markdown("**ให้ Gemini คิดชื่อเรื่องและชุดโจทย์บวก-ลบตามแนว US Math อย่างอิสระ**")
        ai_math_prompt = st.text_input(
            "บอกแนวโจทย์หรือธีมที่อยากให้ Gemini คิด (เว้นว่างได้)",
            value="",
            key="ai_free_math_prompt",
        )
        if st.button("✨ ให้ Gemini คิดหัวข้อและโจทย์หน้านี้ใหม่", key="ai_free_math_btn"):
            conn_now = st.session_state.get("gemini_conn_state", {})
            ai_pack = generate_creative_math_pack_with_gemini(
                grade_level=cfg.grade_level,
                difficulty=cfg.difficulty,
                api_key=conn_now.get("api_key") or active_gemini_key,
                model_name=conn_now.get("model") or LATEST_GEMINI_MODEL,
                theme_prompt=ai_math_prompt,
                num_problems=10,
            )
            if ai_pack and current_pg:
                updated_list = copy.deepcopy(pages_data)
                target_p = updated_list[int(p_target) - 1]
                target_p.format_kind = "add_row"
                target_p.title = ai_pack["title"]
                target_p.instruction = ai_pack["instruction"]
                pool_fn = _wg("get_pool_for_categories")
                pick_fn = _wg("pick_unique_sources")
                if callable(pool_fn) and callable(pick_fn):
                    pool_now = pool_fn(categories_map, cfg.selected_categories)
                    srcs_now = pick_fn(len(ai_pack["problems"]), random.SystemRandom(), pool_now)
                else:
                    srcs_now = [("cat", None)] * len(ai_pack["problems"])
                new_items = []
                for idx_p, pr in enumerate(ai_pack["problems"], start=1):
                    new_items.append({
                        "idx": idx_p,
                        "src": srcs_now[idx_p - 1],
                        "op_sym": pr["op"],
                        "left_n": pr["a"],
                        "right_n": pr["b"],
                        "answer": pr["answer"],
                    })
                target_p.items = new_items
                st.session_state["std_pages_data"] = updated_list
                st.session_state.pop("std_art_cache_key", None)
                st.session_state["gemini_pack_msg"] = f"Gemini คิดหัวข้อ '{ai_pack['title']}' และโจทย์ {len(new_items)} ข้อให้หน้า {int(p_target)} แล้ว"
                st.rerun()
            else:
                st.warning("ยังไม่ได้เชื่อมต่อ Gemini API หรือโมเดลไม่ส่ง JSON กลับมา กรุณาตรวจสอบ GEMINI_API_KEY ในแถบด้านซ้าย")

        st.divider()
        i_target = st.number_input("ข้อที่", min_value=1, max_value=20, value=1, key="rt_item_num")
        act_choice = st.selectbox(
            "เลือกรายการที่ต้องการแก้",
            [
                "เปลี่ยนหัวข้อหน้านี้ (Title)",
                "เปลี่ยนคำสั่งหน้านี้ (Instruction)",
                "แก้ตัวเลขข้อนี้ (Update Numbers)",
                "สุ่มรูปภาพข้อนี้ใหม่ (Change Picture)",
                "สุ่มหน้านี้ใหม่ทั้งหมด (Regenerate Page)",
            ],
            key="rt_action",
        )
        default_txt = (
            getattr(current_pg, "title", "")
            if "หัวข้อ" in act_choice
            else getattr(current_pg, "instruction", "")
        )
        txt_in = st.text_input("ข้อความหัวข้อหรือคำสั่งใหม่", value=default_txt, key="rt_txt")
        n1_in = st.number_input("ตัวเลข A / จำนวน", min_value=1, max_value=30, value=5, key="rt_n1")
        n2_in = st.number_input("ตัวเลข B / ตัวลบ", min_value=1, max_value=30, value=2, key="rt_n2")
        if st.button("ใช้การแก้ไขทันที", key="rt_apply_btn"):
            patched, msg = apply_real_patch_to_pages(
                pages_data,
                int(p_target),
                int(i_target),
                act_choice,
                txt_in,
                int(n1_in),
                int(n2_in),
                cfg,
                categories_map,
            )
            st.session_state["std_pages_data"] = patched
            st.session_state.pop("std_art_cache_key", None)
            st.success(msg)
            st.rerun()


if st.session_state["idea_mix_msg"]:
    st.info(f"✨ {st.session_state['idea_mix_msg']}")

if st.session_state["gemini_pack_msg"]:
    st.success(f"🤖 {st.session_state['gemini_pack_msg']}")

if st.session_state["dedup_status_msg"]:
    st.success(f"✨ {st.session_state['dedup_status_msg']}")

if st.session_state["ai_cover_msg"]:
    st.info(f"🎨 {st.session_state['ai_cover_msg']}")

if st.session_state["gh_manage_msg"]:
    st.info(f"🐙 {st.session_state['gh_manage_msg']}")

audit_summary = _audit_packet_full(pages_data)
within_dups = audit_summary["within_page_dups"]
cross_dups = audit_summary["cross_page_dups"]
qa_report = verify_worksheet_packet(pages_data)

m_col1, m_col2, m_col3, m_col4 = st.columns(4)
m_col1.metric("📄 จำนวนหน้าใบงาน", f"{audit_summary['total_pages']} หน้า")
m_col2.metric("📝 โจทย์ทั้งหมดในชุด", f"{audit_summary['total_items']} ข้อ")
m_col3.metric("✅ โจทย์ไม่ซ้ำกัน", f"{audit_summary['unique_items']} ข้อ")
m_col4.metric("🛡️ โจทย์ซ้ำทั้งชุด", f"{audit_summary['total_dups']} ข้อ")

q_col1, q_col2 = st.columns([3.0, 1.4])
with q_col1:
    if qa_report.passed and within_dups == 0 and cross_dups == 0:
        st.success(
            f"✅ **Duplicate Audit ผ่าน 100%:** ชุดนี้มีทั้งหมด **{audit_summary['total_items']} ข้อ** "
            f"({audit_summary['total_pages']} หน้า) และ **ซ้ำ 0 ข้อ** ทั้งในหน้าเดียวกันและข้ามหน้า พร้อมดาวน์โหลดไปลงขาย"
        )
    else:
        st.info(
            f"🔍 **Duplicate Audit:** {audit_summary['total_pages']} หน้า ({audit_summary['total_items']} ข้อ) "
            f"— ซ้ำในหน้าเดียวกัน {within_dups} จุด / ซ้ำข้ามหน้า {cross_dups} จุด"
        )
with q_col2:
    if st.button(
        "⚡ คลิกเดียวแก้โจทย์ซ้ำให้เปลี่ยนจริง",
        type="primary",
        use_container_width=True,
        key="banner_dedup_btn",
    ):
        _run_one_click_dedup()
        st.rerun()

with st.expander("📊 ดูรายละเอียด Duplicate Audit รายหน้า"):
    st.dataframe(audit_summary["per_page"], use_container_width=True, hide_index=True)


art_cache_key = (
    cfg_key,
    cfg.frame_style,
    cfg.font_choice,
    str(effective_font_path),
    cfg.include_answer_key,
    len(pages_data),
    tuple((p.title, p.instruction, p.layout_id, p.accent_hex, len(p.items)) for p in pages_data),
    getattr(cover_plan, "headline", ""),
    getattr(cover_plan, "subheadline", ""),
    getattr(cover_plan, "badge_text", ""),
    getattr(cover_plan, "story_caption", ""),
    getattr(cover_plan, "bg_top_rgb", None),
    getattr(cover_plan, "bg_bot_rgb", None),
    getattr(cover_plan, "accent_rgb", None),
    float(st.session_state["cover_headline_scale"]),
    float(st.session_state["cover_subheadline_scale"]),
    bool(st.session_state.get("ai_cover_png_bytes")),
    len(st.session_state.get("ai_cover_png_bytes") or b""),
    len(active_logo_bytes or b""),
    tuple((st.session_state.get("tpt_listing_meta") or {}).get("subject_areas", [])),
    getattr(listing_plan, "title", ""),
    getattr(listing_plan, "tags", ""),
    getattr(listing_plan, "description", ""),
)

if st.session_state.get("std_art_cache_key") != art_cache_key:
    st.session_state["std_artifacts"] = _build_standard_artifacts(
        pages_data=pages_data,
        cfg=cfg,
        effective_font_path=effective_font_path,
        include_answer_key=include_answer_key,
        categories_map=categories_map,
        seed_val=int(seed),
        cover_plan=cover_plan,
        listing_plan=listing_plan,
        ai_cover_bytes=st.session_state.get("ai_cover_png_bytes"),
        headline_scale=float(st.session_state["cover_headline_scale"]),
        subheadline_scale=float(st.session_state["cover_subheadline_scale"]),
        logo_bytes=active_logo_bytes,
    )
    st.session_state["std_art_cache_key"] = art_cache_key

art = st.session_state["std_artifacts"]
full_pdf = art["full_pdf"]
preview_pdf = art["preview_pdf"]
cover_png = _ensure_valid_image_bytes(
    art.get("cover_png"),
    fallback_title=getattr(cover_plan, "headline", "KINDERGARTEN MATH"),
    fallback_sub=getattr(cover_plan, "subheadline", "US Curriculum • Medium"),
    font_path=effective_font_path,
    logo_bytes=active_logo_bytes,
)
preview_pngs = art["preview_pngs"]
listing_kit = art["listing_kit"]
zip_bytes = art["zip_bytes"]

st.subheader(f"📥 ดาวน์โหลดไฟล์ทั้งหมด ({len(pages_data)} หน้าใบงาน)")
d1, d2, d3, d4 = st.columns(4)
with d1:
    st.download_button(
        "📄 ดาวน์โหลด PDF ทั้งชุด",
        data=full_pdf,
        file_name=f"math_worksheet_seed_{seed}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "👀 พรีวิว TpT 4 หน้า (PDF)",
        data=preview_pdf,
        file_name=f"tpt_4_page_preview_seed_{seed}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
with d3:
    st.download_button(
        "🖼️ ดาวน์โหลดปก 1:1 (PNG)",
        data=cover_png,
        file_name="cover_1x1_square.png",
        mime="image/png",
        use_container_width=True,
    )
with d4:
    st.download_button(
        "📦 ดาวน์โหลด ZIP แพ็กเกจ TpT",
        data=zip_bytes,
        file_name=f"happy_paws_bundle_seed_{seed}.zip",
        mime="application/zip",
        use_container_width=True,
    )

with st.expander("📁 จัดการรูปภาพบน GitHub (ยืนยันอัปโหลด / ค้นหาลบรูปเดี่ยว / ลบทั้งโฟลเดอร์)", expanded=False):
    gh_folder = st.text_input(
        "โฟลเดอร์เป้าหมายบน GitHub",
        value="assets/animals",
        key="gh_target_folder_input",
    ).strip("/")
    gh_mgr = _get_github_manager(folder=gh_folder or "assets/animals")

    if gh_mgr is None:
        st.warning("ยังไม่ได้ตั้งค่า `GITHUB_TOKEN` หรือ `GITHUB_REPO` ใน Secrets / Environment ของแอปครับ")
    else:
        st.caption(f"Repo: `{gh_mgr.repo}` | Branch: `{gh_mgr.branch}` | Folder: `{gh_mgr.base_folder or '(root)'}`")

        st.markdown("#### 1. อัปโหลดรูปภาพขึ้น GitHub (ต้องติ๊กยืนยันก่อน)")
        gh_up_files = st.file_uploader(
            "เลือกไฟล์ภาพ (จะใช้รูปเดิมไปก่อนหรืออัปชุดที่ตั้งชื่อใหม่แล้วก็ได้)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="gh_panel_uploader",
        )
        if gh_up_files:
            for uf in gh_up_files:
                st.write(f"- `{uf.name}` ({round(len(uf.getvalue()) / 1024, 1)} KB)")
            gh_confirm_up = st.checkbox("ยืนยันว่าต้องการอัปโหลดไฟล์เหล่านี้ขึ้น GitHub", key="gh_confirm_upload_chk")
            if st.button("ยืนยันและอัปโหลดขึ้น GitHub", disabled=not gh_confirm_up, key="gh_confirm_upload_btn"):
                try:
                    for uf in gh_up_files:
                        gh_mgr.upload_file(uf.name, uf.getvalue(), folder=gh_mgr.base_folder)
                    st.session_state["gh_manage_msg"] = f"อัปโหลดไฟล์ขึ้น GitHub สำเร็จ {len(gh_up_files)} ไฟล์"
                    st.rerun()
                except Exception as e:
                    st.error(f"อัปโหลดไม่สำเร็จ: {e}")

        st.divider()
        st.markdown("#### 2. ค้นหาและลบภาพเดี่ยวบน GitHub")
        gh_kw = st.text_input("ค้นหาชื่อไฟล์หรือชื่อสัตว์", value="", placeholder="เช่น bunny, panda, fox", key="gh_search_kw")
        try:
            gh_matches = gh_mgr.search_files(gh_kw, folder=gh_mgr.base_folder)
            if not gh_matches:
                st.info("ไม่พบไฟล์ในโฟลเดอร์นี้")
            for f_item in gh_matches:
                gc1, gc2 = st.columns([4, 1])
                with gc1:
                    st.write(f"`{f_item['path']}`")
                with gc2:
                    if st.button("ลบภาพนี้", key=f"gh_del_item_{f_item['sha']}"):
                        try:
                            gh_mgr.delete_file(f_item["path"])
                            st.session_state["gh_manage_msg"] = f"ลบภาพ `{f_item['name']}` บน GitHub แล้ว"
                            st.rerun()
                        except Exception as e:
                            st.error(f"ลบภาพไม่สำเร็จ: {e}")
        except Exception as e:
            st.error(f"ดึงรายการไฟล์จาก GitHub ไม่สำเร็จ: {e}")

        st.divider()
        st.markdown("#### 3. ลบทั้งโฟลเดอร์บน GitHub")
        gh_confirm_del_folder = st.checkbox(
            f"ยืนยันว่าต้องการลบไฟล์ทั้งหมดในโฟลเดอร์ `{gh_mgr.base_folder or '(root)'}`",
            key="gh_confirm_del_folder_chk",
        )
        if st.button("ลบทั้งโฟลเดอร์", disabled=not gh_confirm_del_folder, key="gh_confirm_del_folder_btn"):
            try:
                removed_n = gh_mgr.delete_folder(folder=gh_mgr.base_folder)
                st.session_state["gh_manage_msg"] = f"ลบไฟล์ในโฟลเดอร์ `{gh_mgr.base_folder or '(root)'}` แล้ว {removed_n} ไฟล์"
                st.rerun()
            except Exception as e:
                st.error(f"ลบโฟลเดอร์ไม่สำเร็จ: {e}")

section_labels = [
    "🎨 หน้าสร้างหน้าปก 1:1 & AI",
    "⚡ พรีวิว 1 ใบ (ฟอนต์/ภาพ/กรอบเร็ว)",
    "📄 พรีวิวทุกหน้า & เฉลย",
    "🛍️ ชื่อเรื่อง & รายละเอียดมาตรฐาน TpT",
    "🧬 Clone Worksheet (ก็อปปี้ต้นฉบับ)",
    "🩺 QA & Sales Audit (ตรวจก่อนขาย)",
]

if st.session_state.get("current_section") not in section_labels:
    st.session_state["current_section"] = section_labels[0]

selected_section = st.radio(
    "เลือกส่วนทำงาน",
    section_labels,
    index=section_labels.index(st.session_state["current_section"]),
    horizontal=True,
    label_visibility="collapsed",
)
if selected_section != st.session_state["current_section"]:
    st.session_state["current_section"] = selected_section

if selected_section == section_labels[0]:
    st.session_state["current_section"] = section_labels[0]
    c_left, c_right = st.columns([1.05, 1.35])

    with c_left:
        st.markdown("### หน้าปก 1:1 สไตล์ TpT (1200x1200 px)")
        st.image(cover_png, use_container_width=True)
        st.caption(f"แหล่งปก: {getattr(cover_plan, 'source', 'Standard Local Design')} | จำนวนหน้า: {len(pages_data)} PAGES")

        st.markdown("#### โลโก้ร้านมุมล่างขวา (บันทึกถาวรจนกว่าจะกดลบ)")
        logo_upload = st.file_uploader(
            "อัปโหลดโลโก้ร้าน (PNG / JPG / WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=False,
            key="persistent_logo_uploader",
        )
        if logo_upload is not None:
            raw_up_logo = logo_upload.getvalue()
            if _save_persistent_logo_bytes(raw_up_logo):
                active_logo_bytes = raw_up_logo
                st.session_state["ai_cover_png_bytes"] = None
                st.session_state.pop("std_art_cache_key", None)
                st.session_state["logo_manage_msg"] = "บันทึกโลโก้ถาวรแล้ว (จะอยู่ตลอดไปจนกว่าจะกดลบโลโก้)"
                st.rerun()

        b_lg1, b_lg2 = st.columns([1.3, 1.0])
        with b_lg1:
            if active_logo_bytes:
                st.caption("✅ มีโลโก้ที่บันทึกไว้ใช้งานบนมุมล่างขวาแล้ว")
            else:
                st.caption("ℹ️ ยังไม่มีโลโก้ (แสดงชื่อร้าน Happy Paws Learning ฝั่งซ้าย)")
        with b_lg2:
            if active_logo_bytes and st.button("🗑️ ลบโลโก้ออก", key="remove_logo_btn", use_container_width=True):
                _clear_persistent_logo()
                active_logo_bytes = None
                st.session_state["ai_cover_png_bytes"] = None
                st.session_state.pop("std_art_cache_key", None)
                st.session_state["logo_manage_msg"] = "ลบโลโก้ออกจากระบบแล้ว"
                st.rerun()

        if st.session_state["logo_manage_msg"]:
            st.caption(st.session_state["logo_manage_msg"])

        st.markdown("#### 4. สร้างภาพหน้าปกโหมดฟรี (Free Tier)")
        ai_cov_prompt = st.text_input(
            "คำสั่งเพิ่มเติมสำหรับหน้าปก",
            value="",
            key="ai_cover_custom_prompt",
        )
        b_ai1, b_ai2 = st.columns(2)
        with b_ai1:
            if st.button("🤖 สร้างภาพหน้าปก (โหมดฟรี)", type="primary", use_container_width=True, key="gen_ai_cover_btn"):
                conn_now = st.session_state["gemini_conn_state"]
                with st.spinner("กำลังสร้างภาพหน้าปก 1:1 โหมดฟรี..."):
                    gen_b, gen_msg = _generate_real_ai_cover_image(
                        cfg=cfg,
                        cover_plan=cover_plan,
                        api_key=conn_now.get("api_key") or active_gemini_key,
                        model_name=conn_now.get("model") or LATEST_GEMINI_MODEL,
                        custom_prompt=ai_cov_prompt,
                        font_path=effective_font_path,
                        logo_bytes=active_logo_bytes,
                    )
                if gen_b:
                    st.session_state["ai_cover_png_bytes"] = gen_b
                st.session_state["ai_cover_msg"] = gen_msg
                st.session_state.pop("std_art_cache_key", None)
                st.rerun()

        if st.button("✨ เจนพื้นหลังปกด้วย Gemini Image (ของจริง)", use_container_width=True, key="gen_real_gemini_img_cover_btn"):
            conn_now = st.session_state["gemini_conn_state"]
            sample_imgs = []
            for _, pb in (preview_pngs or [])[:2]:
                try:
                    sample_imgs.append(Image.open(io.BytesIO(pb)).convert("RGB"))
                except Exception:
                    pass
            lg_pil = None
            if active_logo_bytes:
                try:
                    lg_pil = Image.open(io.BytesIO(active_logo_bytes)).convert("RGBA")
                except Exception:
                    pass
            with st.spinner("กำลังให้ Gemini Image วาดภาพปกของจริง..."):
                cov_img, cov_msg = generate_real_cover_with_gemini(
                    api_key=conn_now.get("api_key") or active_gemini_key,
                    title=cover_plan.headline,
                    grade_level=grade_short,
                    theme_style=ai_cov_prompt or "Cute Pastel Classroom",
                    sample_pages=sample_imgs,
                    logo_img=lg_pil,
                    aspect_ratio="1:1",
                )
            if cov_img is not None:
                buf_c = io.BytesIO()
                cov_img.save(buf_c, format="PNG")
                st.session_state["ai_cover_png_bytes"] = buf_c.getvalue()
                st.session_state.pop("std_art_cache_key", None)
            st.session_state["ai_cover_msg"] = cov_msg
            st.rerun()

    with c_right:
        st.markdown("### แก้ไขข้อความ และขนาดฟอนต์บนปก (อยู่หน้าเดิมทันที)")

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            h1_scale_val = st.slider(
                "ขนาดฟอนต์หัวข้อใหญ่",
                min_value=0.8,
                max_value=1.6,
                value=float(st.session_state["cover_headline_scale"]),
                step=0.05,
                key="cov_h1_scale_slider",
            )
            if h1_scale_val != st.session_state["cover_headline_scale"]:
                st.session_state["cover_headline_scale"] = h1_scale_val
                st.session_state["ai_cover_png_bytes"] = None
                st.session_state.pop("std_art_cache_key", None)
                st.rerun()
        with s_col2:
            h2_scale_val = st.slider(
                "ขนาดฟอนต์หัวข้อรอง",
                min_value=0.8,
                max_value=1.5,
                value=float(st.session_state["cover_subheadline_scale"]),
                step=0.05,
                key="cov_h2_scale_slider",
            )
            if h2_scale_val != st.session_state["cover_subheadline_scale"]:
                st.session_state["cover_subheadline_scale"] = h2_scale_val
                st.session_state["ai_cover_png_bytes"] = None
                st.session_state.pop("std_art_cache_key", None)
                st.rerun()

        st.divider()
        st.markdown("#### ปรับข้อความบนปกโดยตรง (อัปเดตแล้วอยู่หน้าเดิม)")
        h1_edit = st.text_input("หัวข้อใหญ่บนปก", value=cover_plan.headline, key="cov_h1")
        h2_edit = st.text_input("หัวข้อรองบนปก", value=cover_plan.subheadline, key="cov_h2")
        b_edit = st.text_input("ข้อความป้ายเด่นบนปก", value=cover_plan.badge_text, key="cov_badge")
        if st.button("อัปเดตข้อความบนปก", key="cov_save_btn", use_container_width=True):
            cover_plan.headline = h1_edit.strip() or cover_plan.headline
            cover_plan.subheadline = h2_edit.strip() or cover_plan.subheadline
            cover_plan.badge_text = b_edit.strip() or cover_plan.badge_text
            cover_plan.source = "Custom Edited"
            st.session_state["cover_plan"] = cover_plan
            st.session_state["ai_cover_png_bytes"] = None
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

        theme_note = st.text_input(
            "พล็อตหรือธีมให้ Gemini ช่วยคิดข้อความปก + รายละเอียด TpT",
            value="",
            key="gemini_cover_note",
        )
        if st.button("✨ ให้ Gemini คิดข้อความปก + ชื่อเรื่อง + รายละเอียดมาตรฐาน", use_container_width=True):
            conn_now = st.session_state["gemini_conn_state"]
            if not conn_now["connected"] and active_gemini_key:
                ok, mdl, msg = test_and_cache_gemini_connection(active_gemini_key)
                st.session_state["gemini_conn_state"] = {
                    "connected": ok,
                    "api_key": active_gemini_key,
                    "model": mdl,
                    "message": msg,
                }
                conn_now = st.session_state["gemini_conn_state"]
            with st.spinner("กำลังให้ Gemini ออกแบบข้อความบนปกและรายละเอียดมาตรฐาน..."):
                new_cov, new_lst = generate_gemini_cover_and_listing(
                    cfg=cfg,
                    pages=pages_data,
                    api_key=conn_now["api_key"] or active_gemini_key,
                    model_name=conn_now["model"],
                    custom_theme_note=theme_note,
                )
                st.session_state["cover_plan"] = new_cov
                st.session_state["listing_plan"] = new_lst
                st.session_state["tpt_listing_meta"] = _analyze_tpt_listing_metadata(cfg, pages_data, new_lst)
                st.session_state["ai_cover_png_bytes"] = None
                st.session_state.pop("std_art_cache_key", None)
                st.rerun()

elif selected_section == section_labels[1]:
    st.session_state["current_section"] = section_labels[1]
    st.markdown("### หน้าพรีวิวใบงาน 1 ใบ (เรนเดอร์เร็วทันใจเวลาเปลี่ยนฟอนต์ เปลี่ยนภาพ เปลี่ยนกรอบ)")
    p1_c1, p1_c2, p1_c3, p1_c4 = st.columns([1.3, 1.2, 0.9, 1.0])

    with p1_c1:
        quick_font = st.selectbox(
            "🔤 ฟอนต์ (15 แบบ TpT)",
            combined_font_names,
            index=combined_font_names.index(current_font_choice),
            key="quick_1p_font",
        )
        if quick_font != st.session_state["active_font_choice"]:
            st.session_state["active_font_choice"] = quick_font
            _save_persisted_state({"active_font_choice": quick_font})
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    with p1_c2:
        frame_keys_list = list(FRAME_OPTIONS.keys())
        cur_fr_choice = (
            st.session_state["active_frame_choice"]
            if st.session_state["active_frame_choice"] in frame_keys_list
            else frame_keys_list[0]
        )
        quick_frame = st.selectbox(
            "🖼️ กรอบใบงาน",
            frame_keys_list,
            index=frame_keys_list.index(cur_fr_choice),
            key="quick_1p_frame",
        )
        if quick_frame != st.session_state["active_frame_choice"]:
            st.session_state["active_frame_choice"] = quick_frame
            st.session_state["frame_dropdown_main"] = quick_frame
            _save_persisted_state({"active_frame_choice": quick_frame})
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    max_pg_len = max(1, len(pages_data))
    default_pg_val = min(max_pg_len, max(1, int(st.session_state.get("quick_1p_num", 1))))
    with p1_c3:
        quick_pg_num = st.number_input(
            "เลือกหน้า",
            min_value=1,
            max_value=max_pg_len,
            value=default_pg_val,
            key="quick_1p_num",
        )
    safe_pg_num = min(max_pg_len, max(1, int(quick_pg_num)))

    with p1_c4:
        st.write("")
        if st.button("🖼️ สุ่มเปลี่ยนภาพหน้านี้", key="quick_1p_reimg_btn", use_container_width=True):
            upd_pgs = copy.deepcopy(pages_data)
            upd_pgs[safe_pg_num - 1] = rebind_page_to_categories(
                upd_pgs[safe_pg_num - 1],
                categories_map,
                selected_categories,
                seed_salt=random.SystemRandom().randint(10, 9999999),
            )
            st.session_state["std_pages_data"] = upd_pgs
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    single_cfg = _build_safe_config(
        grade_level=cfg.grade_level,
        subject=cfg.subject,
        topic_choice=cfg.topic_choice,
        custom_topic=cfg.custom_topic,
        difficulty=cfg.difficulty,
        selected_topics=cfg.selected_topics,
        selected_categories=cfg.selected_categories,
        total_pages=len(pages_data),
        seed=cfg.seed,
        variant_offset=int(getattr(cfg, "variant_offset", 0) or 0),
        topic_order_mode=cfg.topic_order_mode,
        include_answer_key=False,
        frame_style=st.session_state["active_frame_choice"],
        font_choice=st.session_state["active_font_choice"],
    )
    single_font_path = _resolve_font_override(st.session_state["active_font_choice"], custom_font_path, tpt_15_map)
    one_pdf = render_pdf_from_pages(
        pages_data,
        single_cfg,
        custom_font_path=single_font_path,
        page_subset=[safe_pg_num],
        include_answer_key=False,
    )
    one_png_list = _render_pdf_to_png_bytes_list(one_pdf, zoom=1.45, page_indices=[0])
    if one_png_list:
        st.image(
            one_png_list[0][1],
            caption=f"หน้า {safe_pg_num} • กรอบ: {st.session_state['active_frame_choice']} • ฟอนต์: {st.session_state['active_font_choice']}",
            use_container_width=True,
        )

elif selected_section == section_labels[2]:
    st.session_state["current_section"] = section_labels[2]
    total_pdf_pages = len(pages_data) * (2 if include_answer_key else 1)
    per_batch = 12
    num_batches = max(1, math.ceil(total_pdf_pages / per_batch))
    batch_idx = st.selectbox(
        f"เลือกช่วงหน้าพรีวิว (ทั้งหมด {total_pdf_pages} หน้า)",
        list(range(num_batches)),
        format_func=lambda b: f"หน้า {b * per_batch + 1} – {min((b + 1) * per_batch, total_pdf_pages)}",
    )

    rendered_batch = _render_pdf_to_png_bytes_list(
        full_pdf,
        zoom=1.15,
        page_indices=list(range(batch_idx * per_batch, min(total_pdf_pages, (batch_idx + 1) * per_batch))),
    )
    if rendered_batch:
        view_cols = st.columns(3)
        for col_i, (pdf_pg_num, png_b) in enumerate(rendered_batch):
            lbl = f"ใบงาน หน้า {pdf_pg_num}" if pdf_pg_num <= len(pages_data) else f"เฉลย หน้า {pdf_pg_num - len(pages_data)}"
            with view_cols[col_i % 3]:
                st.image(_ensure_valid_image_bytes(png_b, fallback_title=lbl), caption=lbl, use_container_width=True)
    else:
        st.info("ดาวน์โหลดไฟล์ PDF เพื่อเปิดดูครบทุกหน้าครับ")

elif selected_section == section_labels[3]:
    st.session_state["current_section"] = section_labels[3]
    st.caption(f"แหล่งข้อมูลปัจจุบัน: {getattr(listing_plan, 'source', 'Analyzed From Actual Pages')}")

    if "tpt_listing_meta" not in st.session_state or not st.session_state.get("tpt_listing_meta"):
        st.session_state["tpt_listing_meta"] = _analyze_tpt_listing_metadata(cfg, pages_data, listing_plan)
    tpt_meta = st.session_state["tpt_listing_meta"]

    c_tpt1, c_tpt2 = st.columns([2.2, 1.0])
    with c_tpt1:
        st.markdown("### 🏷️ Math Sub Areas (วิเคราะห์จากใบงานจริง • สูงสุด 3 หมวด)")
    with c_tpt2:
        if st.button("🔍 วิเคราะห์ใบงานใหม่ทั้งหมด", key="reanalyze_tpt_meta_btn", use_container_width=True):
            re_meta = _analyze_tpt_listing_metadata(cfg, pages_data, None)
            st.session_state["tpt_listing_meta"] = re_meta
            listing_plan.title = re_meta["title"]
            listing_plan.tags = re_meta["tags"]
            listing_plan.description = re_meta["description"]
            listing_plan.source = "Analyzed From Actual Pages"
            st.session_state["listing_plan"] = listing_plan
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    default_subs = [s for s in tpt_meta.get("subject_areas", []) if s in TPT_MATH_SUB_AREAS][:3]
    selected_subs = st.multiselect(
        "Math Sub Areas (ตรงตามตัวเลือกหมวด Math บน TpT สูงสุด 3 หมวด)",
        options=TPT_MATH_SUB_AREAS,
        default=default_subs or ["Arithmetic"],
        max_selections=3,
        key="tpt_subject_areas_select",
    )

    for row in tpt_meta.get("analysis", {}).get("details", []):
        st.caption(f"• **{row['subject']}**: {row['reason']}")

    st.divider()
    edited_title = st.text_input(
        f"TpT Title (มาตรฐานสูงสุด 100 ตัวอักษร • ปัจจุบัน {len(listing_plan.title)}/100)",
        value=listing_plan.title,
        max_chars=100,
        key="lst_title_in",
    )
    edited_tags = st.text_area("TpT Tags", value=listing_plan.tags, height=80, key="lst_tags_in")
    edited_desc = st.text_area("TpT Description", value=listing_plan.description, height=340, key="lst_desc_in")
    if st.button("บันทึก Sub Areas, ชื่อเรื่อง & รายละเอียดนี้ลงไฟล์ ZIP", type="primary", key="lst_save_btn"):
        clean_subs = list(selected_subs)[:3] if selected_subs else ["Arithmetic"]
        listing_plan.title = edited_title.strip()[:100] or listing_plan.title
        listing_plan.tags = edited_tags.strip() or listing_plan.tags
        listing_plan.description = edited_desc.strip() or listing_plan.description
        listing_plan.source = "Custom Edited"
        tpt_meta["subject_areas"] = clean_subs
        tpt_meta["title"] = listing_plan.title
        tpt_meta["tags"] = listing_plan.tags
        tpt_meta["description"] = listing_plan.description
        st.session_state["listing_plan"] = listing_plan
        st.session_state["tpt_listing_meta"] = tpt_meta
        st.session_state.pop("std_art_cache_key", None)
        st.success(f"อัปเดต Math Sub Areas ({', '.join(clean_subs)}), ชื่อเรื่อง และรายละเอียดลงแพ็กเกจ ZIP เรียบร้อยแล้ว")
        st.rerun()

elif selected_section == section_labels[4]:
    st.session_state["current_section"] = section_labels[4]
    reanalyze_cnt = _sync_clone_state_when_file_or_reanalyze_changes()

    cl_top1, cl_top2 = st.columns([3.0, 1.2])
    with cl_top1:
        st.caption(
            "ทุกไฟล์ที่อัปโหลดจะถูกสแกนและวิเคราะห์รูปแบบใหม่ทุกครั้งเพื่อสร้างใบงานใหม่ตามไฟล์จริง "
            "โดยบังคับขอบเขตให้อยู่ในหน้ากระดาษเสมอ"
        )
    with cl_top2:
        if st.button("🔄 ล้างผลเดิม & วิเคราะห์ไฟล์ใหม่", key="force_reanalyze_clone_btn", use_container_width=True):
            st.session_state["clone_reanalyze_counter"] = int(st.session_state.get("clone_reanalyze_counter", 0)) + 1
            st.session_state["clone_force_next_run"] = True
            _clear_clone_session_keys(keep_counter=True)
            st.session_state.pop("std_art_cache_key", None)
            st.rerun()

    force_flag = bool(st.session_state.pop("clone_force_next_run", False))
    conn_now = st.session_state.get("gemini_conn_state", {})
    _invoke_clone_worksheet_ui(
        api_key=conn_now.get("api_key") or active_gemini_key,
        reanalyze_counter=int(st.session_state.get("clone_reanalyze_counter", 0)),
        force_reanalyze=force_flag,
    )

else:
    st.session_state["current_section"] = section_labels[5]
    conn_now = st.session_state.get("gemini_conn_state", {})
    qa_items = []
    for pg in pages_data:
        raw_it = getattr(pg, "items", []) or []
        qa_items.append([
            {
                "prompt": f"{it.get('left_n', '')} {it.get('op_sym', '+')} {it.get('right_n', '')} ="
                if "left_n" in it and "right_n" in it
                else str(it.get("prompt", it.get("clue", ""))),
                "answer": str(it.get("answer", "")),
            }
            for it in raw_it
            if isinstance(it, dict)
        ])
    qa_imgs = []
    for _, pb in (preview_pngs or [])[:3]:
        try:
            qa_imgs.append(Image.open(io.BytesIO(pb)).convert("RGB"))
        except Exception:
            pass
    render_qa_audit_ui(
        api_key=conn_now.get("api_key") or active_gemini_key,
        pages_items=qa_items or None,
        sample_images=qa_imgs or None,
        title=getattr(listing_plan, "title", ""),
        description=getattr(listing_plan, "description", ""),
        grade_level=grade_short,
    )
