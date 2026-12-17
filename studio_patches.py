from __future__ import annotations

import copy
import random
import re
import textwrap
from collections import Counter
from functools import wraps
from pathlib import Path
from typing import Any

import streamlit as st
from reportlab.lib import colors
from reportlab.pdfgen import canvas

import worksheet_generator as wg

_FALLBACK_NAMES = [
    "Puppy", "Kitten", "Bear", "Bunny", "Fox",
    "Owl", "Frog", "Turtle", "Duck", "Panda",
]

_IRREGULAR_PLURALS = {
    "sloth": "sloths",
    "rhinoceros": "rhinoceroses",
    "hippopotamus": "hippopotamuses",
    "octopus": "octopuses",
    "deer": "deer",
    "sheep": "sheep",
    "fish": "fish",
    "goose": "geese",
    "mouse": "mice",
    "ox": "oxen",
}

# หมวด Subject Area ของ TPT (อ้างอิงเมนูหมวด Math ที่ตั้งค่าบน TPT)[span_1](start_span)[span_1](end_span)[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)
TPT_MATH_SUBJECT_AREAS: dict[str, dict[str, Any]] = {
    "Basic Operations": {
        "keywords": ["together", "add", "plus", "gives", "left", "subtract", "minus", "multiply", "divide"],
        "default_reason": "มีโจทย์การรวมกลุ่ม (บวก) และการหักออก/แจกออก (ลบ) พื้นฐาน",
    },
    "Numbers": {
        "keywords": ["how many", "count", "group", "shells", "one group", "another has", "even", "odd", "greater"],
        "default_reason": "เน้นการนับจำนวน การเปรียบเทียบจำนวน และการจัดการจำนวน",
    },
    "Arithmetic": {
        "keywords": ["together", "left", "how many", "total"],
        "default_reason": "เป็นเลขคณิตพื้นฐานสำหรับฝึกคำนวณและตีความโจทย์",
    },
    "Mental Math": {
        "keywords": ["how many", "left", "together"],
        "default_reason": "เหมาะสำหรับฝึกคิดเลขและนึกภาพตามจำนวน",
    },
    "Math Test Prep": {
        "keywords": ["exact answer", "read each", "problem"],
        "default_reason": "ฝึกอ่านจับใจความและหาคำตอบที่ถูกต้องแบบโจทย์ฝึกทักษะ",
    },
    "Other (Math)": {
        "keywords": ["maze", "logic", "clue", "puzzle"],
        "default_reason": "มีโจทย์แนวตรรกะ/เขาวงกต/ปริศนาตัวเลขที่ช่วยต่อยอดการคิดวิเคราะห์",
    },
    "Measurement": {"keywords": ["inch", "cm", "meter", "gram", "liter", "long", "heavy", "time"], "default_reason": "เกี่ยวกับการวัด"},
    "Money Math": {"keywords": ["dollar", "cent", "coin", "buy", "cost", "price", "change"], "default_reason": "เกี่ยวกับเงินและการซื้อขาย"},
    "Geometry": {"keywords": ["shape", "circle", "square", "triangle", "angle", "area", "perimeter"], "default_reason": "เกี่ยวกับรูปทรงและเรขาคณิต"},
    "Graphing": {"keywords": ["graph", "chart", "bar", "plot", "tally"], "default_reason": "เกี่ยวกับกราฟและแผนภูมิ"},
    "Place Value": {"keywords": ["tens", "ones", "hundreds", "place value", "digit"], "default_reason": "เกี่ยวกับค่าประจำหลัก"},
    "Fractions": {"keywords": ["half", "quarter", "fraction", "third", "out of"], "default_reason": "เกี่ยวกับเศษส่วน"},
    "Decimals": {"keywords": ["decimal", "point", "."], "default_reason": "เกี่ยวกับทศนิยม"},
}


def _grade_tag(cfg) -> str:
    meta = wg.GRADE_LEVELS.get(getattr(cfg, "grade_level", ""), {})
    return str(meta.get("grade_tag") or "Kindergarten")


def _safe_ascii_label(txt: str, fallback: str = "") -> str:
    raw = wg._sanitize_text(str(txt or ""))
    clean = "".join(ch if (32 <= ord(ch) < 127) else " " for ch in raw)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if clean else fallback


def _clean_src_name(src, rng: random.Random) -> str:
    cand_raw = ""
    if isinstance(src, (list, tuple)):
        if len(src) >= 1 and str(src[0] or "").strip():
            cand_raw = str(src[0]).strip()
        if (not cand_raw or cand_raw.lower() in {"cat", "none", "animal", "animals"}) and len(src) >= 2 and src[1]:
            cand_raw = Path(str(src[1])).stem

    cleaned = re.sub(r"^(capture|img|image|photo|screenshot|untitled|scan)[_\s-]*", "", cand_raw, flags=re.I)
    cleaned = re.sub(r"[_\s-]*\d+$", "", cleaned)
    cleaned = re.sub(r"[_-]+", " ", cleaned).strip()
    cleaned = _safe_ascii_label(cleaned, "")
    if not cleaned or cleaned.lower() in {"none", "cat", "animal", "animals"} or re.fullmatch(r"[\d\s]+", cleaned):
        return rng.choice(_FALLBACK_NAMES)
    return " ".join(w.capitalize() for w in cleaned.split())


def _pluralize_noun(word: str, count: int) -> str:
    w = str(word or "item").strip()
    low = w.lower()
    if count == 1:
        return _IRREGULAR_PLURALS.get(low, w) if low in ("deer", "sheep", "fish") else w
    if low in _IRREGULAR_PLURALS:
        pl = _IRREGULAR_PLURALS[low]
        return pl.capitalize() if w[:1].isupper() else pl
    if low.endswith("y") and len(w) > 1 and low[-2] not in "aeiou":
        return f"{w[:-1]}ies"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return f"{w}es"
    return f"{w}s"


def _grade_bounds(grade_tag: str, difficulty: str) -> tuple[int, int]:
    diff = str(difficulty or "Medium")
    if grade_tag == "Pre-K":
        return (1, 3 if diff == "Easy" else (4 if diff == "Medium" else 5))
    if grade_tag == "Kindergarten":
        return (1, 6 if diff == "Easy" else (10 if diff == "Medium" else 12))
    if grade_tag == "Grade 1":
        return (1, 10 if diff == "Easy" else (18 if diff == "Medium" else 20))
    if grade_tag == "Grade 2":
        return (5, 25 if diff == "Easy" else (45 if diff == "Medium" else 60))
    return (10, 50 if diff == "Easy" else (85 if diff == "Medium" else 100))


def _resolve_single_topic_kind(topic_key: str, cfg) -> tuple[str, str, str]:
    """คืน (format_kind, ชื่อเรื่อง, คำสั่ง) ของหัวข้อที่เลือกโดยไม่ปนหัวข้ออื่น"""
    grade_tag = _grade_tag(cfg)
    custom_txt = _safe_ascii_label(str(getattr(cfg, "custom_topic", "") or "").strip(), "")

    if topic_key == "CUSTOM_TOPIC" and custom_txt:
        low_t = custom_txt.lower()
        if any(k in low_t for k in ("maze", "เขาวงกต")):
            return ("maze_path", custom_txt, "Follow the maze rule from START to END.")
        if any(k in low_t for k in ("logic", "logizz", "puzzle", "ตรรกะ")):
            return ("logic_grid", custom_txt, "Find the value of each picture using the logic puzzle clues.")
        if any(k in low_t for k in ("word", "story", "โจทย์ปัญหา", "เรื่องเล่า")):
            return ("word_problem", custom_txt, "Read each story problem and write the exact answer.")
        if any(k in low_t for k in ("count", "นับ")):
            if grade_tag == "Pre-K":
                return ("prek_spot_count", custom_txt, "Count the pictures and write the number.")
            if grade_tag == "Grade 1":
                return ("g1_tenframe_count", custom_txt, "Count the grouped objects and write the total.")
            return ("count_box", custom_txt, "Count the objects and write the number.")
        if any(k in low_t for k in ("sub", "minus", "ลบ")):
            return ("g3_high_sub" if grade_tag == "Grade 3" else "sub_row", custom_txt, "Subtract carefully and write the answer.")
        return ("g3_multi_add" if grade_tag == "Grade 3" else "add_row", custom_txt, "Solve each problem carefully.")

    grade_map = wg.get_topics_for_grade(getattr(cfg, "grade_level", "Kindergarten (Ages 5-6)"))
    if topic_key in grade_map:
        raw_title, raw_inst, raw_kind = grade_map[topic_key]
        clean_title = raw_title.split(". ", 1)[-1] if ". " in raw_title else raw_title
        return (
            str(raw_kind),
            _safe_ascii_label(clean_title, "Math Practice"),
            _safe_ascii_label(raw_inst, "Solve each problem carefully."),
        )

    return ("add_row", "Math Practice", "Solve each problem carefully.")


def analyze_pages_for_tpt(pages: list, max_select: int = 3) -> dict[str, Any]:
    """
    วิเคราะห์รายการหน้าใบงานจริงเพื่อหา TPT Subject Area (สูงสุด 3 ตัว)[span_4](start_span)[span_4](end_span)
    พร้อมเหตุผลว่าตรงกับส่วนไหนของใบงาน
    """
    add_count = 0
    sub_count = 0
    visual_count = 0
    total_items = 0
    numbers_seen: list[int] = []
    kinds_seen: Counter[str] = Counter()
    texts: list[str] = []

    for pg in pages or []:
        kind = str(getattr(pg, "format_kind", "") or "unknown")
        kinds_seen[kind] += 1
        title = str(getattr(pg, "title", "") or "")
        inst = str(getattr(pg, "instruction", "") or "")
        texts.append(f"{title} {inst}".lower())

        extra = getattr(pg, "extra", None)
        if isinstance(extra, dict):
            if "grid" in extra:
                for row in extra["grid"]:
                    for cell in row:
                        if isinstance(cell, int):
                            numbers_seen.append(cell)
            for k_num in ("val0", "val1", "val2", "final_answer", "ans_small"):
                if isinstance(extra.get(k_num), int):
                    numbers_seen.append(int(extra[k_num]))

        for it in getattr(pg, "items", []) or []:
            total_items += 1
            prompt = str(it.get("prompt") or it.get("clue") or "")
            texts.append(prompt.lower())

            if isinstance(it.get("visual"), dict) or kind in ("word_problem", "logic_grid", "maze_path"):
                visual_count += 1

            vis = it.get("visual") if isinstance(it.get("visual"), dict) else {}
            op_sym = str(vis.get("op") or it.get("op_sym") or "")
            if op_sym == "+" or re.search(r"\btogether\b|\bplus\b|\badd\b", prompt, flags=re.I):
                add_count += 1
            elif op_sym == "-" or re.search(r"\bleft\b|\bgives\b|\bminus\b|\bsubtract\b", prompt, flags=re.I):
                sub_count += 1

            for fld in ("left_n", "right_n", "a", "b", "total", "take"):
                if isinstance(it.get(fld), int):
                    numbers_seen.append(int(it[fld]))
            for ans_fld in ("answer",):
                m_ans = re.search(r"-?\d+", str(it.get(ans_fld) or ""))
                if m_ans:
                    numbers_seen.append(abs(int(m_ans.group(0))))

    full_text = " ".join(texts)
    max_num = max(numbers_seen) if numbers_seen else 10
    scores: Counter[str] = Counter()
    reasons: dict[str, str] = {}

    for subj, meta in TPT_MATH_SUBJECT_AREAS.items():
        sc = 0
        for kw in meta["keywords"]:
            if kw in full_text:
                sc += 1
        reasons[subj] = meta["default_reason"]

        if subj == "Basic Operations":
            if add_count > 0 or sub_count > 0:
                sc += 5 + (1 if add_count > 0 and sub_count > 0 else 0)
                reasons[subj] = (
                    f"ตรงกับโจทย์บวก ({add_count} ข้อ) และโจทย์ลบ ({sub_count} ข้อ) ที่ปรากฏในชุดใบงาน"
                    if (add_count > 0 and sub_count > 0)
                    else f"ตรงกับโจทย์การคำนวณพื้นฐานในชุดใบงาน ({max(add_count, sub_count)} ข้อ)"
                )
        elif subj == "Numbers":
            if max_num <= 20:
                sc += 4
                within_cap = 10 if max_num <= 10 else 20
                reasons[subj] = f"ตัวเลขในใบงานอยู่ในช่วงไม่เกิน {within_cap} (สูงสุด {max_num}) เหมาะกับการนับและจัดการจำนวน"
            else:
                sc += 2
                reasons[subj] = f"มีการใช้ตัวเลขสูงสุด {max_num} ในโจทย์และการนับจำนวน"
        elif subj == "Arithmetic":
            if total_items > 0:
                sc += 3
                reasons[subj] = f"มีโจทย์คำนวณรวม {total_items} ข้อใน {len(pages or [])} หน้าสำหรับฝึกเลขคณิต"
        elif subj == "Mental Math" and max_num <= 12:
            sc += 2
            reasons[subj] = f"ตัวเลขสูงสุด {max_num} ไม่ซับซ้อน ช่วยฝึกคิดเลขและนึกภาพตามจำนวน"
        elif subj == "Math Test Prep" and ("exact answer" in full_text or "read each" in full_text):
            sc += 2
            reasons[subj] = "มีคำสั่งให้อ่านโจทย์และเขียนคำตอบที่ถูกต้องแบบใบงานฝึกทักษะ"
        elif subj == "Other (Math)" and ("logic_grid" in kinds_seen or "maze_path" in kinds_seen):
            sc += 3
            reasons[subj] = "มีหน้าแบบฝึกหัดแนว Logic Clues หรือ Number Maze นอกเหนือจากโจทย์เลขทั่วไป"

        scores[subj] = sc

    priority_order = list(TPT_MATH_SUBJECT_AREAS.keys())
    ranked = sorted(
        [s for s, v in scores.items() if v > 0],
        key=lambda s: (-scores[s], priority_order.index(s)),
    )
    selected = ranked[:max_select]
    for fallback_s in ("Basic Operations", "Numbers", "Arithmetic"):
        if len(selected) >= max_select:
            break
        if fallback_s not in selected:
            selected.append(fallback_s)

    return {
        "selected": selected,
        "details": [
            {"subject": s, "score": scores[s], "reason": reasons[s]}
            for s in selected
        ],
        "stats": {
            "pages": len(pages or []),
            "total_items": total_items,
            "add_count": add_count,
            "sub_count": sub_count,
            "max_number": max_num,
            "visual_count": visual_count,
            "kinds": dict(kinds_seen),
        },
    }


def build_tpt_listing_metadata(pages: list, cfg) -> dict[str, Any]:
    """สร้าง Subject Area, Title และ Description ของ TPT จากชุด pages และ cfg ที่เจนจริง"""
    grade_tag = _grade_tag(cfg)
    diff = str(getattr(cfg, "difficulty", "Medium") or "Medium")
    analysis = analyze_pages_for_tpt(pages, max_select=3)
    st_info = analysis["stats"]
    selected_subjects = analysis["selected"]

    num_pages = max(1, int(st_info["pages"]))
    max_n = int(st_info["max_number"])
    within_bound = 10 if max_n <= 10 else (20 if max_n <= 20 else max_n)

    grade_map_tpt = {
        "Pre-K": "Pre-K & Kindergarten",
        "Kindergarten": "Kindergarten & 1st Grade",
        "Grade 1": "1st & 2nd Grade",
        "Grade 2": "2nd & 3rd Grade",
        "Grade 3": "3rd & 4th Grade",
    }
    grade_label = grade_map_tpt.get(grade_tag, f"{grade_tag}")

    kinds_dict = st_info.get("kinds") or {}
    if set(kinds_dict.keys()) == {"word_problem"}:
        topic_noun = "Story Word Problems"
    elif set(kinds_dict.keys()) == {"logic_grid"}:
        topic_noun = "Logic Puzzles"
    elif set(kinds_dict.keys()) == {"maze_path"}:
        topic_noun = "Number Maze Worksheets"
    else:
        topic_noun = "Math Worksheets"

    if st_info["add_count"] > 0 and st_info["sub_count"] > 0:
        op_phrase = "Addition & Subtraction "
    elif st_info["add_count"] > 0:
        op_phrase = "Addition "
    elif st_info["sub_count"] > 0:
        op_phrase = "Subtraction "
    else:
        op_phrase = ""

    visual_suffix = " with Visuals" if st_info["visual_count"] > 0 else ""
    title = f"{grade_label} {op_phrase}{topic_noun} Within {within_bound}{visual_suffix} ({diff})"
    title = _safe_ascii_label(title, f"{grade_label} Math Worksheets ({diff})")

    op_line = (
        f"- Mix of addition ({st_info['add_count']} items) and subtraction ({st_info['sub_count']} items) within {within_bound}"
        if (st_info["add_count"] > 0 and st_info["sub_count"] > 0)
        else f"- {op_phrase.strip() or 'Math'} practice problems within {within_bound}"
    )
    visual_line = (
        "- Visual counting strips and picture supports to help students count and solve independently\n"
        if st_info["visual_count"] > 0
        else ""
    )
    subject_match_lines = "\n".join(
        f"- {d['subject']}: {d['reason']}" for d in analysis["details"]
    )

    description = (
        f"Support young learners with this {num_pages}-page printable packet (plus {num_pages}-page Answer Key) "
        f"in {diff} level, tailored for {grade_label} ({grade_tag} curriculum alignment).\n\n"
        f"What's Included:\n"
        f"- {num_pages} Student Worksheet Pages (8.5\" x 11\", {diff} Level)\n"
        f"- {st_info['total_items']} total practice items across {num_pages} pages\n"
        f"{op_line}\n"
        f"{visual_line}"
        f"- {num_pages}-Page Complete Answer Key for quick checking\n\n"
        f"Recommended TPT Subject Areas (Up to 3):\n"
        f"{subject_match_lines}\n\n"
        f"Great For:\n"
        f"- {grade_label} Math Centers & Stations\n"
        f"- Morning Work, Homework & Small Group Practice\n"
        f"- No-Prep Printable Review & Sub Plans"
    )

    return {
        "subject_areas": selected_subjects,
        "analysis": analysis,
        "title": title,
        "description": description,
    }


def _sync_tpt_metadata_to_session(pages: list, cfg) -> dict[str, Any]:
    meta = build_tpt_listing_metadata(pages, cfg)
    try:
        st.session_state["tpt_listing_meta"] = meta
    except Exception:
        pass
    return meta


def _build_word_problem_item(
    idx: int,
    src,
    grade_tag: str,
    difficulty: str,
    rng: random.Random,
    variant_salt: int = 0,
) -> dict:
    label = _clean_src_name(src, rng)
    _, high = _grade_bounds(grade_tag, difficulty)
    pick_mode = (idx + variant_salt + rng.randint(0, 3)) % 3
    visual_data: dict | None = None

    if grade_tag == "Pre-K":
        hi = min(5, max(3, high))
        a = rng.randint(1, max(1, hi - 1))
        b = 1 if difficulty == "Easy" else rng.randint(1, max(1, hi - a))
        if pick_mode == 0:
            prompt = f"{label} has {a} {_pluralize_noun('sticker', a)} and gets {b} more. How many in all?"
            ans = str(a + b)
            visual_data = {"op": "+", "a": a, "b": b}
        elif pick_mode == 1:
            tot = max(2, min(5, a + b))
            take = 1 if difficulty != "Challenge" else rng.randint(1, tot - 1)
            verb = "leaves" if take == 1 else "leave"
            prompt = f"There are {tot} {_pluralize_noun(label, tot)}. {take} {verb}. How many stay?"
            ans = str(tot - take)
            visual_data = {"op": "-", "total": tot, "take": take}
        else:
            prompt = f"Count {a} {_pluralize_noun(label, a)} and add {b} more. What is the total?"
            ans = str(a + b)
            visual_data = {"op": "+", "a": a, "b": b}

    elif grade_tag == "Kindergarten":
        hi = min(10, max(5, high))
        a = rng.randint(1, max(2, hi - 2))
        b = rng.randint(1, max(1, hi - a))
        if pick_mode == 0:
            prompt = f"{label} finds {a} {_pluralize_noun('apple', a)} in the morning and {b} in the afternoon. Total?"
            ans = str(a + b)
            visual_data = {"op": "+", "a": a, "b": b}
        elif pick_mode == 1:
            tot = rng.randint(max(4, a + 1), hi)
            take = rng.randint(1, tot - 1)
            prompt = f"{label} has {tot} {_pluralize_noun('shell', tot)} and gives {take} to a friend. How many left?"
            ans = str(tot - take)
            visual_data = {"op": "-", "total": tot, "take": take}
        else:
            prompt = f"One group has {a} {_pluralize_noun(label, a)} and another has {b}. How many together?"
            ans = str(a + b)
            visual_data = {"op": "+", "a": a, "b": b}

    elif grade_tag == "Grade 1":
        hi = min(20, max(10, high))
        if pick_mode == 0:
            a = rng.randint(2, max(3, hi - 2))
            b = rng.randint(1, hi - a)
            prompt = f"{label} collects {a} {_pluralize_noun('card', a)}, then wins {b} more. How many cards now?"
            ans = str(a + b)
        elif pick_mode == 1:
            tot = rng.randint(8, hi)
            part = rng.randint(2, tot - 2)
            prompt = f"There are {tot} {label} toys. {part} are red and the rest are blue. How many blue?"
            ans = str(tot - part)
        else:
            target = rng.randint(6, hi)
            known = rng.randint(2, target - 2)
            prompt = f"{label} needs {target} {_pluralize_noun('star', target)} and has {known}. How many more are needed?"
            ans = str(target - known)

    elif grade_tag == "Grade 2":
        hi = min(60, max(25, high))
        a = rng.randint(10, max(12, hi // 2))
        b = rng.randint(5, max(8, hi // 3))
        c = rng.randint(2, max(4, min(15, (a + b) // 2)))
        if pick_mode == 0:
            prompt = f"{label} scores {a} points, gains {b} more, then loses {c}. Final score?"
            ans = str(a + b - c)
        elif pick_mode == 1:
            prompt = f"A box has {a} {label} blocks. {b} are added and {c} are put away. Left?"
            ans = str(a + b - c)
        else:
            prompt = f"{label} saves {a} coins, earns {b} coins, then spends {c}. Coins left?"
            ans = str(a + b - c)

    else:
        hi = min(100, max(50, high))
        a = rng.randint(20, max(25, hi // 2))
        b = rng.randint(12, max(18, hi // 3))
        c = rng.randint(5, max(10, (a + b) // 3))
        if pick_mode == 0:
            prompt = f"A library has {a} {label} books, gets {b} new ones, and lends {c}. Total now?"
            ans = str(a + b - c)
        elif pick_mode == 1:
            prompt = f"{label} packs {a} + {b} stickers and gives away {c} stickers. How many remain?"
            ans = str(a + b - c)
        else:
            prompt = f"Start with {a}, add {b}, then subtract {c}. What number do you get?"
            ans = str(a + b - c)

    out = {
        "idx": idx,
        "kind": "word_problem",
        "src": src,
        "prompt": _safe_ascii_label(prompt, f"{label} has 2 apples and gets 3 more. Total?"),
        "answer": str(ans),
    }
    if visual_data:
        out["visual"] = visual_data
    return out


def _ensure_word_problem_item(item: dict, idx: int) -> dict:
    """กันไม่ให้ข้อความโจทย์หายกลายเป็น 'Solve the story problem.' และซิงก์ชื่อสัตว์ในโจทย์ให้ตรงกับรูปภาพ (src) เสมอ"""
    fixed = copy.deepcopy(item)
    src = fixed.get("src")
    seed_val = sum(ord(ch) for ch in str(fixed.get("answer") or "")) + idx * 97
    rng = random.Random(seed_val)
    label = _clean_src_name(src, rng)

    try:
        ans_num = int(str(fixed.get("answer") or "5").strip())
    except Exception:
        ans_num = rng.randint(3, 9)

    vis = fixed.get("visual") if isinstance(fixed.get("visual"), dict) else None
    if vis and vis.get("op") == "+":
        a = int(vis.get("a", max(1, ans_num // 2)))
        b = int(vis.get("b", max(1, ans_num - a)))
        fixed["answer"] = str(a + b)
        fixed["prompt"] = f"One group has {a} {_pluralize_noun(label, a)} and another has {b}. How many together?"
        return fixed
    if vis and vis.get("op") == "-":
        tot = int(vis.get("total", max(ans_num + 1, 4)))
        take = int(vis.get("take", max(1, tot - ans_num)))
        fixed["answer"] = str(tot - take)
        fixed["prompt"] = f"{label} has {tot} {_pluralize_noun('shell', tot)} and gives {take} to a friend. How many left?"
        return fixed

    prompt_now = _safe_ascii_label(str(fixed.get("prompt") or ""), "")
    if prompt_now and prompt_now.lower() != "solve the story problem.":
        updated_prompt = re.sub(
            r"^[A-Za-z][A-Za-z0-9\s-]*?(?=\s+(?:finds|has|collects|needs|scores|packs)\b)",
            label,
            prompt_now,
            count=1,
        )
        if updated_prompt == prompt_now and "One group has " in prompt_now:
            m = re.search(r"One group has\s+(\d+)\s+[A-Za-z]+\s+and another has\s+(\d+)", prompt_now)
            if m:
                n1, n2 = int(m.group(1)), int(m.group(2))
                updated_prompt = f"One group has {n1} {_pluralize_noun(label, n1)} and another has {n2}. How many together?"
        fixed["prompt"] = updated_prompt
        return fixed

    if ans_num >= 2 and (idx % 2 == 0):
        a = rng.randint(1, ans_num - 1)
        b = ans_num - a
        fixed["prompt"] = f"One group has {a} {_pluralize_noun(label, a)} and another has {b}. How many together?"
        fixed["visual"] = {"op": "+", "a": a, "b": b}
        fixed["answer"] = str(ans_num)
    else:
        tot = min(10, max(ans_num + 1, ans_num + rng.randint(1, 4)))
        take = tot - ans_num
        fixed["prompt"] = f"{label} has {tot} {_pluralize_noun('shell', tot)} and gives {take} to a friend. How many left?"
        fixed["visual"] = {"op": "-", "total": tot, "take": take}
        fixed["answer"] = str(ans_num)
    return fixed


def _build_visual_logizz_page(page, cfg, pool, rng: random.Random, variant_salt: int):
    """สร้างใบงาน LOGIZZ แบบภาพสมการ (4 รูปแบบ) / ตาราง Grid Puzzle 4x4 / ตาชั่งสมดุล (4 รูปแบบ)"""
    grade_tag = _grade_tag(cfg)
    max_val = 4 if grade_tag == "Pre-K" else (6 if grade_tag == "Kindergarten" else (9 if grade_tag == "Grade 1" else 12))
    srcs = wg.pick_unique_sources(3, rng, pool)
    vals = rng.sample(range(1, max_val + 1), 3)
    v0, v1, v2 = vals[0], vals[1], vals[2]
    style_idx = (variant_salt + rng.randint(0, 2)) % 3

    if style_idx == 0:
        eq_pattern = (variant_salt + rng.randint(0, 3)) % 4
        if eq_pattern == 0:
            raw_eqs = [[0, 0, 0], [0, 1, 1], [1, 2, 2]]
        elif eq_pattern == 1:
            raw_eqs = [[0, 0], [0, 1], [0, 1, 2]]
        elif eq_pattern == 2:
            raw_eqs = [[1, 1], [2, 2], [0, 1, 2]]
        else:
            raw_eqs = [[1, 1, 1], [0, 1], [0, 2, 2]]

        eqs = []
        for slots in raw_eqs:
            shuffled_slots = list(slots)
            rng.shuffle(shuffled_slots)
            tot = sum(vals[s] for s in shuffled_slots)
            eqs.append({"slots": shuffled_slots, "total": tot})

        final_ans = v0 + v1 + v2
        page.extra = {
            "logizz_style": "equation",
            "eq_pattern": eq_pattern,
            "srcs": srcs,
            "vals": vals,
            "equations": eqs,
            "final_answer": final_ans,
        }
        page.items = [
            {"idx": i + 1, "kind": "logic_grid", "src": srcs[i], "answer": str(vals[i])}
            for i in range(3)
        ] + [{"idx": 4, "kind": "logic_grid", "src": srcs[0], "answer": str(final_ans)}]

    elif style_idx == 1:
        pattern = [
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [1, 2, 2, 1],
            [0, 1, 2, 0],
        ]
        row_order = [0, 1, 2, 3]
        col_order = [0, 1, 2, 3]
        rng.shuffle(row_order)
        rng.shuffle(col_order)
        grid_idx = [[pattern[r][c] for c in col_order] for r in row_order]
        row_sums = [sum(vals[cell] for cell in r_list) for r_list in grid_idx]
        col_sums = [sum(vals[grid_idx[r][c]] for r in range(4)) for c in range(4)]

        page.extra = {
            "logizz_style": "grid_4x4",
            "srcs": srcs,
            "vals": vals,
            "grid_idx": grid_idx,
            "row_sums": row_sums,
            "col_sums": col_sums,
        }
        page.items = [
            {"idx": i + 1, "kind": "logic_grid", "src": srcs[i], "answer": str(vals[i])}
            for i in range(3)
        ]

    else:
        scale_pattern = (variant_salt + rng.randint(0, 3)) % 4
        base_unit = rng.randint(1, 2) if grade_tag in ("Pre-K", "Kindergarten") else rng.randint(2, 4)

        if scale_pattern == 0:
            val2 = base_unit
            val1 = val2 * 2
            val0 = val1 * 2
            scales = [
                {"left": [2], "right_imgs": [], "right_num": val2, "note_val": val2},
                {"left": [1], "right_imgs": [2, 2], "right_num": None, "note_val": val1},
                {"left": [0], "right_imgs": [1, 1], "right_num": None, "note_val": val0},
            ]
        elif scale_pattern == 1:
            val2 = base_unit
            val1 = val2 * 2
            val0 = val1 + val2
            scales = [
                {"left": [2, 2], "right_imgs": [], "right_num": val2 * 2, "note_val": val2},
                {"left": [1], "right_imgs": [2, 2], "right_num": None, "note_val": val1},
                {"left": [0], "right_imgs": [1, 2], "right_num": None, "note_val": val0},
            ]
        elif scale_pattern == 2:
            val2 = base_unit
            val1 = base_unit + rng.randint(1, 2)
            val0 = val1 + val2
            scales = [
                {"left": [2], "right_imgs": [], "right_num": val2, "note_val": val2},
                {"left": [1], "right_imgs": [], "right_num": val1, "note_val": val1},
                {"left": [0], "right_imgs": [1, 2], "right_num": None, "note_val": val0},
            ]
        else:
            val2 = base_unit
            val0 = val2 * 3
            val1 = val2 * 2
            scales = [
                {"left": [2], "right_imgs": [], "right_num": val2, "note_val": val2},
                {"left": [0], "right_imgs": [2, 2, 2], "right_num": None, "note_val": val0},
                {"left": [1, 2], "right_imgs": [0], "right_num": None, "note_val": val1},
            ]

        ans_small = val0 + val1 + val2
        page.extra = {
            "logizz_style": "scale",
            "scale_pattern": scale_pattern,
            "srcs": srcs,
            "scales": scales,
            "val0": val0,
            "val1": val1,
            "val2": val2,
            "ans_small": ans_small,
        }
        page.items = [
            {"idx": 1, "kind": "logic_grid", "src": srcs[0], "answer": str(ans_small)}
        ]


def _build_maze_grid(
    rows: int,
    cols: int,
    grade_tag: str,
    rng: random.Random,
    variant_salt: int = 0,
) -> tuple[list[list[int]], list[tuple[int, int]], set[tuple[int, int]], str]:
    path: list[tuple[int, int]] = [(0, 0)]
    r, c = 0, 0
    while r < rows - 1 or c < cols - 1:
        moves = []
        if r < rows - 1:
            moves.append((r + 1, c))
        if c < cols - 1:
            moves.append((r, c + 1))
        r, c = rng.choice(moves)
        path.append((r, c))

    path_set = set(path)
    rule_kind = (variant_salt + rng.randint(0, 2)) % 3
    if grade_tag == "Pre-K":
        rule_kind = 0

    if rule_kind == 0:
        good_pool = [2, 4, 6, 8] if grade_tag in ("Pre-K", "Kindergarten") else [2, 4, 6, 8, 10, 12, 14]
        bad_pool = [1, 3, 5, 7] if grade_tag in ("Pre-K", "Kindergarten") else [1, 3, 5, 7, 9, 11, 13]
        rule_text = "Maze Rule: Follow EVEN numbers from START to END"
    elif rule_kind == 1:
        good_pool = [1, 3, 5, 7, 9, 11]
        bad_pool = [2, 4, 6, 8, 10, 12]
        rule_text = "Maze Rule: Follow ODD numbers from START to END"
    else:
        threshold = 5 if grade_tag == "Kindergarten" else (10 if grade_tag == "Grade 1" else 20)
        good_pool = [threshold + k for k in (1, 2, 3, 5, 8)]
        bad_pool = [max(1, threshold - k) for k in (1, 2, 3, 4)]
        rule_text = f"Maze Rule: Follow numbers GREATER than {threshold} from START to END"

    grid: list[list[int]] = [[0 for _ in range(cols)] for _ in range(rows)]
    for rr in range(rows):
        for cc in range(cols):
            if (rr, cc) in path_set:
                grid[rr][cc] = rng.choice(good_pool)
            else:
                grid[rr][cc] = rng.choice(bad_pool)
    return grid, path, path_set, rule_text


def _recompute_item_answer_100pct(item: dict, page_kind: str, page_extra: dict | None = None) -> dict:
    fixed = copy.deepcopy(item)
    kind = str(fixed.get("kind") or page_kind or "")

    if kind == "word_problem":
        return _ensure_word_problem_item(fixed, int(fixed.get("idx", 1)))

    if kind == "logic_grid" and page_extra:
        style = page_extra.get("logizz_style")
        if style in ("equation", "grid_4x4") and "vals" in page_extra:
            vals = list(page_extra["vals"])
            idx_zero = int(fixed.get("idx", 1)) - 1
            if 0 <= idx_zero < len(vals):
                fixed["answer"] = str(vals[idx_zero])
            elif style == "equation":
                fixed["answer"] = str(sum(vals))
            return fixed
        if style == "scale":
            if "ans_small" in page_extra:
                fixed["answer"] = str(page_extra["ans_small"])
                return fixed
            v2 = int(page_extra.get("val2", 2))
            v1 = int(page_extra.get("val1", 4))
            v0 = int(page_extra.get("val0", 8))
            fixed["answer"] = str(v0 + v1 + v2)
            return fixed

    if "left_n" in fixed and "right_n" in fixed and kind not in ("word_problem", "logic_grid", "maze_path"):
        ln = int(fixed["left_n"])
        rn = int(fixed["right_n"])
        op = str(fixed.get("op_sym") or "")
        if kind == "compare_sym" or op in (">", "<", "="):
            fixed["answer"] = wg._cmp_symbol(ln, rn)
        elif kind in ("pick_max", "prek_more_less"):
            ask_max = bool(fixed.get("ask_max", kind == "pick_max"))
            fixed["answer"] = str(max(ln, rn) if ask_max else min(ln, rn))
        elif kind == "pick_min":
            fixed["answer"] = str(min(ln, rn))
        elif op == "-":
            if ln < rn:
                ln, rn = rn, ln
                fixed["left_n"], fixed["right_n"] = ln, rn
            fixed["answer"] = str(ln - rn)
        elif op == "+":
            fixed["answer"] = str(ln + rn)

    if kind == "seq_5_fill2" and "seq_vals" in fixed and "blank_indices" in fixed:
        vals = list(fixed["seq_vals"])
        blanks = sorted(set(int(b) for b in fixed["blank_indices"] if 0 <= int(b) < len(vals)))
        if len(blanks) < 2 and len(vals) >= 2:
            blanks = [0, len(vals) - 1]
        fixed["blank_indices"] = blanks
        fixed["answer"] = ", ".join(str(vals[b]) for b in blanks)

    if kind == "prek_neighbor_1_5" and "seq_vals" in fixed:
        vals = list(fixed["seq_vals"])
        b_idx = int(fixed.get("blank_idx", 1)) % max(1, len(vals))
        fixed["blank_idx"] = b_idx
        fixed["answer"] = str(vals[b_idx])

    if kind in ("pattern_abc", "prek_ab_copy") and "choices" in fixed and "correct_idx" in fixed:
        choices = list(fixed["choices"])
        c_idx = int(fixed["correct_idx"]) % max(1, len(choices))
        fixed["correct_idx"] = c_idx
        labels = ["A", "B"] if kind == "prek_ab_copy" else ["A", "B", "C"]
        chosen = choices[c_idx]
        lbl_txt = _clean_src_name(chosen, random.Random(c_idx + 1))[:10]
        fixed["answer"] = f"{labels[c_idx]} ({lbl_txt})"

    return fixed


def _verify_and_fix_packet_100pct(pages: list) -> list:
    out = []
    for p in pages:
        pg = copy.deepcopy(p)
        pg.title = _safe_ascii_label(getattr(pg, "title", ""), "Math Worksheet")
        pg.instruction = _safe_ascii_label(getattr(pg, "instruction", ""), "Solve each problem carefully.")
        pg_extra = getattr(pg, "extra", None)
        pg.items = [_recompute_item_answer_100pct(it, pg.format_kind, pg_extra) for it in getattr(pg, "items", [])]
        out.append(pg)
    return out


def _patch_topics_and_new_formats():
    orig_builder = wg._build_diverse_topics_for_grade

    @wraps(orig_builder)
    def enhanced_builder(grade_tag: str):
        base_map = orig_builder(grade_tag)
        prefix = grade_tag.lower().replace(" ", "_").replace("-", "_")
        extra_specs = [
            ("Story Word Problems", "Read each short story problem and write the exact answer.", "word_problem"),
            ("LOGIZZ Logic Clues", "Use the picture equations, grid sums, or scale clues to find each secret value.", "logic_grid"),
            ("Number Maze Path", "Follow the maze rule from START to END to find the path.", "maze_path"),
        ]
        start_idx = len(base_map) + 1
        for offset, (title, inst, kind) in enumerate(extra_specs):
            key = f"{prefix}_t{start_idx + offset:02d}"
            base_map[key] = (
                f"{start_idx + offset}. {_safe_ascii_label(title)}",
                _safe_ascii_label(inst),
                kind,
            )
        return base_map

    wg._build_diverse_topics_for_grade = enhanced_builder
    for g_name, meta in wg.GRADE_LEVELS.items():
        wg.GRADE_TOPICS[g_name] = enhanced_builder(meta["grade_tag"])
    wg.TOPICS.clear()
    for _g_map in wg.GRADE_TOPICS.values():
        wg.TOPICS.update(_g_map)


def _patch_page_generation_and_verification():
    orig_single = wg.generate_single_page_data
    orig_packet = wg.generate_packet_data

    @wraps(orig_single)
    def enhanced_single_page(
        page_num,
        topic,
        cfg,
        pool,
        rng,
        variant_index=0,
        single_topic_mode=False,
        page_seen=None,
        global_seen=None,
        variant_offset=None,
    ):
        grade_tag = _grade_tag(cfg)
        eff_off = int(variant_offset if variant_offset is not None else getattr(cfg, "variant_offset", 0) or 0)
        set_badge = f" - Set #{eff_off + 1}" if eff_off > 0 else ""

        if single_topic_mode:
            locked_kind, locked_title, locked_inst = _resolve_single_topic_kind(topic, cfg)
            locked_cfg = copy.copy(cfg)
            locked_cfg.topic_choice = "ALL_IN_GRADE"
            locked_cfg.custom_topic = ""
            grade_map = wg.get_topics_for_grade(getattr(cfg, "grade_level", "Kindergarten (Ages 5-6)"))
            matching_key = next(
                (k for k, (_, _, knd) in grade_map.items() if knd == locked_kind),
                next(iter(grade_map.keys())),
            )
            page = orig_single(
                page_num=page_num,
                topic=matching_key,
                cfg=locked_cfg,
                pool=pool,
                rng=rng,
                variant_index=0,
                single_topic_mode=False,
                page_seen=page_seen,
                global_seen=global_seen,
                variant_offset=eff_off,
            )
            page.topic = topic
            page.format_kind = locked_kind
            page.title = _safe_ascii_label(f"{locked_title} ({grade_tag}){set_badge}")
            page.instruction = _safe_ascii_label(f"{locked_inst} - {cfg.difficulty}")
            for it in page.items:
                it["kind"] = locked_kind
        else:
            page = orig_single(
                page_num=page_num,
                topic=topic,
                cfg=cfg,
                pool=pool,
                rng=rng,
                variant_index=variant_index,
                single_topic_mode=False,
                page_seen=page_seen,
                global_seen=global_seen,
                variant_offset=variant_offset,
            )

        salt = eff_off * 31 + int(variant_index or 0) * 7 + int(page_num or 1)
        if getattr(cfg, "frame_style", "Auto (Varied)") == "Auto (Varied)":
            page.layout_id = (page.layout_id + eff_off * 17 + page_num * 11) % 100000
        pal_idx = (rng.randrange(len(wg.PALETTES)) + eff_off + page_num) % len(wg.PALETTES)
        page.accent_hex, page.tint_hex = wg.PALETTES[pal_idx]

        if page.format_kind == "word_problem":
            n_q = 4 if grade_tag in ("Pre-K", "Kindergarten") else 5
            srcs = wg.pick_unique_sources(n_q, rng, pool)
            page.items = [
                _build_word_problem_item(i + 1, srcs[i], grade_tag, cfg.difficulty, rng, variant_salt=salt + i)
                for i in range(n_q)
            ]
        elif page.format_kind == "logic_grid":
            _build_visual_logizz_page(page, cfg, pool, rng, variant_salt=salt)
        elif page.format_kind == "maze_path":
            rows, cols = (4, 4) if grade_tag in ("Pre-K", "Kindergarten") else (5, 5)
            grid, path, path_set, rule_text = _build_maze_grid(rows, cols, grade_tag, rng, variant_salt=salt)
            badge = wg.pick_unique_sources(1, rng, pool)[0]
            page.extra = {
                "rows": rows,
                "cols": cols,
                "grid": grid,
                "path": path,
                "path_set": [[r, c] for r, c in sorted(path_set)],
                "rule_text": rule_text,
            }
            page.items = [
                {
                    "idx": 1,
                    "kind": "maze_path",
                    "src": badge,
                    "answer": f"{len(path)} steps",
                }
            ]

        page.items = [_recompute_item_answer_100pct(it, page.format_kind, getattr(page, "extra", None)) for it in page.items]
        return page

    @wraps(orig_packet)
    def enhanced_packet(cfg, categories_map, variant_offset=None):
        pages = orig_packet(cfg, categories_map, variant_offset=variant_offset)
        verified_pages = _verify_and_fix_packet_100pct(pages)
        _sync_tpt_metadata_to_session(verified_pages, cfg)
        return verified_pages

    wg.generate_single_page_data = enhanced_single_page
    wg.generate_packet_data = enhanced_packet


def _draw_visual_logizz(
    c: canvas.Canvas,
    x: float,
    top_y: float,
    w: float,
    h: float,
    page,
    is_answer_overlay: bool,
    font_name: str,
):
    accent = colors.HexColor(page.accent_hex)
    tint = colors.HexColor(page.tint_hex)
    extra = getattr(page, "extra", {}) or {}
    style = extra.get("logizz_style", "equation")
    srcs = extra.get("srcs") or [page.badge_src, page.badge_src, page.badge_src]
    safe_font = font_name if font_name in ("Helvetica-Bold", "Helvetica", "Times-Bold", "Courier-Bold") else "Helvetica-Bold"

    def _draw_framed_icon(src_obj, bx, by, box_sz, with_card=True):
        """วาดกรอบรองรับภาพ + ขยายรูปสัตว์ให้ใหญ่เต็มกรอบจริงไม่โดนบีบ"""
        sz = max(22.0, float(box_sz))
        if with_card:
            c.setStrokeColor(accent)
            c.setFillColor(colors.white)
            c.setLineWidth(1.2)
            c.roundRect(bx, by, sz, sz, radius=8, stroke=1, fill=1)
        pad = 3.0 if with_card else 0.0
        inner = max(18.0, sz - pad * 2.0)
        try:
            wg.draw_animal_image(
                c,
                src_obj,
                bx + pad,
                by + pad,
                inner,
                inner,
                max_dim=inner * 1.35,
            )
        except Exception:
            pass

    c.saveState()
    if style == "equation":
        eqs = extra.get("equations") or []
        vals = extra.get("vals") or [1, 2, 3]
        final_ans = extra.get("final_answer", sum(vals))

        eq_area_h = h * 0.65
        gap = 8.0
        row_h = max(62.0, (eq_area_h - gap * 2) / 3.0)
        for idx, eq in enumerate(eqs[:3]):
            ry = top_y - (idx + 1) * row_h - idx * gap
            row_mid_y = ry + row_h / 2.0
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.6)
            c.roundRect(x, ry, w, row_h, radius=10, stroke=1, fill=1)

            badge_r = 11.0
            bx_c = x + 19.0
            c.setFillColor(accent)
            c.circle(bx_c, row_mid_y, badge_r, stroke=0, fill=1)
            c.setFillColor(colors.white)
            c.setFont(safe_font, 10.5)
            c.drawCentredString(bx_c, row_mid_y - 3.8, str(idx + 1))

            slots = eq.get("slots", [0, 0, 0])
            n_slots = max(1, len(slots))
            left_start = x + 38.0
            eq_sign_x = x + w - 98.0
            avail_w = max(140.0, eq_sign_x - left_start - 10.0)
            plus_w = 22.0
            max_box_w = (avail_w - plus_w * (n_slots - 1)) / n_slots
            box_sz = max(42.0, min(row_h * 0.80, max_box_w, 66.0))

            total_slots_w = n_slots * box_sz + (n_slots - 1) * plus_w
            cur_x = left_start + max(0.0, (avail_w - total_slots_w) / 2.0)

            for s_i, sym_idx in enumerate(slots):
                _draw_framed_icon(
                    srcs[sym_idx % len(srcs)],
                    cur_x,
                    row_mid_y - box_sz / 2.0,
                    box_sz,
                    with_card=True,
                )
                cur_x += box_sz
                if s_i < n_slots - 1:
                    c.setFillColor(colors.HexColor("#0F172A"))
                    c.setFont(safe_font, 18.0)
                    c.drawCentredString(cur_x + plus_w / 2.0, row_mid_y - 6.0, "+")
                    cur_x += plus_w

            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(safe_font, 18.0)
            c.drawCentredString(eq_sign_x, row_mid_y - 6.0, "=")

            tot_bw, tot_bh = 62.0, max(36.0, min(48.0, row_h * 0.72))
            tot_bx = x + w - tot_bw - 12.0
            c.setStrokeColor(accent)
            c.setFillColor(colors.white)
            c.setLineWidth(1.6)
            c.roundRect(tot_bx, row_mid_y - tot_bh / 2.0, tot_bw, tot_bh, radius=8, stroke=1, fill=1)
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(safe_font, 16.0)
            c.drawCentredString(tot_bx + tot_bw / 2.0, row_mid_y - 5.5, str(eq.get("total", "")))

        bot_top = top_y - eq_area_h - 10.0
        bot_h = max(78.0, bot_top - (top_y - h))
        c.setFillColor(accent)
        c.setFont(safe_font, 11.5)
        c.drawString(x + 6.0, bot_top - 11.0, "Find each value & Final Sum:")

        card_top = bot_top - 18.0
        card_h = max(56.0, bot_h - 22.0)
        card_mid_y = card_top - card_h / 2.0
        slot_w = (w - 18.0) / 4.0
        im_bot = max(36.0, min(card_h * 0.78, slot_w * 0.44, 52.0))
        for k_i in range(3):
            sx = x + k_i * (slot_w + 6.0)
            c.setStrokeColor(accent)
            c.setFillColor(colors.white)
            c.setLineWidth(1.5)
            c.roundRect(sx, card_top - card_h, slot_w, card_h, radius=8, stroke=1, fill=1)
            _draw_framed_icon(
                srcs[k_i],
                sx + 6.0,
                card_mid_y - im_bot / 2.0,
                im_bot,
                with_card=False,
            )

            ans_w = max(30.0, slot_w - im_bot - 16.0)
            ans_h = min(34.0, max(26.0, card_h - 16.0))
            wg.draw_answer_box(
                c,
                sx + slot_w - ans_w - 6.0,
                card_mid_y - ans_h / 2.0,
                ans_w,
                ans_h,
                accent,
                "?",
                overlay_answer=str(vals[k_i]) if is_answer_overlay else None,
                font_name=safe_font,
            )

        fx = x + 3 * (slot_w + 6.0)
        c.setStrokeColor(accent)
        c.setFillColor(tint)
        c.setLineWidth(1.6)
        c.roundRect(fx, card_top - card_h, slot_w, card_h, radius=8, stroke=1, fill=1)
        c.setFillColor(accent)
        c.setFont(safe_font, 9.0)
        c.drawCentredString(fx + slot_w / 2.0, card_top - 12.0, "Final Answer")
        ans_sum_h = min(34.0, max(24.0, card_h - 22.0))
        wg.draw_answer_box(
            c,
            fx + 8.0,
            card_top - card_h + 6.0,
            max(30.0, slot_w - 16.0),
            ans_sum_h,
            accent,
            "",
            overlay_answer=str(final_ans) if is_answer_overlay else None,
            font_name=safe_font,
        )

    elif style == "grid_4x4":
        grid_idx = extra.get("grid_idx") or [[0] * 4] * 4
        row_sums = extra.get("row_sums") or [0, 0, 0, 0]
        col_sums = extra.get("col_sums") or [0, 0, 0, 0]
        vals = extra.get("vals") or [1, 2, 3]

        key_h = 64.0
        usable_h = max(150.0, h - key_h - 14.0)
        cell_sz = min((w - 64.0) / 6.0, usable_h / 6.0)
        total_grid_w = cell_sz * 6.0
        gx0 = x + (w - total_grid_w) / 2.0
        gy_top = top_y - 4.0

        col_labels = ["A", "B", "C", "D"]
        for c_i, lbl in enumerate(col_labels):
            cx = gx0 + (c_i + 1) * cell_sz
            cy = gy_top - cell_sz
            c.setStrokeColor(accent)
            c.setFillColor(tint)
            c.rect(cx, cy, cell_sz, cell_sz, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont(safe_font, 13.5)
            c.drawCentredString(cx + cell_sz / 2.0, cy + cell_sz / 2.0 - 4.5, lbl)

        im_s = max(22.0, cell_sz * 0.82)
        for r_i in range(4):
            rx0 = gx0
            ry0 = gy_top - (r_i + 2) * cell_sz
            c.setStrokeColor(accent)
            c.setFillColor(tint)
            c.rect(rx0, ry0, cell_sz, cell_sz, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont(safe_font, 13.5)
            c.drawCentredString(rx0 + cell_sz / 2.0, ry0 + cell_sz / 2.0 - 4.5, str(r_i + 1))

            for c_i in range(4):
                cx = gx0 + (c_i + 1) * cell_sz
                c.setStrokeColor(accent)
                c.setFillColor(colors.white)
                c.rect(cx, ry0, cell_sz, cell_sz, stroke=1, fill=1)
                sym_i = grid_idx[r_i][c_i] % len(srcs)
                wg.draw_animal_image(
                    c,
                    srcs[sym_i],
                    cx + (cell_sz - im_s) / 2.0,
                    ry0 + (cell_sz - im_s) / 2.0,
                    im_s,
                    im_s,
                    max_dim=im_s,
                )

            sx = gx0 + 5 * cell_sz
            c.setStrokeColor(accent)
            c.setFillColor(colors.HexColor("#0F172A"))
            c.roundRect(sx + 4, ry0 + 4, cell_sz - 8, cell_sz - 8, radius=6, stroke=1, fill=1)
            c.setFillColor(colors.white)
            c.setFont(safe_font, 12.5)
            c.drawCentredString(sx + cell_sz / 2.0, ry0 + cell_sz / 2.0 - 4.5, str(row_sums[r_i]))

        by_sum = gy_top - 6 * cell_sz
        for c_i in range(4):
            cx = gx0 + (c_i + 1) * cell_sz
            c.setFillColor(colors.HexColor("#0F172A"))
            c.roundRect(cx + 4, by_sum + 4, cell_sz - 8, cell_sz - 8, radius=6, stroke=1, fill=1)
            c.setFillColor(colors.white)
            c.setFont(safe_font, 12.5)
            c.drawCentredString(cx + cell_sz / 2.0, by_sum + cell_sz / 2.0 - 4.5, str(col_sums[c_i]))

        k_top = by_sum - 10.0
        slot_w = (w - 12.0) / 3.0
        im_k = max(28.0, min(42.0, key_h * 0.72))
        for k_i in range(3):
            kx = x + k_i * (slot_w + 6.0)
            c.setStrokeColor(accent)
            c.setFillColor(tint)
            c.roundRect(kx, k_top - key_h, slot_w, key_h, radius=8, stroke=1, fill=1)
            wg.draw_animal_image(c, srcs[k_i], kx + 7.0, k_top - key_h + (key_h - im_k) / 2.0, im_k, im_k, max_dim=im_k)
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(safe_font, 14.0)
            c.drawString(kx + 11.0 + im_k, k_top - key_h / 2.0 - 4.5, "=")
            bw = max(32.0, slot_w - im_k - 32.0)
            wg.draw_answer_box(
                c,
                kx + slot_w - bw - 7.0,
                k_top - key_h + (key_h - 34.0) / 2.0,
                bw,
                34.0,
                accent,
                "?",
                overlay_answer=str(vals[k_i]) if is_answer_overlay else None,
                font_name=safe_font,
            )

    else:
        scales = extra.get("scales")
        if not scales:
            v2 = int(extra.get("val2", 2))
            v1 = int(extra.get("val1", 4))
            v0 = int(extra.get("val0", 8))
            scales = [
                {"left": [2], "right_imgs": [], "right_num": v2, "note_val": v2},
                {"left": [1], "right_imgs": [2, 2], "right_num": None, "note_val": v1},
                {"left": [0], "right_imgs": [1, 1], "right_num": None, "note_val": v0},
            ]

        val0 = int(extra.get("val0", 8))
        val1 = int(extra.get("val1", 4))
        val2 = int(extra.get("val2", 2))
        total_sum = int(extra.get("ans_small", val0 + val1 + val2))

        gap = 8.0
        sum_h = 54.0
        scale_area_h = max(195.0, h - sum_h - 10.0)
        row_h = (scale_area_h - gap * 2) / 3.0

        for t_i, sc in enumerate(scales[:3]):
            ry = top_y - (t_i + 1) * row_h - t_i * gap
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if t_i % 2 == 0 else tint)
            c.setLineWidth(1.6)
            c.roundRect(x, ry, w, row_h, radius=10, stroke=1, fill=1)

            c.setFillColor(accent)
            c.circle(x + 17.0, ry + row_h - 16.0, 9.5, stroke=0, fill=1)
            c.setFillColor(colors.white)
            c.setFont(safe_font, 9.5)
            c.drawCentredString(x + 17.0, ry + row_h - 19.5, str(t_i + 1))

            center_x = x + w * 0.44
            base_y = ry + 7.0
            pillar_top_y = base_y + 11.0
            pan_y = pillar_top_y + 3.0

            tri = c.beginPath()
            tri.moveTo(center_x, pillar_top_y)
            tri.lineTo(center_x - 12.0, base_y)
            tri.lineTo(center_x + 12.0, base_y)
            tri.close()
            c.setFillColor(accent)
            c.drawPath(tri, stroke=0, fill=1)

            left_pan_x1 = x + 32.0
            left_pan_x2 = center_x - 18.0
            right_pan_x1 = center_x + 18.0
            right_pan_x2 = x + w - (64.0 if is_answer_overlay else 18.0)

            c.setStrokeColor(colors.HexColor("#334155"))
            c.setLineWidth(2.2)
            c.line((left_pan_x1 + left_pan_x2) / 2.0, pillar_top_y, (right_pan_x1 + right_pan_x2) / 2.0, pillar_top_y)

            c.setStrokeColor(accent)
            c.setLineWidth(2.6)
            c.line(left_pan_x1, pan_y, left_pan_x2, pan_y)
            c.line(right_pan_x1, pan_y, right_pan_x2, pan_y)

            avail_item_h = max(36.0, row_h - (pan_y - ry) - 8.0)
            left_imgs = sc.get("left", [2])
            right_imgs = sc.get("right_imgs", [])
            right_num = sc.get("right_num")

            left_slot_w = (left_pan_x2 - left_pan_x1 - 8.0) / max(1, len(left_imgs))
            right_count = max(1, len(right_imgs))
            right_slot_w = (right_pan_x2 - right_pan_x1 - 8.0) / right_count
            im_s = max(38.0, min(avail_item_h * 0.92, left_slot_w * 0.90, right_slot_w * 0.88, 56.0))
            item_bottom_y = pan_y + 3.0
            item_mid_y = item_bottom_y + im_s / 2.0

            left_gap = 6.0
            total_lw = len(left_imgs) * im_s + max(0, len(left_imgs) - 1) * left_gap
            lx = (left_pan_x1 + left_pan_x2 - total_lw) / 2.0
            for idx_l, sym_l in enumerate(left_imgs):
                _draw_framed_icon(srcs[sym_l % len(srcs)], lx, item_bottom_y, im_s, with_card=True)
                lx += im_s + left_gap

            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(safe_font, 18.0)
            c.drawCentredString(center_x, item_mid_y - 6.0, "=")

            if right_num is not None:
                badge_w, badge_h = 74.0, min(im_s, 42.0)
                bx_r = (right_pan_x1 + right_pan_x2 - badge_w) / 2.0
                c.setStrokeColor(accent)
                c.setFillColor(colors.white)
                c.setLineWidth(1.6)
                c.roundRect(bx_r, item_mid_y - badge_h / 2.0, badge_w, badge_h, radius=8, stroke=1, fill=1)
                c.setFillColor(accent)
                c.setFont(safe_font, 16.0)
                c.drawCentredString(bx_r + badge_w / 2.0, item_mid_y - 5.5, str(right_num))
            else:
                r_gap = 6.0
                total_rw = len(right_imgs) * im_s + max(0, len(right_imgs) - 1) * r_gap
                rx = (right_pan_x1 + right_pan_x2 - total_rw) / 2.0
                for sym_r in right_imgs:
                    _draw_framed_icon(srcs[sym_r % len(srcs)], rx, item_bottom_y, im_s, with_card=True)
                    rx += im_s + r_gap

            if is_answer_overlay and right_num is None:
                c.setFillColor(accent)
                c.setFont(safe_font, 11.5)
                c.drawRightString(x + w - 12.0, item_mid_y - 4.0, f"(= {sc.get('note_val', '')})")

        sy = top_y - h
        sum_mid_y = sy + sum_h / 2.0
        c.setStrokeColor(accent)
        c.setFillColor(tint)
        c.setLineWidth(1.6)
        c.roundRect(x, sy, w, sum_h, radius=9, stroke=1, fill=1)

        cur_x = x + 14.0
        sum_icon_sz = max(36.0, min(42.0, sum_h - 12.0))
        for s_i in range(3):
            _draw_framed_icon(
                srcs[s_i % len(srcs)],
                cur_x,
                sum_mid_y - sum_icon_sz / 2.0,
                sum_icon_sz,
                with_card=True,
            )
            cur_x += sum_icon_sz + 6.0
            if s_i < 2:
                c.setFillColor(colors.HexColor("#0F172A"))
                c.setFont(safe_font, 15.0)
                c.drawString(cur_x, sum_mid_y - 5.0, "+")
                cur_x += 15.0

        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont(safe_font, 16.0)
        c.drawString(cur_x + 4.0, sum_mid_y - 5.0, "=")

        wg.draw_answer_box(
            c,
            cur_x + 24.0,
            sum_mid_y - 17.0,
            84.0,
            34.0,
            accent,
            "All 3 Sum",
            overlay_answer=str(total_sum) if is_answer_overlay else None,
            font_name=safe_font,
        )
        if is_answer_overlay:
            c.setFillColor(accent)
            c.setFont(safe_font, 11.0)
            c.drawRightString(x + w - 12.0, sum_mid_y - 4.0, f"{val0}+{val1}+{val2}={total_sum}")

    c.restoreState()


def _draw_word_problems(
    c: canvas.Canvas,
    x: float,
    top_y: float,
    w: float,
    h: float,
    page,
    is_answer_overlay: bool,
    font_name: str,
):
    """Story Word Problems สำหรับเด็กเล็ก/อนุบาล: ตัวอักษรใหญ่ + รูปประกอบนับจำนวนจริงทุกข้อ"""
    accent = colors.HexColor(page.accent_hex)
    tint = colors.HexColor(page.tint_hex)
    safe_font = font_name if font_name in ("Helvetica-Bold", "Helvetica", "Times-Bold", "Courier-Bold") else "Helvetica-Bold"
    body_font = "Helvetica-Bold"

    rows = max(1, len(page.items))
    gap = 10.0
    rh = (h - gap * max(0, rows - 1)) / rows

    c.saveState()
    for idx, raw_item in enumerate(page.items):
        item = _ensure_word_problem_item(raw_item, idx + 1)
        ry = top_y - (idx + 1) * rh - idx * gap
        row_mid_y = ry + rh / 2.0

        c.setStrokeColor(accent)
        c.setFillColor(colors.white if idx % 2 == 0 else tint)
        c.setLineWidth(1.5)
        c.roundRect(x, ry, w, rh, radius=11, stroke=1, fill=1)

        badge_r = 14.5
        bx_num = x + 22.0
        c.setFillColor(accent)
        c.circle(bx_num, row_mid_y, badge_r, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(safe_font, 14.0)
        c.drawCentredString(bx_num, row_mid_y - 4.8, str(item.get("idx", idx + 1)))

        icon_sz = max(44.0, min(58.0, rh - 16.0))
        ix = x + 42.0
        iy = row_mid_y - icon_sz / 2.0
        c.setStrokeColor(accent)
        c.setFillColor(colors.white)
        c.setLineWidth(1.2)
        c.roundRect(ix, iy, icon_sz, icon_sz, radius=8, stroke=1, fill=1)
        src_obj = item.get("src") or page.badge_src
        try:
            wg.draw_animal_image(
                c,
                src_obj,
                ix + 3.0,
                iy + 3.0,
                icon_sz - 6.0,
                icon_sz - 6.0,
                max_dim=(icon_sz - 6.0) * 1.35,
            )
        except Exception:
            pass

        ans_w = 84.0
        ans_h = min(48.0, max(36.0, rh * 0.56))
        ans_x = x + w - ans_w - 14.0
        ans_y = row_mid_y - ans_h / 2.0

        prompt_raw = _safe_ascii_label(str(item.get("prompt") or ""), "One group has 2 items and another has 3. Total?")
        low_p = prompt_raw.lower()
        is_sub = any(k in low_p for k in ("gives", "leave", "leaves", "stay", "left", "spend", "spends", "lose", "loses", "lends", "away", "subtract"))
        op_sym = "-" if is_sub else "+"
        op_pill_w = 32.0
        op_pill_h = 32.0
        op_pill_x = ans_x - op_pill_w - 10.0

        c.setStrokeColor(accent)
        c.setFillColor(tint)
        c.setLineWidth(1.4)
        c.roundRect(op_pill_x, row_mid_y - op_pill_h / 2.0, op_pill_w, op_pill_h, radius=8, stroke=1, fill=1)
        c.setFillColor(accent)
        c.setFont(safe_font, 18.0)
        c.drawCentredString(op_pill_x + op_pill_w / 2.0, row_mid_y - 6.2, op_sym)

        text_left = ix + icon_sz + 12.0
        text_right = op_pill_x - 10.0
        text_w = max(120.0, text_right - text_left)
        vis = item.get("visual") if isinstance(item.get("visual"), dict) else None

        font_sz = 15.0 if vis else (17.0 if rh >= 82.0 else 15.5)
        max_chars = max(18, int(text_w / (font_sz * 0.50)))
        wrapped_lines = textwrap.wrap(prompt_raw, width=max_chars)[:2]

        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont(body_font, font_sz)
        if vis:
            line_step = font_sz * 1.15
            top_text_y = ry + rh - 24.0
            if len(wrapped_lines) == 1:
                c.drawString(text_left, top_text_y - 6.0, wrapped_lines[0])
            else:
                c.drawString(text_left, top_text_y, wrapped_lines[0])
                c.drawString(text_left, top_text_y - line_step, wrapped_lines[1])

            strip_y = ry + 10.0
            strip_h = 26.0
            c.setStrokeColor(accent)
            c.setFillColor(colors.white)
            c.setLineWidth(1.0)
            c.roundRect(text_left, strip_y, text_w, strip_h, radius=6, stroke=1, fill=1)

            if vis.get("op") == "+":
                a_cnt = max(1, min(10, int(vis.get("a", 2))))
                b_cnt = max(1, min(10, int(vis.get("b", 2))))
                tot_items = a_cnt + b_cnt
                mini_sz = max(13.0, min(20.0, (text_w - 30.0) / max(1, tot_items + 1)))
                cur_x = text_left + 8.0
                for _ in range(a_cnt):
                    wg.draw_animal_image(c, src_obj, cur_x, strip_y + (strip_h - mini_sz) / 2.0, mini_sz, mini_sz, max_dim=mini_sz * 1.3)
                    cur_x += mini_sz + 1.5
                c.setFillColor(accent)
                c.setFont(safe_font, 14.0)
                c.drawString(cur_x + 2.0, strip_y + 7.5, "+")
                cur_x += 13.0
                for _ in range(b_cnt):
                    wg.draw_animal_image(c, src_obj, cur_x, strip_y + (strip_h - mini_sz) / 2.0, mini_sz, mini_sz, max_dim=mini_sz * 1.3)
                    cur_x += mini_sz + 1.5
            else:
                tot_cnt = max(2, min(10, int(vis.get("total", 5))))
                take_cnt = max(1, min(tot_cnt - 1, int(vis.get("take", 2))))
                mini_sz = max(13.0, min(20.0, (text_w - 16.0) / tot_cnt))
                cur_x = text_left + 8.0
                for k_i in range(tot_cnt):
                    iy_m = strip_y + (strip_h - mini_sz) / 2.0
                    wg.draw_animal_image(c, src_obj, cur_x, iy_m, mini_sz, mini_sz, max_dim=mini_sz * 1.3)
                    if k_i >= (tot_cnt - take_cnt):
                        c.setStrokeColor(colors.HexColor("#DC2626"))
                        c.setLineWidth(1.8)
                        c.line(cur_x + 1.5, iy_m + 1.5, cur_x + mini_sz - 1.5, iy_m + mini_sz - 1.5)
                        c.line(cur_x + 1.5, iy_m + mini_sz - 1.5, cur_x + mini_sz - 1.5, iy_m + 1.5)
                    cur_x += mini_sz + 2.0
        else:
            if len(wrapped_lines) == 1:
                c.drawString(text_left, row_mid_y - font_sz * 0.35, wrapped_lines[0])
            else:
                line_step = font_sz * 1.22
                c.drawString(text_left, row_mid_y + line_step * 0.22, wrapped_lines[0])
                c.drawString(text_left, row_mid_y - line_step * 0.88, wrapped_lines[1])

        wg.draw_answer_box(
            c,
            ans_x,
            ans_y,
            ans_w,
            ans_h,
            accent,
            "Answer",
            overlay_answer=str(item.get("answer", "")) if is_answer_overlay else None,
            font_name=safe_font,
        )

    c.restoreState()


def _patch_pdf_renderer_for_new_formats():
    orig_render_items = wg.render_page_items

    @wraps(orig_render_items)
    def enhanced_render_items(c: canvas.Canvas, x, top_y, w, h, page, is_answer_overlay=False, font_name="Helvetica-Bold"):
        kind = getattr(page, "format_kind", "")
        accent = colors.HexColor(page.accent_hex)
        tint = colors.HexColor(page.tint_hex)
        safe_font = font_name if font_name in ("Helvetica-Bold", "Helvetica", "Times-Bold", "Courier-Bold") else "Helvetica-Bold"

        if kind == "logic_grid" and (getattr(page, "extra", {}) or {}).get("logizz_style"):
            _draw_visual_logizz(c, x, top_y, w, h, page, is_answer_overlay=is_answer_overlay, font_name=safe_font)
            return

        if kind == "word_problem":
            _draw_word_problems(c, x, top_y, w, h, page, is_answer_overlay=is_answer_overlay, font_name=safe_font)
            return

        if kind == "logic_grid":
            rows = max(1, len(page.items))
            gap = 8.0
            rh = (h - gap * max(0, rows - 1)) / rows
            for idx, item in enumerate(page.items):
                ry = top_y - (idx + 1) * rh - idx * gap
                c.saveState()
                c.setStrokeColor(accent)
                c.setFillColor(colors.white if idx % 2 == 0 else tint)
                c.setLineWidth(1.3)
                c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)

                icon_sz = min(38.0, rh * 0.52)
                wg.draw_animal_image(c, item.get("src") or page.badge_src, x + 10, ry + (rh - icon_sz) / 2.0, icon_sz, icon_sz, max_dim=icon_sz)

                body_txt = _safe_ascii_label(str(item.get("clue") or ""), "Solve the problem.")
                c.setFillColor(colors.HexColor("#0F172A"))
                c.setFont(safe_font, 9.5)
                c.drawString(x + 18 + icon_sz, ry + rh / 2.0 - 3.0, f"{item.get('idx', idx + 1)}. {body_txt[:96]}")

                bw, bh = 68.0, min(36.0, max(24.0, rh * 0.50))
                bx = x + w - bw - 12.0
                by = ry + (rh - bh) / 2.0
                wg.draw_answer_box(
                    c,
                    bx,
                    by,
                    bw,
                    bh,
                    accent,
                    "Answer",
                    overlay_answer=str(item.get("answer", "")) if is_answer_overlay else None,
                    font_name=safe_font,
                )
                c.restoreState()
            return

        if kind == "maze_path":
            extra = getattr(page, "extra", {}) or {}
            grid = extra.get("grid") or [[2, 1], [4, 6]]
            path_set = {tuple(pair) for pair in (extra.get("path_set") or [])}
            rows = max(1, len(grid))
            cols = max(1, len(grid[0]))
            pad = 14.0
            usable_w = max(80.0, w - 2 * pad)
            usable_h = max(80.0, h - 42.0)
            cell_sz = min(usable_w / cols, usable_h / rows)
            gx0 = x + (w - cell_sz * cols) / 2.0
            gy_top = top_y - 26.0

            c.saveState()
            c.setFillColor(accent)
            c.setFont(safe_font, 10.0)
            c.drawCentredString(
                x + w / 2.0,
                top_y - 14.0,
                _safe_ascii_label(str(extra.get("rule_text") or "Follow the maze path"), "Follow the maze path"),
            )

            for r in range(rows):
                for col in range(cols):
                    cx = gx0 + col * cell_sz
                    cy = gy_top - (r + 1) * cell_sz
                    on_ans = is_answer_overlay and ((r, col) in path_set)
                    c.setStrokeColor(colors.HexColor("#DC2626") if on_ans else accent)
                    c.setFillColor(colors.HexColor("#FEF2F2") if on_ans else (tint if (r + col) % 2 == 0 else colors.white))
                    c.setLineWidth(2.2 if on_ans else 1.2)
                    c.rect(cx, cy, cell_sz, cell_sz, stroke=1, fill=1)

                    tag_txt = "START" if (r == 0 and col == 0) else ("END" if (r == rows - 1 and col == cols - 1) else "")
                    if tag_txt:
                        c.setFillColor(accent)
                        c.setFont("Helvetica-Bold", 7.0)
                        c.drawString(cx + 3, cy + cell_sz - 9, tag_txt)

                    val = str(grid[r][col])
                    c.setFillColor(colors.HexColor("#DC2626") if on_ans else colors.HexColor("#0F172A"))
                    c.setFont(safe_font, min(16.0, cell_sz * 0.36))
                    c.drawCentredString(cx + cell_sz / 2.0, cy + cell_sz / 2.0 - 5.0, val)
            c.restoreState()
            return

        orig_render_items(c, x, top_y, w, h, page, is_answer_overlay=is_answer_overlay, font_name=safe_font)

    wg.render_page_items = enhanced_render_items


def _patch_app_100pct_fix_and_refresh():
    import __main__ as main_mod

    orig_patch_fn = getattr(main_mod, "apply_real_patch_to_pages", None)
    if callable(orig_patch_fn):
        @wraps(orig_patch_fn)
        def wrapped_patch(*args, **kwargs):
            res = orig_patch_fn(*args, **kwargs)
            if isinstance(res, tuple) and len(res) == 2:
                fixed_pages = _verify_and_fix_packet_100pct(res[0])
                st.session_state.pop("std_art_cache_key", None)
                return fixed_pages, f"{res[1]} (ตรวจสอบคำตอบ 100% แล้ว)"
            return res

        setattr(main_mod, "apply_real_patch_to_pages", wrapped_patch)


def apply_studio_patches():
    if st.session_state.get("_studio_patches_applied_v11"):
        return
    _patch_topics_and_new_formats()
    _patch_page_generation_and_verification()
    _patch_pdf_renderer_for_new_formats()
    _patch_app_100pct_fix_and_refresh()
    st.session_state["_studio_patches_applied_v11"] = True