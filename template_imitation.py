import base64
import copy
import io
import json
import math
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from worksheet_generator import (
    GRADE_LEVELS,
    PALETTES,
    PageData,
    WorksheetConfig,
    _build_expr_item,
    _clean_label,
    draw_animal_cluster,
    draw_animal_image,
    draw_answer_box,
    draw_page_chrome,
    get_pool_for_categories,
    pick_unique_sources,
    register_display_font,
)

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None


SUPPORTED_KINDS = {
    "count_box",
    "compare_sym",
    "match_num",
    "pick_max",
    "pick_min",
    "add_row",
    "sub_row",
    "pattern_abc",
    "value_grid",
    "match_pair",
    "num_step_add",
    "num_step_sub",
    "missing_before",
    "missing_after",
    "missing_add_part",
    "missing_sub_part",
    "skip_count_2",
    "skip_count_5",
    "even_odd",
    "mul_groups",
}


@dataclass
class ImitatedTemplateSpec:
    topic_name: str
    instruction: str
    format_kind: str
    grade_level: str
    difficulty: str
    rows: int
    cols: int
    items_per_page: int
    answer_zone: str  # "bottom", "right", "center"
    min_num: int
    max_num: int
    accent_hex: str
    tint_hex: str
    analysis_source: str  # "Gemini API" or "Local Vision"
    raw_summary: str = ""
    extra_rules: dict[str, Any] = field(default_factory=dict)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = [max(0, min(255, int(v))) for v in rgb[:3]]
    return f"#{r:02X}{g:02X}{b:02X}"


def _tint_from_rgb(rgb: tuple[int, int, int]) -> str:
    r, g, b = [int(v + (255 - v) * 0.86) for v in rgb[:3]]
    return _rgb_to_hex((r, g, b))


def _extract_palette_from_image(img: Image.Image) -> tuple[str, str]:
    stat = ImageStat.Stat(img)
    best_rgb = tuple(int(v * 0.72) for v in stat.mean[:3])
    best_sat = -1.0
    thumb = img.resize((72, 72))
    for pr, pg, pb in thumb.getdata():
        mx, mn = max(pr, pg, pb), min(pr, pg, pb)
        sat = mx - mn
        if sat > best_sat and 25 < mx < 245:
            best_sat = sat
            best_rgb = (int(pr * 0.72), int(pg * 0.72), int(pb * 0.72))
    if best_sat >= 20:
        return _rgb_to_hex(best_rgb), _tint_from_rgb(best_rgb)
    return "#1E3A8A", "#EFF6FF"


def _normalize_grade(raw_grade: str | None) -> str:
    if not raw_grade:
        return "Kindergarten (Ages 5-6)"
    s = str(raw_grade).lower()
    for g_key in GRADE_LEVELS:
        if g_key.lower() in s:
            return g_key
    if "pre" in s or "3-4" in s:
        return "Pre-K (Ages 3-4)"
    if "1" in s or "6-7" in s:
        return "Grade 1 (Ages 6-7)"
    if "2" in s or "7-8" in s:
        return "Grade 2 (Ages 7-8)"
    if "3" in s or "8-9" in s:
        return "Grade 3 (Ages 8-9)"
    return "Kindergarten (Ages 5-6)"


def _normalize_difficulty(raw_diff: str | None) -> str:
    if not raw_diff:
        return "Medium"
    s = str(raw_diff).strip().lower()
    if s in ("easy", "pre-k", "beginner"):
        return "Easy"
    if s in ("challenge", "hard", "advanced"):
        return "Challenge"
    return "Medium"


def _normalize_kind(raw_kind: str | None, topic_hint: str = "") -> str:
    k = (raw_kind or "").strip().lower()
    if k in SUPPORTED_KINDS:
        return k
    hint = f"{k} {topic_hint}".lower()
    if any(w in hint for w in ["pattern", "sequence", "next picture", "a, b, c", "ab pattern"]):
        return "pattern_abc"
    if any(w in hint for w in ["value key", "picture value", "value grid"]):
        return "value_grid"
    if any(w in hint for w in ["match", "draw a line"]):
        return "match_num"
    if any(w in hint for w in ["greater", "bigger", "more number"]):
        return "pick_max"
    if any(w in hint for w in ["less", "smaller", "fewer"]):
        return "pick_min"
    if any(w in hint for w in ["compare", ">", "<", "="]):
        return "compare_sym"
    if any(w in hint for w in ["subtract", "minus", "take away", "-"]):
        return "sub_row"
    if any(w in hint for w in ["add", "plus", "sum", "+"]):
        return "add_row"
    return "count_box"


def _call_gemini_vision_analysis(image_bytes: bytes, mime_type: str, api_key: str) -> dict[str, Any] | None:
    prompt = """Analyze this educational math worksheet image and return ONLY a valid JSON object (no markdown fences) with these keys:
{
  "topic_name": "concise English math topic title matching the worksheet",
  "instruction": "concise student instruction for this worksheet type",
  "format_kind": one of ["count_box", "compare_sym", "match_num", "pick_max", "pick_min", "add_row", "sub_row", "pattern_abc", "value_grid", "match_pair", "num_step_add", "num_step_sub", "missing_before", "missing_after", "missing_add_part", "missing_sub_part", "skip_count_2", "skip_count_5", "even_odd", "mul_groups"],
  "grade_level": one of ["Pre-K (Ages 3-4)", "Kindergarten (Ages 5-6)", "Grade 1 (Ages 6-7)", "Grade 2 (Ages 7-8)", "Grade 3 (Ages 8-9)"],
  "difficulty": one of ["Easy", "Medium", "Challenge"],
  "rows": integer between 1 and 6,
  "cols": integer between 1 and 4,
  "items_per_page": integer between 4 and 12,
  "answer_zone": one of ["bottom", "right", "center"],
  "min_num": integer between 1 and 10,
  "max_num": integer between 3 and 25,
  "summary": "1-2 short sentences describing what topic and layout structure the worksheet uses"
}"""

    if genai is not None and genai_types is not None:
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type or "image/png"),
                    prompt,
                ],
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            raw_txt = (resp.text or "").strip()
            if raw_txt:
                return json.loads(raw_txt)
        except Exception:
            pass

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime_type or "image/png",
                            "data": base64.b64encode(image_bytes).decode("utf-8"),
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        res_json = json.loads(resp.read().decode("utf-8"))
    cands = res_json.get("candidates") or []
    if not cands:
        return None
    parts = (cands[0].get("content") or {}).get("parts") or []
    txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.startswith("json"):
            txt = txt[4:].strip()
    return json.loads(txt) if txt else None


def analyze_template_for_imitation(
    image_bytes: bytes,
    mime_type: str = "image/png",
    gemini_api_key: str = "",
) -> ImitatedTemplateSpec:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    ratio = w / max(1, h)
    accent_hex, tint_hex = _extract_palette_from_image(img)

    default_rows = 2 if ratio > 1.15 else (4 if ratio < 0.72 else 3)
    default_cols = 3 if ratio > 1.15 else 2
    default_ans_zone = "right" if ratio >= 0.95 else "bottom"

    parsed: dict[str, Any] | None = None
    source_label = "Local Vision"
    if gemini_api_key and gemini_api_key.strip():
        try:
            parsed = _call_gemini_vision_analysis(image_bytes, mime_type, gemini_api_key.strip())
            if isinstance(parsed, dict):
                source_label = "Gemini API (gemini-2.5-flash)"
        except Exception:
            parsed = None

    if isinstance(parsed, dict):
        topic_name = str(parsed.get("topic_name") or "Counting & Number Sense").strip()
        kind = _normalize_kind(parsed.get("format_kind"), topic_name)
        grade_level = _normalize_grade(parsed.get("grade_level"))
        difficulty = _normalize_difficulty(parsed.get("difficulty"))
        rows = max(1, min(6, int(parsed.get("rows") or default_rows)))
        cols = max(1, min(4, int(parsed.get("cols") or default_cols)))
        items_per_page = max(4, min(12, int(parsed.get("items_per_page") or (rows * cols))))
        ans_zone = str(parsed.get("answer_zone") or default_ans_zone).lower()
        if ans_zone not in ("bottom", "right", "center"):
            ans_zone = default_ans_zone
        min_num = max(1, min(10, int(parsed.get("min_num") or 1)))
        max_num = max(min_num + 2, min(25, int(parsed.get("max_num") or 10)))
        instruction = str(
            parsed.get("instruction")
            or "Solve each problem carefully and write your answer in the box."
        ).strip()
        summary = str(parsed.get("summary") or f"Detected topic '{topic_name}' ({kind}).").strip()
    else:
        topic_name = "Counting & Number Sense"
        kind = "count_box"
        grade_level = "Kindergarten (Ages 5-6)"
        difficulty = "Medium"
        rows, cols = default_rows, default_cols
        items_per_page = rows * cols
        ans_zone = default_ans_zone
        min_num, max_num = 1, 10
        instruction = "Count the pictures in each box and write the number."
        summary = f"Analyzed image ({w}x{h}) and inferred {rows}x{cols} grid layout for '{topic_name}'."

    return ImitatedTemplateSpec(
        topic_name=topic_name,
        instruction=instruction,
        format_kind=kind,
        grade_level=grade_level,
        difficulty=difficulty,
        rows=rows,
        cols=cols,
        items_per_page=items_per_page,
        answer_zone=ans_zone,
        min_num=min_num,
        max_num=max_num,
        accent_hex=accent_hex,
        tint_hex=tint_hex,
        analysis_source=source_label,
        raw_summary=summary,
    )


def _build_single_imitated_page(
    page_num: int,
    total_pages: int,
    spec: ImitatedTemplateSpec,
    pool: list[Path],
    rng: random.Random,
    follow_palette: bool = True,
) -> PageData:
    if follow_palette and page_num % 3 != 0:
        accent, tint = spec.accent_hex, spec.tint_hex
    else:
        accent, tint = PALETTES[rng.randrange(len(PALETTES))]

    badge = pick_unique_sources(1, rng, pool)[0]
    grade_tag = GRADE_LEVELS.get(spec.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])["grade_tag"]
    low, high = spec.min_num, spec.max_num

    title_suffix = "" if page_num == 1 else f" — Practice {page_num}"
    title = f"{spec.topic_name}{title_suffix}"
    instruction = spec.instruction
    kind = spec.format_kind
    topic_lower = spec.topic_name.lower()
    layout_id = rng.randint(10, 9999)

    page = PageData(
        page_num=page_num,
        topic=f"imitated_{kind}",
        format_kind=kind,
        title=title,
        instruction=instruction,
        layout_id=layout_id,
        accent_hex=accent,
        tint_hex=tint,
        badge_src=badge,
    )

    r_eff = max(1, min(6, spec.rows + (rng.choice([-1, 0, 1]) if page_num % 4 == 0 and spec.rows > 2 else 0)))
    c_eff = max(1, min(4, spec.cols))
    ans_zone = spec.answer_zone
    seen_keys: set[tuple] = set()

    if kind == "count_box":
        n = max(4, min(12, r_eff * c_eff))
        if n <= 4:
            r_grid, c_grid = 2, 2
        elif n <= 6:
            r_grid, c_grid = (2, 3) if ans_zone == "bottom" else (3, 2)
        elif n <= 9:
            r_grid, c_grid = 3, 3
        else:
            r_grid, c_grid = 4, 3
        srcs = pick_unique_sources(n, rng, pool)
        page.extra = {"rows": r_grid, "cols": c_grid, "answer_zone": ans_zone}
        used_counts: list[int] = []
        for i in range(n):
            cnt = rng.randint(low, high)
            if cnt in used_counts and (high - low + 1) >= n:
                cands = [k for k in range(low, high + 1) if k not in used_counts]
                if cands:
                    cnt = rng.choice(cands)
            used_counts.append(cnt)
            page.items.append({"idx": i + 1, "src": srcs[i], "count": cnt, "answer": str(cnt)})

    elif kind == "compare_sym":
        n_rows = max(3, min(7, spec.items_per_page))
        srcs = pick_unique_sources(n_rows * 2, rng, pool)
        for i in range(n_rows):
            ln, rn = rng.randint(low, high), rng.randint(low, high)
            for _ in range(12):
                if (ln, rn) not in seen_keys:
                    break
                ln, rn = rng.randint(low, high), rng.randint(low, high)
            seen_keys.add((ln, rn))
            if rng.random() < 0.25 and ln == rn:
                sym = "="
            else:
                sym = ">" if ln > rn else ("<" if ln < rn else "=")
            page.items.append({
                "idx": i + 1,
                "left_src": srcs[2 * i],
                "right_src": srcs[2 * i + 1],
                "left_n": ln,
                "right_n": rn,
                "answer": sym,
            })

    elif kind == "match_num":
        n_rows = max(3, min(6, spec.items_per_page))
        srcs = pick_unique_sources(n_rows, rng, pool)
        num_pool = list(range(low, max(high, low + n_rows + 2) + 1))
        true_nums = rng.sample(num_pool, min(n_rows, len(num_pool)))
        right_nums = list(true_nums)
        while len(right_nums) > 1 and right_nums == true_nums:
            rng.shuffle(right_nums)
        page.extra = {"right_nums": right_nums}
        for i in range(n_rows):
            page.items.append({"idx": i + 1, "src": srcs[i], "count": true_nums[i], "answer": str(true_nums[i])})

    elif kind in ("pick_max", "pick_min"):
        n_rows = max(3, min(6, spec.items_per_page))
        srcs = pick_unique_sources(n_rows * 2, rng, pool)
        ask_max = kind == "pick_max"
        for i in range(n_rows):
            a, b = rng.sample(range(low, max(high, low + 4) + 1), 2)
            for _ in range(12):
                if (a, b) not in seen_keys and (b, a) not in seen_keys:
                    break
                a, b = rng.sample(range(low, max(high, low + 4) + 1), 2)
            seen_keys.add((a, b))
            page.items.append({
                "idx": i + 1,
                "ask_max": ask_max,
                "left_src": srcs[2 * i],
                "right_src": srcs[2 * i + 1],
                "left_n": a,
                "right_n": b,
                "answer": str(max(a, b) if ask_max else min(a, b)),
            })

    elif kind in ("add_row", "sub_row"):
        n_q = max(6, min(12, spec.items_per_page if spec.items_per_page >= 6 else 10))
        srcs = pick_unique_sources(n_q, rng, pool)
        max_cap = max(5, min(25, high))
        is_plus_1_2 = ("plus 1" in topic_lower or "plus 2" in topic_lower or "+ 1" in topic_lower or "+ 2" in topic_lower)
        is_doubles = "double" in topic_lower

        for i in range(n_q):
            if kind == "sub_row":
                tot = rng.randint(max(3, low + 1), max_cap)
                sub_v = rng.randint(1, max(1, tot - 1))
                for _ in range(15):
                    if (tot, sub_v) not in seen_keys:
                        break
                    tot = rng.randint(max(3, low + 1), max_cap)
                    sub_v = rng.randint(1, max(1, tot - 1))
                seen_keys.add((tot, sub_v))
                page.items.append({
                    "idx": i + 1,
                    "src": srcs[i],
                    "op_sym": "-",
                    "left_n": tot,
                    "right_n": sub_v,
                    "answer": str(tot - sub_v),
                })
            elif is_doubles:
                half_cap = max(2, max_cap // 2)
                a = rng.randint(1, half_cap)
                for _ in range(15):
                    if (a, a) not in seen_keys:
                        break
                    a = rng.randint(1, half_cap)
                seen_keys.add((a, a))
                page.items.append({
                    "idx": i + 1,
                    "src": srcs[i],
                    "op_sym": "+",
                    "left_n": a,
                    "right_n": a,
                    "answer": str(a + a),
                })
            elif is_plus_1_2:
                b = rng.choice([1, 2])
                a = rng.randint(1, max(1, max_cap - b))
                for _ in range(15):
                    if (a, b) not in seen_keys:
                        break
                    b = rng.choice([1, 2])
                    a = rng.randint(1, max(1, max_cap - b))
                seen_keys.add((a, b))
                page.items.append({
                    "idx": i + 1,
                    "src": srcs[i],
                    "op_sym": "+",
                    "left_n": a,
                    "right_n": b,
                    "answer": str(a + b),
                })
            else:
                a = rng.randint(1, max(1, max_cap - 1))
                b = rng.randint(1, max(1, max_cap - a))
                for _ in range(15):
                    if (a, b) not in seen_keys:
                        break
                    a = rng.randint(1, max(1, max_cap - 1))
                    b = rng.randint(1, max(1, max_cap - a))
                seen_keys.add((a, b))
                page.items.append({
                    "idx": i + 1,
                    "src": srcs[i],
                    "op_sym": "+",
                    "left_n": a,
                    "right_n": b,
                    "answer": str(a + b),
                })

    elif kind == "pattern_abc":
        n_rows = max(3, min(6, spec.items_per_page))
        srcs = pick_unique_sources(n_rows * 3, rng, pool)
        labels = ["A", "B", "C"]
        for i in range(n_rows):
            a, b, c_dist = srcs[3 * i], srcs[3 * i + 1], srcs[3 * i + 2]
            ptype = rng.randrange(3)
            if ptype == 0:
                seq, correct = [a, b, a, b], a
            elif ptype == 1:
                seq, correct = [a, a, b, a], a
            else:
                seq, correct = [a, b, b, a], b
            choices = [a, b, c_dist]
            rng.shuffle(choices)
            c_idx = choices.index(correct)
            page.items.append({
                "idx": i + 1,
                "seq": seq,
                "choices": choices,
                "correct_idx": c_idx,
                "answer": f"{labels[c_idx]} ({_clean_label(correct[0])[:8]})",
            })

    elif kind == "value_grid":
        srcs = pick_unique_sources(3, rng, pool)
        vals = rng.sample(range(1, max(4, high + 1)), 3)
        legend = [{"src": srcs[k], "val": vals[k]} for k in range(3)]
        page.extra = {"legend": legend}
        n_q = max(4, min(6, spec.items_per_page))
        for idx in range(n_q):
            l1, l2 = rng.sample(legend, 2)
            is_add = rng.choice([True, False])
            if not is_add and l1["val"] < l2["val"]:
                l1, l2 = l2, l1
            pair_key = (l1["src"][0], l2["src"][0], "+" if is_add else "-")
            if pair_key in seen_keys:
                is_add = not is_add
                if not is_add and l1["val"] < l2["val"]:
                    l1, l2 = l2, l1
                pair_key = (l1["src"][0], l2["src"][0], "+" if is_add else "-")
            seen_keys.add(pair_key)
            ans = (l1["val"] + l2["val"]) if is_add else (l1["val"] - l2["val"])
            page.items.append({
                "idx": idx + 1,
                "left_src": l1["src"],
                "right_src": l2["src"],
                "op": "+" if is_add else "-",
                "answer": str(ans),
            })

    elif kind == "match_pair":
        n_rows = max(3, min(6, spec.items_per_page))
        left_srcs = pick_unique_sources(n_rows, rng, pool)
        right_srcs = list(left_srcs)
        while len(right_srcs) > 1 and right_srcs == left_srcs:
            rng.shuffle(right_srcs)
        page.extra = {"right_srcs": right_srcs}
        for i in range(n_rows):
            target_pos = right_srcs.index(left_srcs[i])
            page.items.append({
                "idx": i + 1,
                "src": left_srcs[i],
                "match_idx": target_pos,
                "answer": f"{i + 1}->{target_pos + 1}",
            })

    else:
        n_rows = max(6, min(12, spec.items_per_page if spec.items_per_page >= 6 else 10))
        srcs = pick_unique_sources(n_rows, rng, pool)
        for i in range(n_rows):
            item_obj = _build_expr_item(kind, i + 1, srcs[i], low, high, grade_tag, rng)
            tok_key = tuple(t_val for _, t_val in item_obj.get("tokens", []))
            for _ in range(12):
                if tok_key not in seen_keys:
                    break
                item_obj = _build_expr_item(kind, i + 1, srcs[i], low, high, grade_tag, rng)
                tok_key = tuple(t_val for _, t_val in item_obj.get("tokens", []))
            seen_keys.add(tok_key)
            page.items.append(item_obj)

    _ = total_pages
    return page


def generate_imitated_packet_data(
    spec: ImitatedTemplateSpec,
    categories_map: dict[str, list[Path]],
    selected_categories: list[str] | None = None,
    total_pages: int = 25,
    seed: int = 2026,
    follow_palette: bool = True,
) -> list[PageData]:
    pages_n = max(1, min(100, int(total_pages)))
    rng = random.Random(int(seed))
    pool = get_pool_for_categories(categories_map, selected_categories)
    return [
        _build_single_imitated_page(
            page_num=p_i + 1,
            total_pages=pages_n,
            spec=spec,
            pool=pool,
            rng=rng,
            follow_palette=follow_palette,
        )
        for p_i in range(pages_n)
    ]


def render_imitated_pdf(
    pages: list[PageData],
    spec: ImitatedTemplateSpec,
    font_choice: str = "Auto (Default)",
    custom_font_path: Path | str | None = None,
    page_subset: list[int] | None = None,
    include_answer_key: bool = True,
) -> bytes:
    helper_cfg = WorksheetConfig(
        grade_level=spec.grade_level,
        subject="Math",
        difficulty=spec.difficulty,
        total_pages=len(pages),
        include_answer_key=include_answer_key,
        frame_style="Auto (Varied)",
        font_choice=font_choice,
    )
    font_name = register_display_font(font_choice=font_choice, custom_font_path=custom_font_path)
    page_w, page_h = letter
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle(f"Imitated Worksheet - {spec.topic_name}")

    allowed = set(page_subset) if page_subset else None
    total_count = len(pages)
    selected_pages = [p for p in pages if allowed is None or p.page_num in allowed]

    for p in selected_pages:
        mx, b_top, cw, bh = draw_page_chrome(
            c, font_name, page_w, page_h, p, total_count, helper_cfg, is_answer_overlay=False
        )
        _render_imitated_body(c, mx, b_top, cw, bh, p, is_answer_overlay=False)
        c.showPage()

    if include_answer_key and allowed is None:
        for p in selected_pages:
            mx, b_top, cw, bh = draw_page_chrome(
                c, font_name, page_w, page_h, p, total_count, helper_cfg, is_answer_overlay=True
            )
            _render_imitated_body(c, mx, b_top, cw, bh, p, is_answer_overlay=True)
            c.showPage()

    c.save()
    return buf.getvalue()


def _render_imitated_body(
    c: canvas.Canvas,
    x: float,
    top_y: float,
    w: float,
    h: float,
    page: PageData,
    is_answer_overlay: bool = False,
):
    accent = colors.HexColor(page.accent_hex)
    tint = colors.HexColor(page.tint_hex)
    kind = page.format_kind

    if kind == "count_box":
        rows = page.extra.get("rows", 2)
        cols = page.extra.get("cols", 3)
        ans_zone = page.extra.get("answer_zone", "bottom")
        gap = 7.0
        cw = (w - gap * (cols - 1)) / cols
        ch = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap)
            cy = top_y - (r + 1) * ch - r * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(cx, cy, cw, ch, radius=9, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 10.5)
            c.drawString(cx + 8, cy + ch - 14, f"{item['idx']}.")

            if ans_zone == "right" and cw > 150:
                bw = min(56.0, cw * 0.24)
                bh = min(32.0, max(22.0, ch * 0.28))
                bx = cx + cw - bw - 10.0
                by = cy + (ch - bh) / 2.0 - 2.0
                draw_answer_box(c, bx, by, bw, bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None)
                draw_animal_cluster(c, item["src"], cx + 8, cy + 6, max(24.0, (bx - 10.0) - (cx + 8)), max(18.0, ch - 22), item["count"])
            else:
                bw = min(68.0, cw * 0.46)
                bh = min(28.0, max(20.0, ch * 0.17))
                bx = cx + (cw - bw) / 2.0
                by = cy + 5.0
                draw_answer_box(c, bx, by, bw, bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None)
                img_h = max(18.0, (cy + ch - 16.0) - (cy + 5.0 + bh + 12.0))
                draw_animal_cluster(c, item["src"], cx + 6, cy + 5.0 + bh + 12.0, cw - 12, img_h, item["count"])
            c.restoreState()

    elif kind == "compare_sym":
        rows = len(page.items)
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)
            box_sz = min(38.0, rh * 0.38)
            mid_x = x + w / 2.0 - box_sz / 2.0
            mid_y = ry + (rh - box_sz) / 2.0 - 2.0
            draw_answer_box(c, mid_x, mid_y, box_sz, box_sz, accent, "> / < / =", overlay_answer=item["answer"] if is_answer_overlay else None)
            draw_animal_cluster(c, item["left_src"], x + 8, ry + 6, max(24.0, (mid_x - 8) - (x + 8)), max(18.0, rh - 12), item["left_n"])
            draw_animal_cluster(c, item["right_src"], mid_x + box_sz + 8, ry + 6, max(24.0, (x + w - 8) - (mid_x + box_sz + 8)), max(18.0, rh - 12), item["right_n"])
            c.restoreState()

    elif kind == "match_num":
        rows = len(page.items)
        right_nums = page.extra.get("right_nums", [it["count"] for it in page.items])
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        left_w = w * 0.65
        right_w = w * 0.17
        num_box_h = min(54.0, rh * 0.60)
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.2)
            c.roundRect(x, ry, left_w, rh, radius=8, stroke=1, fill=1)
            draw_animal_cluster(c, item["src"], x + 6, ry + 5, left_w - 12, max(18.0, rh - 10), item["count"])

            rx = x + w - right_w
            ny = ry + (rh - num_box_h) / 2.0
            c.setFillColor(tint)
            c.roundRect(rx, ny, right_w, num_box_h, radius=8, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 20)
            c.drawCentredString(rx + right_w / 2.0, ny + num_box_h / 2.0 - 7, str(right_nums[idx]))

            left_dot_x = x + left_w + 13
            left_dot_y = ry + rh / 2.0
            c.setFillColor(accent)
            c.circle(left_dot_x, left_dot_y, 4.0, stroke=1, fill=1)

            if is_answer_overlay:
                match_row = right_nums.index(item["count"]) if item["count"] in right_nums else idx
                m_ry = top_y - (match_row + 1) * rh - match_row * gap
                right_dot_x = rx - 13
                right_dot_y = m_ry + rh / 2.0
                c.setStrokeColor(colors.HexColor("#DC2626"))
                c.setLineWidth(2.4)
                c.line(left_dot_x, left_dot_y, right_dot_x, right_dot_y)
                c.setFillColor(colors.HexColor("#DC2626"))
                c.circle(right_dot_x, right_dot_y, 4.5, stroke=1, fill=1)
            else:
                c.circle(rx - 13, ry + rh / 2.0, 4.0, stroke=1, fill=1)
            c.restoreState()

    elif kind in ("pick_max", "pick_min"):
        rows = len(page.items)
        gap = 5.5
        rh = (h - gap * max(0, rows - 1)) / max(1, rows)
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=8, stroke=1, fill=1)

            ans_bw = 62.0
            ans_bh = min(26.0, max(18.0, rh * 0.23))
            ans_bx = x + w - ans_bw - 10.0
            ans_by = ry + (rh - ans_bh) / 2.0
            draw_answer_box(c, ans_bx, ans_by, ans_bw, ans_bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None)

            prompt_h = 14.0
            img_bot = ry + prompt_h + 5.0
            img_h = max(14.0, (ry + rh - 5.0) - img_bot)
            half_w = max(18.0, ((ans_bx - 14.0) - (x + 10.0) - 14.0) / 2.0)
            draw_animal_cluster(c, item["left_src"], x + 10.0, img_bot, half_w, img_h, item["left_n"])
            draw_animal_cluster(c, item["right_src"], x + 10.0 + half_w + 14.0, img_bot, half_w, img_h, item["right_n"])

            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 8.5)
            lbl = f"{item['idx']}. Write GREATER number ({item['left_n']} or {item['right_n']}):" if item.get("ask_max", True) else f"{item['idx']}. Write LESS number ({item['left_n']} or {item['right_n']}):"
            c.drawString(x + 10.0, ry + 4.5, lbl)
            c.restoreState()

    elif kind in ("add_row", "sub_row"):
        n_items = len(page.items)
        cols = 2
        rows = max(1, math.ceil(n_items / cols))
        gap_x, gap_y = 12.0, 7.0
        cw = (w - gap_x * (cols - 1)) / cols
        ch = (h - gap_y * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap_x)
            cy = top_y - (r + 1) * ch - r * gap_y
            eq_str = f"{item['left_n']} {item['op_sym']} {item['right_n']} ="
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if (r + col) % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(cx, cy, cw, ch, radius=9, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 11.0)
            c.drawString(cx + 10, cy + ch - 15, f"{item['idx']}.")

            num_font_sz = 19.5
            box_w = 56.0
            box_h = min(38.0, max(28.0, ch * 0.50))
            eq_w = c.stringWidth(eq_str, "Helvetica-Bold", num_font_sz)
            start_x = cx + max(24.0, (cw - (eq_w + 10.0 + box_w)) / 2.0 + 8.0)
            mid_y = cy + ch / 2.0 - 2.0
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont("Helvetica-Bold", num_font_sz)
            c.drawString(start_x, mid_y - num_font_sz * 0.34, eq_str)
            draw_answer_box(c, start_x + eq_w + 10.0, mid_y - box_h / 2.0, box_w, box_h, accent, "", overlay_answer=item["answer"] if is_answer_overlay else None, font_size_override=17.5)
            c.restoreState()

    elif kind == "pattern_abc":
        rows = len(page.items)
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)

            choice_panel_w = w * 0.36
            panel_x = x + w - choice_panel_w - 8
            c.setStrokeColor(accent)
            c.setFillColor(tint)
            c.setLineWidth(1.1)
            c.roundRect(panel_x, ry + 5, choice_panel_w, rh - 10, radius=6, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 7.8)
            c.drawCentredString(panel_x + choice_panel_w / 2.0, ry + rh - 13, "Circle the next picture:")

            seq = item["seq"]
            slot_w = max(14.0, (((panel_x - 14) - (x + 8)) - 6 * (len(seq) - 1)) / len(seq))
            for s_idx, src in enumerate(seq):
                draw_animal_image(c, src, x + 8 + s_idx * (slot_w + 6), ry + 7, slot_w, max(18.0, rh - 14))

            choices = item["choices"]
            labels = ["A", "B", "C"]
            correct_idx = item.get("correct_idx", 0)
            ch_w = max(14.0, (choice_panel_w - 22) / 3.0)
            ch_h = max(20.0, rh - 24)
            for c_idx, c_src in enumerate(choices):
                cx = panel_x + 5 + c_idx * (ch_w + 6)
                is_right = is_answer_overlay and (c_idx == correct_idx)
                c.setStrokeColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFillColor(colors.HexColor("#FEF2F2") if is_right else colors.white)
                c.setLineWidth(2.2 if is_right else 1.1)
                c.roundRect(cx, ry + 7, ch_w, ch_h, radius=5, stroke=1, fill=1)
                c.setFillColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFont("Helvetica-Bold", 8.0)
                c.drawString(cx + 3, ry + 7 + ch_h - 10, labels[c_idx])
                draw_animal_image(c, c_src, cx + 3, ry + 10, max(10.0, ch_w - 6), max(12.0, ch_h - 13))
            c.restoreState()

    elif kind == "value_grid":
        legend = page.extra.get("legend", [])
        legend_h = 56.0
        legend_y = top_y - legend_h
        c.saveState()
        c.setStrokeColor(accent)
        c.setFillColor(tint)
        c.setLineWidth(1.3)
        c.roundRect(x, legend_y, w, legend_h, radius=8, stroke=1, fill=1)
        c.setFillColor(accent)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(x + 12, legend_y + legend_h - 12, "Picture Value Key:")
        col_w = (w - 24.0) / max(1, len(legend))
        for idx, l_item in enumerate(legend):
            lx = x + 12.0 + idx * col_w
            draw_animal_image(c, l_item["src"], lx + 4.0, legend_y + 4.0, 30.0, 30.0)
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont("Helvetica-Bold", 12.5)
            c.drawString(lx + 42.0, legend_y + 13.0, f"= {l_item['val']}")
        c.restoreState()

        grid_top = legend_y - 7.0
        grid_h = max(72.0, grid_top - (top_y - h))
        cols = 2
        rows = max(1, math.ceil(len(page.items) / cols))
        gap_x, gap_y = 12.0, 6.5
        cw = (w - gap_x * (cols - 1)) / cols
        ch = (grid_h - gap_y * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap_x)
            cy = grid_top - (r + 1) * ch - r * gap_y
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white)
            c.setLineWidth(1.2)
            c.roundRect(cx, cy, cw, ch, radius=8, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 9.0)
            c.drawString(cx + 8, cy + ch - 12, f"{item['idx']}.")
            bw, bh = 42.0, min(24.0, max(18.0, ch * 0.34))
            bx = cx + cw - bw - 8.0
            by = cy + (ch - bh) / 2.0 - 2.0
            draw_answer_box(c, bx, by, bw, bh, accent, "Value", overlay_answer=item["answer"] if is_answer_overlay else None)
            eq_x = bx - 10.0
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 12.0)
            c.drawCentredString(eq_x, cy + ch / 2.0 - 6, "=")
            left_bound = cx + 22.0
            avail_eq_w = max(44.0, (eq_x - 8.0) - left_bound)
            op_w = 14.0
            pic_w = max(18.0, (avail_eq_w - op_w) / 2.0)
            pic_h = max(22.0, min(ch - 18.0, 38.0))
            pic_y = cy + (ch - pic_h) / 2.0 - 2.0
            draw_animal_image(c, item["left_src"], left_bound, pic_y, pic_w, pic_h)
            c.drawCentredString(left_bound + pic_w + op_w / 2.0, cy + ch / 2.0 - 6, item["op"])
            draw_animal_image(c, item["right_src"], left_bound + pic_w + op_w, pic_y, pic_w, pic_h)
            c.restoreState()

    elif kind == "match_pair":
        rows = len(page.items)
        right_srcs = page.extra.get("right_srcs", [it["src"] for it in page.items])
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        side_w = w * 0.37
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.2)
            c.roundRect(x, ry, side_w, rh, radius=8, stroke=1, fill=1)
            draw_animal_image(c, item["src"], x + 6, ry + 5, side_w - 12, max(18.0, rh - 10))
            rx = x + w - side_w
            c.roundRect(rx, ry, side_w, rh, radius=8, stroke=1, fill=1)
            draw_animal_image(c, right_srcs[idx], rx + 6, ry + 5, side_w - 12, max(18.0, rh - 10))
            left_dot_x, left_dot_y = x + side_w + 13, ry + rh / 2.0
            c.setFillColor(accent)
            c.circle(left_dot_x, left_dot_y, 4.0, stroke=1, fill=1)
            if is_answer_overlay:
                m_row = item.get("match_idx", idx)
                m_ry = top_y - (m_row + 1) * rh - m_row * gap
                right_dot_x, right_dot_y = rx - 13, m_ry + rh / 2.0
                c.setStrokeColor(colors.HexColor("#DC2626"))
                c.setLineWidth(2.4)
                c.line(left_dot_x, left_dot_y, right_dot_x, right_dot_y)
                c.setFillColor(colors.HexColor("#DC2626"))
                c.circle(right_dot_x, right_dot_y, 4.5, stroke=1, fill=1)
            else:
                c.circle(rx - 13, ry + rh / 2.0, 4.0, stroke=1, fill=1)
            c.restoreState()

    else:
        cols = 2
        rows = max(1, math.ceil(len(page.items) / cols))
        gap_x, gap_y = 12.0, 6.5
        cw = (w - gap_x * (cols - 1)) / cols
        ch = (h - gap_y * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap_x)
            cy = top_y - (r + 1) * ch - r * gap_y
            row_kind = item.get("kind", kind)
            tokens = item.get("tokens", [("txt", ""), ("box", "ans")])
            ans_str = str(item.get("answer", ""))
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if (r + col) % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(cx, cy, cw, ch, radius=9, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 11.0)
            c.drawString(cx + 9, cy + ch - 14, f"{item['idx']}.")

            txt_font_sz = 19.5 if row_kind != "even_odd" else 14.0
            box_w = 68.0 if row_kind == "even_odd" else 48.0
            box_h = min(36.0, max(26.0, ch * 0.52))
            avail_start, avail_end = cx + 24.0, cx + cw - 10.0
            avail_w = max(50.0, avail_end - avail_start)
            total_tok_w = sum(
                (c.stringWidth(t_val, "Helvetica-Bold", txt_font_sz) + 7.0) if t_type == "txt" else (box_w + 7.0)
                for t_type, t_val in tokens
            )
            cur_x = avail_start + max(0.0, (avail_w - total_tok_w) / 2.0)
            mid_y = cy + ch / 2.0 - 2.0
            for t_type, t_val in tokens:
                if t_type == "txt":
                    c.setFillColor(colors.HexColor("#0F172A"))
                    c.setFont("Helvetica-Bold", txt_font_sz)
                    c.drawString(cur_x, mid_y - txt_font_sz * 0.34, t_val)
                    cur_x += c.stringWidth(t_val, "Helvetica-Bold", txt_font_sz) + 6.0
                else:
                    draw_answer_box(c, cur_x, mid_y - box_h / 2.0, box_w, box_h, accent, "", overlay_answer=ans_str if is_answer_overlay else None, font_size_override=17.5 if row_kind != "even_odd" else 12.5)
                    cur_x += box_w + 6.0
            c.restoreState()