import copy
import io
import math
import random
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


try:
    APP_DIR = Path(__file__).resolve().parent
except NameError:
    APP_DIR = Path.cwd()

SDCARD_DIR = Path("/sdcard/worksheet_factory")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

GRADE_LEVELS = {
    "Pre-K (Ages 3-4)": {"min_n": 1, "max_n": 5, "max_add": 5, "grade_tag": "Pre-K"},
    "Kindergarten (Ages 5-6)": {"min_n": 1, "max_n": 10, "max_add": 10, "grade_tag": "Kindergarten"},
    "Grade 1 (Ages 6-7)": {"min_n": 1, "max_n": 20, "max_add": 20, "grade_tag": "Grade 1"},
    "Grade 2 (Ages 7-8)": {"min_n": 2, "max_n": 50, "max_add": 50, "grade_tag": "Grade 2"},
    "Grade 3 (Ages 8-9)": {"min_n": 5, "max_n": 100, "max_add": 100, "grade_tag": "Grade 3"},
}

DIFFICULTY_PROFILES = {
    "Easy": {"label": "Easy", "scale": 0.55, "rows_boost": -1},
    "Medium": {"label": "Medium", "scale": 0.85, "rows_boost": 0},
    "Challenge": {"label": "Challenge", "scale": 1.15, "rows_boost": 1},
}

FRAME_OPTIONS = {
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
}

PALETTES = [
    ("#0F172A", "#F8FAFC"),
    ("#1E3A8A", "#EFF6FF"),
    ("#14532D", "#F0FDF4"),
    ("#9A3412", "#FFF7ED"),
    ("#5B21B6", "#F5F3FF"),
    ("#0E7490", "#ECFEFF"),
    ("#9D174D", "#FDF2F8"),
    ("#854D0E", "#FEFCE8"),
]

FALLBACK_KEYS = [
    "dolphin", "cat", "bear", "dinosaur", "turtle", "dog",
    "elephant", "lion", "frog", "owl", "fox", "rabbit",
    "panda", "monkey", "penguin", "duck", "koala", "giraffe",
]

_FONT_DISCOVERY_CACHE: dict[str, dict[str, str]] = {}
_REGISTERED_PDF_FONTS: set[str] = set()
_PIL_FONT_CACHE: dict[tuple[int, bool, str], ImageFont.ImageFont | ImageFont.FreeTypeFont] = {}
_SCAN_CACHE: dict[str, dict[str, list[Path]]] = {}
_READER_CACHE: dict[str, tuple[ImageReader, tuple[float, float]] | None] = {}


def clear_generator_caches():
    _FONT_DISCOVERY_CACHE.clear()
    _REGISTERED_PDF_FONTS.clear()
    _PIL_FONT_CACHE.clear()
    _SCAN_CACHE.clear()
    _READER_CACHE.clear()


def _sanitize_text(text: str) -> str:
    s = str(text or "")
    s = s.replace("✔", "").replace("✓", "").replace("$", "").replace("\\Box", "").replace("\\boxed", "")
    s = re.sub(r"\$\(\s*>\s*,\s*<\s*,\s*=\s*,?\s*\$?\s*greater\s*,\s*less\s*\)", "(>, <, =)", s, flags=re.I)
    s = s.replace("$(>, <, =, $ greater, less)", "(>, <, =)")
    s = re.sub(r"\.\.+", ".", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _cmp_symbol(a: int, b: int) -> str:
    if a > b:
        return ">"
    if a < b:
        return "<"
    return "="


@dataclass
class WorksheetConfig:
    grade_level: str = "Kindergarten (Ages 5-6)"
    subject: str = "Math"
    topic_choice: str = "ALL_IN_GRADE"
    custom_topic: str = ""
    difficulty: str = "Medium"
    selected_topics: list[str] = field(default_factory=list)
    selected_categories: list[str] = field(default_factory=list)
    total_pages: int = 25
    seed: int = 2026
    topic_order_mode: str = "Varied Every Page"
    include_answer_key: bool = True
    frame_style: str = "Auto (Varied)"
    font_choice: str = "Auto (Default)"
    variant_offset: int = 0


@dataclass
class PageData:
    page_num: int
    topic: str
    format_kind: str
    title: str
    instruction: str
    layout_id: int
    accent_hex: str
    tint_hex: str
    badge_src: tuple[str, str | None]
    items: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def _build_diverse_topics_for_grade(grade_tag: str) -> dict[str, tuple[str, str, str]]:
    if grade_tag == "Pre-K":
        specs = [
            ("Spot & Count Critters (1-5)", "Count the friendly pictures in each big card and write the number.", "prek_spot_count"),
            ("More or Fewer Picture Sets", "Look at both picture sets and write the number with MORE or FEWER.", "prek_more_less"),
            ("Neighbor Number Hop (1-5)", "Fill in the missing neighbor number in each short path.", "prek_neighbor_1_5"),
            ("Add One More Picture (+1)", "Start with the group and add 1 more picture to find the total.", "prek_plus_one"),
            ("Take One Away (-1)", "Start with the group, take 1 away, and write how many stay.", "prek_minus_one"),
            ("Finish the AB Picture Pattern", "Look at the repeating pair and pick A or B for the next spot.", "prek_ab_copy"),
        ]
    elif grade_tag == "Kindergarten":
        specs = [
            ("Count & Match Quantities (1-10)", "Count the objects on the left and draw a line to the matching number.", "match_num"),
            ("Compare Sets with >, <, =", "Compare left and right picture groups and write >, <, or =.", "compare_sym"),
            ("5-Number Sequence (Fill 2)", "Fill in the 2 missing boxes in each 5-number sequence.", "seq_5_fill2"),
            ("Addition Within 10", "Solve each addition problem and write the sum.", "add_row"),
            ("Subtraction Within 10", "Solve each subtraction problem and write what remains.", "sub_row"),
            ("Pattern Sequences (A, B, C)", "Look at the pattern and circle A, B, or C for what comes next.", "pattern_abc"),
        ]
    elif grade_tag == "Grade 1":
        specs = [
            ("Group & Count Sets to 20", "Count the grouped objects and record the total in the box.", "g1_tenframe_count"),
            ("Compare Two Sums (>, <, =)", "Find both sides and write >, <, or = in the middle box.", "g1_expr_compare"),
            ("Missing Addend Detective", "Find the missing number needed to complete each addition sentence.", "missing_add_part"),
            ("Doubles & Twin Sums", "Solve each double addition fact quickly and accurately.", "double_add"),
            ("Missing Number Subtraction", "Find the missing number that makes each subtraction true.", "missing_sub_part"),
            ("Number Rule & Step Chains", "Follow the step rule along the chain and fill the missing box.", "g1_rule_chain"),
        ]
    elif grade_tag == "Grade 2":
        specs = [
            ("Tens & Ones Place Value", "Break each two-digit number into Tens and Ones.", "g2_place_value"),
            ("Three-Number Addition Sprint", "Add all three numbers together and write the total.", "triple_add"),
            ("Two-Step Add & Subtract", "Add the first two numbers, subtract the third, and write the result.", "add_sub_mix"),
            ("Skip-Counting Number Tracks", "Complete the missing step in each skip-counting track.", "g2_skip_grid"),
            ("Balanced Equations (=)", "Find the missing number so both sides equal the same value.", "g2_balance_eq"),
            ("Growing & Shrinking Patterns", "Spot how the pattern changes and write the next number.", "g2_grow_pattern"),
        ]
    else:
        specs = [
            ("Multi-Term Addition to 100", "Add the numbers carefully and write the exact sum.", "g3_multi_add"),
            ("Two-Digit Subtraction to 100", "Subtract the smaller number from the larger and write the difference.", "g3_high_sub"),
            ("Mystery Box Equations", "Solve for the missing number in each equation.", "g3_mystery_box"),
            ("Step-Jump Sequences to 100", "Identify the jump size and fill in the missing number.", "g3_jump_seq"),
            ("Three-Step Mixed Operations", "Solve step by step from left to right.", "g3_triple_op"),
            ("Expression Duel (>, <, =)", "Evaluate both expressions and compare using >, <, or =.", "g3_duel_cmp"),
        ]

    prefix = grade_tag.lower().replace(" ", "_").replace("-", "_")
    out: dict[str, tuple[str, str, str]] = {}
    for idx, (title, inst, kind) in enumerate(specs, start=1):
        key = f"{prefix}_t{idx:02d}"
        out[key] = (f"{idx}. {_sanitize_text(title)}", _sanitize_text(inst), kind)
    return out


GRADE_TOPICS: dict[str, dict[str, tuple[str, str, str]]] = {
    grade_name: _build_diverse_topics_for_grade(meta["grade_tag"])
    for grade_name, meta in GRADE_LEVELS.items()
}

TOPICS: dict[str, tuple[str, str, str]] = {}
for _g_topics in GRADE_TOPICS.values():
    TOPICS.update(_g_topics)


def get_topics_for_grade(grade_level: str) -> dict[str, tuple[str, str, str]]:
    if grade_level in GRADE_TOPICS:
        return dict(GRADE_TOPICS[grade_level])
    return dict(GRADE_TOPICS["Kindergarten (Ages 5-6)"])


def discover_available_fonts(extra_font_path: Path | str | None = None) -> dict[str, str]:
    cache_key = str(Path(extra_font_path).resolve()) if extra_font_path else "__default__"
    if cache_key in _FONT_DISCOVERY_CACHE:
        return dict(_FONT_DISCOVERY_CACHE[cache_key])

    fonts: dict[str, str] = {}
    search_files: list[Path] = []

    if extra_font_path:
        ep = Path(extra_font_path)
        if ep.exists() and ep.is_file():
            search_files.append(ep)

    for base in (APP_DIR, SDCARD_DIR):
        for sub in (base, base / "fonts"):
            if sub.exists() and sub.is_dir():
                for p in sorted(sub.rglob("*.ttf"), key=lambda x: x.name.lower()):
                    if p not in search_files:
                        search_files.append(p)

    for p in search_files:
        label = p.stem
        if label in fonts and str(fonts[label]) != str(p):
            label = f"{p.stem} ({p.parent.name})"
        fonts[label] = str(p)

    _FONT_DISCOVERY_CACHE[cache_key] = dict(fonts)
    return fonts


def register_display_font(
    font_choice: str = "Auto (Default)",
    custom_font_path: Path | str | None = None,
) -> str:
    safe_tag = "".join(ch if ch.isalnum() else "_" for ch in (font_choice or "default"))[:24]
    font_name = f"WorksheetDisplayFont_{safe_tag}"
    if font_name in _REGISTERED_PDF_FONTS:
        return font_name

    available = discover_available_fonts(extra_font_path=custom_font_path)
    chosen_path: str | None = None
    if custom_font_path and Path(custom_font_path).exists():
        chosen_path = str(custom_font_path)
    elif font_choice and font_choice != "Auto (Default)" and font_choice in available:
        chosen_path = available[font_choice]
    elif available:
        chosen_path = next(iter(available.values()))

    if chosen_path:
        try:
            pdfmetrics.registerFont(TTFont(font_name, chosen_path))
            _REGISTERED_PDF_FONTS.add(font_name)
            return font_name
        except Exception:
            pass
    return "Helvetica-Bold"


def _resolve_pil_font_path(bold: bool = False, font_choice: str = "Auto (Default)") -> str | None:
    available = discover_available_fonts()
    if font_choice and font_choice != "Auto (Default)" and font_choice in available:
        return available[font_choice]

    preferred_names = [
        "KGPrimaryPenmanship",
        "Fredoka",
        "Baloo2",
        "Nunito",
        "Comic",
    ]
    for pref in preferred_names:
        for k, fp in available.items():
            if pref.lower() in k.lower() and Path(fp).exists():
                return fp

    if available:
        first_fp = next(iter(available.values()))
        if Path(first_fp).exists():
            return first_fp

    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if bold else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf") if bold else Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        APP_DIR / "fonts" / "KGPrimaryPenmanship.ttf",
        SDCARD_DIR / "fonts" / "KGPrimaryPenmanship.ttf",
    ]
    for fp in candidates:
        if fp.exists():
            return str(fp)
    return None


def _load_pil_font(size: int, bold: bool = False, font_choice: str = "Auto (Default)"):
    sz = max(18, int(size))
    fp_str = _resolve_pil_font_path(bold=bold, font_choice=font_choice) or "__default__"
    key = (sz, bool(bold), fp_str)
    cached = _PIL_FONT_CACHE.get(key)
    if cached is not None:
        return cached

    if fp_str != "__default__":
        try:
            font_obj = ImageFont.truetype(fp_str, size=sz)
            _PIL_FONT_CACHE[key] = font_obj
            return font_obj
        except Exception:
            pass
    fb = ImageFont.load_default()
    _PIL_FONT_CACHE[key] = fb
    return fb


def _fit_font_to_width(text: str, max_width: int, start_size: int, bold: bool = True, font_choice: str = "Auto (Default)"):
    sz = start_size
    while sz >= 28:
        f = _load_pil_font(sz, bold=bold, font_choice=font_choice)
        bbox = f.getbbox(text)
        if (bbox[2] - bbox[0]) <= max_width:
            return f
        sz -= 4
    return _load_pil_font(28, bold=bold, font_choice=font_choice)


def scan_categorized_images(
    extra_category_dirs: dict[str, Path] | None = None,
) -> dict[str, list[Path]]:
    cache_sig = "|".join(
        f"{k}={Path(v).resolve()}" for k, v in sorted((extra_category_dirs or {}).items())
    ) or "__default__"
    if cache_sig in _SCAN_CACHE:
        return {k: list(v) for k, v in _SCAN_CACHE[cache_sig].items()}

    categories: dict[str, list[Path]] = {}
    seen_resolved: set[Path] = set()

    def add_file(cat_name: str, file_path: Path):
        if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            return
        rp = file_path.resolve()
        if rp in seen_resolved:
            return
        seen_resolved.add(rp)
        clean_cat = cat_name.strip().replace("_", " ").title() or "General"
        categories.setdefault(clean_cat, []).append(file_path)

    if extra_category_dirs:
        for cat_name, folder in extra_category_dirs.items():
            if folder.exists() and folder.is_dir():
                for p in sorted(folder.rglob("*"), key=lambda x: str(x).lower()):
                    add_file(cat_name, p)

    roots = [
        APP_DIR / "assets",
        APP_DIR / "images",
        SDCARD_DIR / "assets",
        SDCARD_DIR / "images",
    ]

    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for item in sorted(root.iterdir(), key=lambda x: x.name.lower()):
            if item.is_file():
                add_file("General", item)
            elif item.is_dir():
                if item.name.lower() == "color":
                    subdirs = [sub for sub in item.iterdir() if sub.is_dir()]
                    if subdirs:
                        for sub in sorted(subdirs, key=lambda x: x.name.lower()):
                            for p in sorted(sub.rglob("*"), key=lambda x: str(x).lower()):
                                add_file(sub.name, p)
                    else:
                        for p in sorted(item.rglob("*"), key=lambda x: str(x).lower()):
                            add_file("Animals (Color)", p)
                else:
                    for p in sorted(item.rglob("*"), key=lambda x: str(x).lower()):
                        add_file(item.name, p)

    for cat in categories:
        categories[cat].sort(key=lambda x: x.name.lower())

    _SCAN_CACHE[cache_sig] = {k: list(v) for k, v in categories.items()}
    return {k: list(v) for k, v in categories.items()}


def get_pool_for_categories(
    categories_map: dict[str, list[Path]],
    selected_categories: list[str] | None,
) -> list[Path]:
    pool: list[Path] = []
    seen: set[Path] = set()
    target_cats = (
        [c for c in selected_categories if c in categories_map]
        if selected_categories
        else list(categories_map.keys())
    )
    for cat in target_cats:
        for p in categories_map.get(cat, []):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                pool.append(p)
    return pool


def pick_unique_sources(
    num_items: int,
    rng: random.Random,
    image_pool: list[Path],
) -> list[tuple[str, str | None]]:
    selected: list[tuple[str, str | None]] = []
    used_paths: set[Path] = set()
    if image_pool:
        sample_n = min(num_items, len(image_pool))
        for img_path in rng.sample(image_pool, sample_n):
            rp = img_path.resolve()
            if rp not in used_paths:
                used_paths.add(rp)
                selected.append((img_path.stem, str(img_path)))

    if len(selected) < num_items:
        used_keys = {k for k, _ in selected}
        fb = list(FALLBACK_KEYS)
        rng.shuffle(fb)
        for k in fb:
            if len(selected) >= num_items:
                break
            if k not in used_keys:
                used_keys.add(k)
                selected.append((k, None))

    while len(selected) < num_items:
        idx_num = len(selected) + 1
        selected.append((f"critter_{idx_num}", None))

    return selected


def _number_range(cfg: WorksheetConfig, grade_tag: str) -> tuple[int, int]:
    """คำนวณช่วงตัวเลขตามระดับชั้นและระดับความยาก (Easy / Medium / Challenge) ให้ชัดเจนในแต่ละชั้น"""
    g = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])
    d = DIFFICULTY_PROFILES.get(cfg.difficulty, DIFFICULTY_PROFILES["Medium"])
    base_low = int(g["min_n"])
    base_high = int(g["max_n"])

    if grade_tag == "Pre-K":
        low = 1
        if cfg.difficulty == "Easy":
            high = 3
        elif cfg.difficulty == "Challenge":
            high = 5
        else:
            high = 4
        return low, high

    low = base_low
    if cfg.difficulty == "Easy":
        low = max(1, int(round(base_low * 0.7))) if base_low > 2 else 1
        high = max(low + 3, int(round(base_high * float(d["scale"]))))
    elif cfg.difficulty == "Challenge":
        low = min(max(1, base_high // 4), base_low + max(1, (base_high - base_low) // 8))
        high = max(low + 4, min(int(base_high * 1.25), int(round(base_high * float(d["scale"])))))
    else:
        high = max(low + 3, min(base_high, int(round(base_high * float(d["scale"])))))

    return low, max(low + 2, high)


def _max_sum_for_grade_and_diff(cfg: WorksheetConfig, grade_tag: str) -> int:
    """คำนวณเพดานผลบวก/ตัวตั้งตามระดับชั้นและความยาก"""
    g = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])
    d = DIFFICULTY_PROFILES.get(cfg.difficulty, DIFFICULTY_PROFILES["Medium"])
    base_add = int(g["max_add"])

    if grade_tag == "Pre-K":
        return {"Easy": 3, "Medium": 4, "Challenge": 5}.get(cfg.difficulty, 4)

    if cfg.difficulty == "Easy":
        return max(4, int(round(base_add * float(d["scale"]))))
    if cfg.difficulty == "Challenge":
        return max(6, int(round(base_add * float(d["scale"]))))
    return max(5, int(round(base_add * float(d["scale"]))))


def _row_count_for_grade_and_diff(
    cfg: WorksheetConfig,
    grade_tag: str,
    default_even: int = 4,
    default_odd: int = 4,
    variant_index: int = 0,
    rng: random.Random | None = None,
) -> int:
    boost = DIFFICULTY_PROFILES.get(cfg.difficulty, DIFFICULTY_PROFILES["Medium"])["rows_boost"]
    jitter = rng.choice([-1, 0, 0]) if rng is not None else 0
    base = default_even if (variant_index % 2 == 0) else default_odd
    if grade_tag == "Pre-K":
        base = min(3, base)
        return max(2, min(4, base + boost + jitter))
    return max(3, min(6, base + boost + jitter))


def _clean_label(raw: str) -> str:
    return raw.replace("_", " ").replace("-", " ").strip().title() or "Item"


def _resolve_custom_topic_subkinds(custom_text: str, grade_tag: str) -> list[tuple[str, str, str]]:
    t = (custom_text or "").strip().lower()
    if any(k in t for k in ("count", "นับ", "number", "เลข", "sequence", "ลำดับ", "skip", "ข้าม")):
        if grade_tag == "Pre-K":
            return [("prek_spot_count", f"{custom_text.strip()} — Count", "Count and write the number."), ("prek_neighbor_1_5", f"{custom_text.strip()} — Next Number", "Fill in the missing number.")]
        if grade_tag == "Grade 1":
            return [("g1_tenframe_count", f"{custom_text.strip()} — Group Count", "Count the grouped items."), ("g1_rule_chain", f"{custom_text.strip()} — Step Chain", "Follow the step rule.")]
        if grade_tag in ("Grade 2", "Grade 3"):
            return [("g2_skip_grid", f"{custom_text.strip()} — Skip Track", "Complete the sequence."), ("g2_grow_pattern", f"{custom_text.strip()} — Pattern Rule", "Find the next number.")]
        return [("seq_5_fill2", f"{custom_text.strip()} — Sequence", "Fill in the 2 missing boxes."), ("match_num", f"{custom_text.strip()} — Match", "Match sets to numbers.")]
    if any(k in t for k in ("sub", "ลบ", "take", "minus")):
        if grade_tag == "Pre-K":
            return [("prek_minus_one", f"{custom_text.strip()} — Take 1", "Take 1 away and write how many remain.")]
        if grade_tag == "Grade 1":
            return [("missing_sub_part", f"{custom_text.strip()} — Missing Subtrahend", "Write the missing number.")]
        if grade_tag == "Grade 2":
            return [("add_sub_mix", f"{custom_text.strip()} — Add & Subtract", "Solve step by step.")]
        if grade_tag == "Grade 3":
            return [("g3_high_sub", f"{custom_text.strip()} — Subtraction to 100", "Subtract carefully.")]
        return [("sub_row", f"{custom_text.strip()} — Subtraction", "Subtract and write what remains.")]
    if any(k in t for k in ("pattern", "แบบรูป", "shape", "รูปทรง")):
        if grade_tag == "Pre-K":
            return [("prek_ab_copy", f"{custom_text.strip()} — AB Pattern", "Choose A or B.")]
        if grade_tag in ("Grade 2", "Grade 3"):
            return [("g2_grow_pattern", f"{custom_text.strip()} — Number Pattern", "Find the next number.")]
        return [("pattern_abc", f"{custom_text.strip()} — A/B/C Pattern", "Circle A, B, or C.")]
    if grade_tag == "Pre-K":
        return [("prek_plus_one", f"{custom_text.strip()} — Add 1", "Add 1 more and write the total.")]
    if grade_tag == "Grade 1":
        return [("missing_add_part", f"{custom_text.strip()} — Missing Addend", "Write the missing number."), ("double_add", f"{custom_text.strip()} — Doubles", "Add the twin numbers.")]
    if grade_tag == "Grade 2":
        return [("triple_add", f"{custom_text.strip()} — 3-Number Sum", "Add all three numbers."), ("g2_balance_eq", f"{custom_text.strip()} — Balance =", "Make both sides equal.")]
    if grade_tag == "Grade 3":
        return [("g3_multi_add", f"{custom_text.strip()} — Multi-Term Add", "Find the sum."), ("g3_mystery_box", f"{custom_text.strip()} — Mystery Box", "Solve for the missing value.")]
    return [("add_row", f"{custom_text.strip()} — Addition", "Solve and write the sum.")]


def _grade_name_from_tag(grade_tag: str) -> str:
    for k, v in GRADE_LEVELS.items():
        if v["grade_tag"] == grade_tag:
            return k
    return "Kindergarten (Ages 5-6)"


def _subformats_for_single_topic(
    topic_key: str,
    base_kind: str,
    grade_tag: str,
    difficulty: str,
    custom_topic: str = "",
    variant_index: int = 0,
    variant_offset: int = 0,
) -> list[tuple[str, str, str]]:
    eff_offset = int(variant_offset or 0)
    rot_idx = int(variant_index or 0) + eff_offset
    if topic_key == "CUSTOM_TOPIC" and custom_topic.strip():
        specs = _resolve_custom_topic_subkinds(custom_topic, grade_tag)
    else:
        g_map = GRADE_TOPICS.get(_grade_name_from_tag(grade_tag), GRADE_TOPICS["Kindergarten (Ages 5-6)"])
        all_specs = list(g_map.values())
        specs = [(kind, title.split(". ", 1)[-1], inst) for title, inst, kind in all_specs]
    if not specs:
        return [(base_kind, custom_topic.strip() or "Practice", "Solve each problem carefully.")]
    shift = rot_idx % len(specs)
    return specs[shift:] + specs[:shift]


def _item_signature(item: dict) -> str:
    kind = item.get("kind", "")
    if kind == "compare_sym" or ("left_n" in item and "right_n" in item and kind in ("compare_sym", "")):
        ln = int(item.get("left_n", 0))
        rn = int(item.get("right_n", 0))
        return f"compare_sym|{ln}|{rn}|{_cmp_symbol(ln, rn)}"
    if kind == "seq_5_fill2":
        vals = item.get("seq_vals", [])
        blanks = tuple(sorted(item.get("blank_indices", [])))
        return f"seq5|{item.get('step_mode', '')}|{tuple(vals)}|{blanks}"
    if "tokens" in item and item["tokens"]:
        tok_part = " ".join(f"{t_type}:{t_val}" for t_type, t_val in item["tokens"])
        return f"{kind}|{tok_part}|{item.get('answer', '')}"
    if "left_n" in item and "right_n" in item:
        return f"{kind}|{item.get('op_sym', '')}|{item['left_n']}|{item['right_n']}|{item.get('answer', '')}"
    if "count" in item:
        src_key = (item.get("src") or ("", ""))[0]
        return f"{kind}|{src_key}|{item['count']}|{item.get('answer', '')}"
    if "seq" in item:
        seq_key = ",".join((s or ("", ""))[0] for s in item.get("seq", []))
        c_key = ",".join((s or ("", ""))[0] for s in item.get("choices", []))
        return f"pattern|{seq_key}|{c_key}|{item.get('correct_idx', 0)}"
    return f"{kind}|{item.get('idx', '')}|{item.get('answer', '')}"


def _build_seq5_item(
    idx: int,
    src: tuple[str, str | None],
    low: int,
    high: int,
    grade_tag: str,
    difficulty: str,
    rng: random.Random,
    used_sigs: set[str] | None = None,
) -> dict:
    used_set = used_sigs if used_sigs is not None else set()
    modes: list[tuple[str, int]] = [("inc", 1)]
    if grade_tag in ("Kindergarten", "Grade 1", "Grade 2", "Grade 3"):
        modes.append(("inc", 2))
    if grade_tag in ("Grade 1", "Grade 2", "Grade 3"):
        modes.append(("dec", 1))
    if grade_tag in ("Grade 2", "Grade 3"):
        modes.append(("inc", 5))
    if grade_tag == "Grade 3":
        modes.append(("inc", 10))

    blank_patterns = [(0, 1), (3, 4), (1, 3), (2, 4), (0, 3)]
    candidate: dict = {}
    for _ in range(120):
        direction, step = rng.choice(modes)
        if difficulty == "Easy":
            step = 1
            direction = "inc"
        span = 4 * step
        if span > (high - low):
            step = 1
            span = min(4, max(1, high - low))
        if direction == "inc":
            max_start = max(low, high - span)
            start_v = rng.randint(low, max_start)
            seq_vals = [start_v + i * step for i in range(5)]
        else:
            min_start = min(high, low + span)
            start_v = rng.randint(min_start, high)
            seq_vals = [start_v - i * step for i in range(5)]

        b_idx_1, b_idx_2 = rng.choice(blank_patterns)
        blanks = sorted({b_idx_1, b_idx_2})
        missing_ans = [str(seq_vals[b]) for b in blanks]
        candidate = {
            "idx": idx,
            "kind": "seq_5_fill2",
            "src": src,
            "seq_vals": seq_vals,
            "blank_indices": blanks,
            "step_mode": f"{direction}_{step}",
            "answer": f"{missing_ans[0]}, {missing_ans[1]}",
        }
        sig = _item_signature(candidate)
        if sig not in used_set:
            used_set.add(sig)
            return candidate
    return candidate


def _build_expr_item(
    kind: str,
    idx: int,
    src: tuple[str, str | None],
    low: int,
    high: int,
    grade_tag: str,
    difficulty: str,
    rng: random.Random,
    used_sigs: set[str] | None = None,
) -> dict:
    if kind == "seq_5_fill2":
        return _build_seq5_item(idx, src, low, high, grade_tag, difficulty, rng, used_sigs=used_sigs)

    cap_hi = max(5, high)
    used_set = used_sigs if used_sigs is not None else set()
    candidate: dict = {}

    for _ in range(120):
        if kind == "missing_add_part":
            total_v = rng.randint(max(3, low + 2), cap_hi)
            part_a = rng.randint(1, max(1, total_v - 1))
            part_b = total_v - part_a
            tokens = [("txt", f"{part_a} +"), ("box", "blank"), ("txt", f"= {total_v}")]
            ans = str(part_b)
        elif kind == "missing_sub_part":
            hi_v = rng.randint(max(3, low + 2), cap_hi)
            sub_v = rng.randint(1, max(1, hi_v - 1))
            rem_v = hi_v - sub_v
            tokens = [("txt", f"{hi_v} -"), ("box", "blank"), ("txt", f"= {rem_v}")]
            ans = str(sub_v)
        elif kind == "triple_add":
            part_cap = max(2, cap_hi // 3)
            a_t = rng.randint(1, part_cap)
            b_t = rng.randint(1, part_cap)
            c_t = rng.randint(1, max(1, cap_hi - a_t - b_t))
            tokens = [("txt", f"{a_t} + {b_t} + {c_t} ="), ("box", "ans")]
            ans = str(a_t + b_t + c_t)
        elif kind == "add_sub_mix":
            a_m = rng.randint(1, max(2, cap_hi // 2))
            b_m = rng.randint(1, max(2, cap_hi - a_m))
            hi_mix = a_m + b_m
            sub_part = rng.randint(1, max(1, hi_mix - 1))
            tokens = [("txt", f"{a_m} + {b_m} - {sub_part} ="), ("box", "ans")]
            ans = str(hi_mix - sub_part)
        elif kind == "g1_expr_compare":
            l1 = rng.randint(1, max(2, cap_hi // 2))
            l2 = rng.randint(1, max(2, cap_hi - l1))
            r1 = rng.randint(1, max(2, cap_hi // 2))
            r2 = rng.randint(1, max(2, cap_hi - r1))
            lv = l1 + l2
            rv = r1 + r2
            tokens = [("txt", f"{l1}+{l2}"), ("box", "cmp"), ("txt", f"{r1}+{r2}")]
            ans = _cmp_symbol(lv, rv)
        elif kind == "g1_rule_chain":
            step_r = 2 if idx % 2 == 0 else 5
            if step_r * 3 > cap_hi:
                step_r = 1
            st = rng.randint(low, max(low, cap_hi - step_r * 3))
            v1, v2, v3, v4 = st, st + step_r, st + 2 * step_r, st + 3 * step_r
            tokens = [("txt", f"+{step_r}:  {v1} -> {v2} -> {v3} ->"), ("box", "ans")]
            ans = str(v4)
        elif kind == "g2_place_value":
            num_pv = rng.randint(max(10, low), cap_hi)
            tens_v = num_pv // 10
            ones_v = num_pv % 10
            if idx % 2 == 0:
                tokens = [("txt", f"{num_pv} = {tens_v} tens +"), ("box", "ans"), ("txt", "ones")]
                ans = str(ones_v)
            else:
                tokens = [("txt", f"{tens_v} tens + {ones_v} ones ="), ("box", "ans")]
                ans = str(num_pv)
        elif kind == "g2_skip_grid":
            step_s = rng.choice([2, 5, 10])
            if step_s * 4 > cap_hi:
                step_s = 2
            st_s = rng.randint(low, max(low, cap_hi - step_s * 3))
            seq_s = [st_s + k * step_s for k in range(4)]
            tokens = [("txt", f"{seq_s[0]}, {seq_s[1]}, {seq_s[2]},"), ("box", "ans")]
            ans = str(seq_s[3])
        elif kind == "g2_balance_eq":
            target_b = rng.randint(max(6, low + 4), cap_hi)
            l_a = rng.randint(1, target_b - 1)
            l_b = target_b - l_a
            r_a = rng.randint(1, target_b - 1)
            r_b = target_b - r_a
            tokens = [("txt", f"{l_a} + {l_b} = {r_a} +"), ("box", "ans")]
            ans = str(r_b)
        elif kind == "g2_grow_pattern":
            step_g = rng.randint(2, 6)
            st_g = rng.randint(low, max(low, cap_hi - step_g * 3))
            p_vals = [st_g + k * step_g for k in range(4)]
            tokens = [("txt", f"{p_vals[0]}, {p_vals[1]}, {p_vals[2]},"), ("box", "ans")]
            ans = str(p_vals[3])
        elif kind == "g3_multi_add":
            a3 = rng.randint(max(5, low), max(10, cap_hi // 2))
            b3 = rng.randint(max(5, low), max(10, cap_hi - a3))
            tokens = [("txt", f"{a3} + {b3} ="), ("box", "ans")]
            ans = str(a3 + b3)
        elif kind == "g3_high_sub":
            hi3 = rng.randint(max(12, low + 6), cap_hi)
            lo3 = rng.randint(max(3, low), hi3 - 1)
            tokens = [("txt", f"{hi3} - {lo3} ="), ("box", "ans")]
            ans = str(hi3 - lo3)
        elif kind == "g3_mystery_box":
            m_tot = rng.randint(max(12, low + 6), cap_hi)
            m_a = rng.randint(max(3, low), m_tot - 2)
            m_b = m_tot - m_a
            tokens = [("txt", "?"), ("txt", f"+ {m_a} = {m_tot}  ( ? ="), ("box", "ans"), ("txt", ")")]
            ans = str(m_b)
        elif kind == "g3_jump_seq":
            jump = rng.choice([5, 10])
            st_j = rng.randint(low, max(low, cap_hi - jump * 3))
            j_vals = [st_j + k * jump for k in range(4)]
            tokens = [("txt", f"{j_vals[0]}, {j_vals[1]},"), ("box", "ans"), ("txt", f", {j_vals[3]}")]
            ans = str(j_vals[2])
        elif kind == "g3_triple_op":
            t1 = rng.randint(max(5, low), max(15, cap_hi // 2))
            t2 = rng.randint(2, max(4, cap_hi - t1))
            t3 = rng.randint(1, max(1, t1 + t2 - 1))
            tokens = [("txt", f"{t1} + {t2} - {t3} ="), ("box", "ans")]
            ans = str(t1 + t2 - t3)
        elif kind == "g3_duel_cmp":
            d1 = rng.randint(max(5, low), max(15, cap_hi // 2))
            d2 = rng.randint(2, max(4, cap_hi - d1))
            d3 = rng.randint(max(5, low), max(15, cap_hi // 2))
            d4 = rng.randint(2, max(4, cap_hi - d3))
            tokens = [("txt", f"{d1}+{d2}"), ("box", "cmp"), ("txt", f"{d3}+{d4}")]
            ans = _cmp_symbol(d1 + d2, d3 + d4)
        else:
            sum_target = rng.randint(max(2, low + 1), cap_hi)
            a_v = rng.randint(1, max(1, sum_target - 1))
            b_v = sum_target - a_v
            tokens = [("txt", f"{a_v} + {b_v} ="), ("box", "ans")]
            ans = str(sum_target)

        candidate = {
            "idx": idx,
            "kind": kind,
            "src": src,
            "tokens": tokens,
            "answer": ans,
        }
        sig = _item_signature(candidate)
        if sig not in used_set:
            used_set.add(sig)
            return candidate

    return candidate


def generate_single_page_data(
    page_num: int,
    topic: str,
    cfg: WorksheetConfig,
    pool: list[Path],
    rng: random.Random,
    variant_index: int = 0,
    single_topic_mode: bool = False,
    page_seen: set[str] | None = None,
    global_seen: set[str] | None = None,
    variant_offset: int | None = None,
) -> PageData:
    eff_offset = int(variant_offset if variant_offset is not None else getattr(cfg, "variant_offset", 0) or 0)
    rot_variant = int(variant_index or 0) + eff_offset

    grade_tag = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])["grade_tag"]
    low, high = _number_range(cfg, grade_tag)
    accent, tint = PALETTES[(rng.randrange(len(PALETTES)) + eff_offset) % len(PALETTES)]
    badge = pick_unique_sources(1, rng, pool)[0]
    layout_id = rng.randint(0, 9999) + eff_offset * 37
    set_badge = f" • Set #{eff_offset + 1}" if eff_offset > 0 else ""
    local_seen: set[str] = page_seen if page_seen is not None else set()
    all_seen: set[str] = global_seen if global_seen is not None else set()

    def _is_dup(sig: str) -> bool:
        return (sig in local_seen) or (sig in all_seen)

    def _mark_seen(sig: str):
        local_seen.add(sig)
        all_seen.add(sig)

    if topic == "CUSTOM_TOPIC" and cfg.custom_topic.strip():
        clean_custom = _sanitize_text(cfg.custom_topic.strip())
        sub_choices = _subformats_for_single_topic(
            "CUSTOM_TOPIC",
            "add_row",
            grade_tag,
            cfg.difficulty,
            custom_topic=clean_custom,
            variant_index=variant_index,
            variant_offset=eff_offset,
        )
        kind, sub_label, sub_inst = sub_choices[rot_variant % len(sub_choices)]
        chosen_title = _sanitize_text(f"{clean_custom} ({grade_tag} • {cfg.difficulty}){set_badge}")
        chosen_inst = _sanitize_text(f"{sub_inst}  [{sub_label}]")
    else:
        base_title, base_inst, base_kind = TOPICS.get(
            topic,
            ("1. Counting & Cardinality", "Count objects and write how many are in each box.", "count_box"),
        )
        clean_topic_name = base_title.split(". ", 1)[-1] if ". " in base_title else base_title
        if single_topic_mode:
            sub_choices = _subformats_for_single_topic(
                topic,
                base_kind,
                grade_tag,
                cfg.difficulty,
                custom_topic=cfg.custom_topic,
                variant_index=variant_index,
                variant_offset=eff_offset,
            )
            kind, sub_label, sub_inst = sub_choices[rot_variant % len(sub_choices)]
            chosen_title = _sanitize_text(f"{clean_topic_name} — {sub_label} ({grade_tag}){set_badge}")
            chosen_inst = _sanitize_text(f"{sub_inst}  •  {cfg.difficulty}")
        else:
            kind = base_kind
            chosen_title = _sanitize_text(f"{clean_topic_name} ({grade_tag}){set_badge}")
            chosen_inst = _sanitize_text(f"{base_inst}  •  {cfg.difficulty}")

    page = PageData(
        page_num=page_num,
        topic=topic,
        format_kind=kind,
        title=chosen_title,
        instruction=chosen_inst,
        layout_id=layout_id,
        accent_hex=accent,
        tint_hex=tint,
        badge_src=badge,
    )

    if kind == "seq_5_fill2":
        rows = _row_count_for_grade_and_diff(cfg, grade_tag, default_even=5, default_odd=5, variant_index=rot_variant, rng=rng)
        srcs = pick_unique_sources(rows, rng, pool)
        for i in range(rows):
            item = _build_seq5_item(i + 1, srcs[i], low, high, grade_tag, cfg.difficulty, rng, used_sigs=local_seen)
            all_seen.add(_item_signature(item))
            page.items.append(item)

    elif kind in ("count_box", "prek_spot_count", "g1_tenframe_count"):
        if grade_tag == "Pre-K":
            grid_shapes = [(1, 2), (2, 2)] if cfg.difficulty == "Easy" else [(2, 2), (1, 3)]
        elif cfg.difficulty == "Easy":
            grid_shapes = [(2, 2), (1, 3)]
        elif cfg.difficulty == "Challenge" or grade_tag in ("Grade 2", "Grade 3"):
            grid_shapes = [(2, 3), (3, 3)]
        else:
            grid_shapes = [(2, 2), (2, 3)]
        rows, cols = grid_shapes[(layout_id + rot_variant) % len(grid_shapes)]
        n = rows * cols
        srcs = pick_unique_sources(n, rng, pool)
        page.extra = {"rows": rows, "cols": cols, "box_flip": bool((layout_id + rot_variant) % 2)}

        used_counts: set[int] = set()
        for i in range(n):
            cnt = rng.randint(low, high)
            for _ in range(100):
                cand_cnt = rng.randint(low, high)
                cand_item = {"idx": i + 1, "kind": kind, "src": srcs[i], "count": cand_cnt, "answer": str(cand_cnt)}
                if cand_cnt not in used_counts and not _is_dup(_item_signature(cand_item)):
                    cnt = cand_cnt
                    break
            used_counts.add(cnt)
            item = {"idx": i + 1, "kind": kind, "src": srcs[i], "count": cnt, "answer": str(cnt)}
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind == "compare_sym":
        rows = _row_count_for_grade_and_diff(cfg, grade_tag, default_even=4, default_odd=4, variant_index=rot_variant, rng=rng)
        srcs = pick_unique_sources(rows * 2, rng, pool)
        for i in range(rows):
            ln, rn = rng.randint(low, high), rng.randint(low, high)
            for _ in range(100):
                a_t = rng.randint(low, high)
                b_t = a_t if ((i + rot_variant) % 3 == 0) else rng.randint(low, high)
                sym_t = _cmp_symbol(a_t, b_t)
                cand = {
                    "idx": i + 1,
                    "kind": "compare_sym",
                    "left_src": srcs[2 * i],
                    "right_src": srcs[2 * i + 1],
                    "left_n": a_t,
                    "right_n": b_t,
                    "answer": sym_t,
                }
                if not _is_dup(_item_signature(cand)):
                    ln, rn = a_t, b_t
                    break
            sym = _cmp_symbol(ln, rn)
            item = {
                "idx": i + 1,
                "kind": "compare_sym",
                "left_src": srcs[2 * i],
                "right_src": srcs[2 * i + 1],
                "left_n": ln,
                "right_n": rn,
                "answer": sym,
            }
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind == "match_num":
        rows = _row_count_for_grade_and_diff(cfg, grade_tag, default_even=4, default_odd=4, variant_index=rot_variant, rng=rng)
        srcs = pick_unique_sources(rows, rng, pool)
        pool_nums = list(range(low, max(high, low + rows - 1) + 1))
        true_nums = rng.sample(pool_nums, min(rows, len(pool_nums)))
        while len(true_nums) < rows:
            true_nums.append(rng.randint(low, high))
        right_nums = list(true_nums)
        while len(right_nums) > 1 and right_nums == true_nums:
            rng.shuffle(right_nums)
        page.extra = {"right_nums": right_nums}
        for i in range(rows):
            item = {
                "idx": i + 1,
                "kind": "match_num",
                "src": srcs[i],
                "count": true_nums[i],
                "answer": str(true_nums[i]),
            }
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind in ("pick_max", "pick_min", "prek_more_less"):
        rows = _row_count_for_grade_and_diff(cfg, grade_tag, default_even=3 if grade_tag == "Pre-K" else 4, default_odd=3 if grade_tag == "Pre-K" else 4, variant_index=rot_variant, rng=rng)
        srcs = pick_unique_sources(rows * 2, rng, pool)
        ask_max = (kind == "pick_max") or (kind == "prek_more_less" and (rot_variant + page_num) % 2 == 0)
        for i in range(rows):
            a, b = low, min(high, low + 1)
            for _ in range(100):
                if (high - low + 1) >= 2:
                    t_pair = rng.sample(range(low, high + 1), 2)
                else:
                    t_pair = [low, low]
                ans_t = str(max(t_pair[0], t_pair[1]) if ask_max else min(t_pair[0], t_pair[1]))
                cand = {
                    "idx": i + 1,
                    "kind": kind,
                    "ask_max": ask_max,
                    "left_src": srcs[2 * i],
                    "right_src": srcs[2 * i + 1],
                    "left_n": t_pair[0],
                    "right_n": t_pair[1],
                    "answer": ans_t,
                }
                if not _is_dup(_item_signature(cand)):
                    a, b = t_pair[0], t_pair[1]
                    break
            ans = max(a, b) if ask_max else min(a, b)
            item = {
                "idx": i + 1,
                "kind": kind,
                "ask_max": ask_max,
                "left_src": srcs[2 * i],
                "right_src": srcs[2 * i + 1],
                "left_n": a,
                "right_n": b,
                "answer": str(ans),
            }
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind in ("prek_plus_one", "prek_minus_one"):
        rows = 3 if cfg.difficulty == "Easy" else 4
        srcs = pick_unique_sources(rows, rng, pool)
        for i in range(rows):
            item: dict = {}
            for _ in range(100):
                if kind == "prek_plus_one":
                    base_n = rng.randint(1, max(1, high - 1))
                    item = {
                        "idx": i + 1,
                        "kind": kind,
                        "src": srcs[i],
                        "op_sym": "+",
                        "left_n": base_n,
                        "right_n": 1,
                        "answer": str(base_n + 1),
                    }
                else:
                    base_n = rng.randint(2, max(2, high))
                    item = {
                        "idx": i + 1,
                        "kind": kind,
                        "src": srcs[i],
                        "op_sym": "-",
                        "left_n": base_n,
                        "right_n": 1,
                        "answer": str(base_n - 1),
                    }
                if not _is_dup(_item_signature(item)):
                    break
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind == "prek_neighbor_1_5":
        rows = 4
        srcs = pick_unique_sources(rows, rng, pool)
        for i in range(rows):
            item: dict = {}
            for _ in range(100):
                st_n = rng.randint(1, max(1, high - 2))
                vals3 = [st_n, st_n + 1, st_n + 2]
                blank_pos = rng.choice([0, 1, 2])
                item = {
                    "idx": i + 1,
                    "kind": kind,
                    "src": srcs[i],
                    "seq_vals": vals3,
                    "blank_idx": blank_pos,
                    "answer": str(vals3[blank_pos]),
                }
                if not _is_dup(_item_signature(item)):
                    break
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind == "prek_ab_copy":
        rows = 4
        srcs = pick_unique_sources(rows * 2, rng, pool)
        for i in range(rows):
            a, b = srcs[2 * i], srcs[2 * i + 1]
            correct = a if (i + rot_variant) % 2 == 0 else b
            choices = [a, b] if (i + rot_variant) % 2 == 0 else [b, a]
            c_idx = choices.index(correct)
            item = {
                "idx": i + 1,
                "kind": "prek_ab_copy",
                "seq": [a, b, a, b],
                "choices": choices,
                "correct_idx": c_idx,
                "answer": f"{['A', 'B'][c_idx]} ({_clean_label(correct[0])[:8]})",
            }
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind in ("add_row", "sub_row", "double_add"):
        max_sum = _max_sum_for_grade_and_diff(cfg, grade_tag)
        num_q = 6 if cfg.difficulty == "Easy" else (10 if cfg.difficulty == "Medium" else 12)
        srcs = pick_unique_sources(num_q, rng, pool)

        for i in range(num_q):
            item: dict = {}
            for _ in range(120):
                if kind == "sub_row":
                    total = rng.randint(max(3, low + 1), max(4, max_sum))
                    take = rng.randint(1, max(1, total - 1))
                    item = {
                        "idx": i + 1,
                        "kind": kind,
                        "src": srcs[i],
                        "op_sym": "-",
                        "left_n": total,
                        "right_n": take,
                        "answer": str(total - take),
                    }
                elif kind == "double_add":
                    half_cap = max(2, max_sum // 2)
                    a = rng.randint(1, half_cap)
                    item = {
                        "idx": i + 1,
                        "kind": kind,
                        "src": srcs[i],
                        "op_sym": "+",
                        "left_n": a,
                        "right_n": a,
                        "answer": str(a * 2),
                    }
                else:
                    sum_v = rng.randint(max(2, low + 1), max(3, max_sum))
                    a = rng.randint(1, max(1, sum_v - 1))
                    b = sum_v - a
                    item = {
                        "idx": i + 1,
                        "kind": kind,
                        "src": srcs[i],
                        "op_sym": "+",
                        "left_n": a,
                        "right_n": b,
                        "answer": str(sum_v),
                    }
                if not _is_dup(_item_signature(item)):
                    break
            _mark_seen(_item_signature(item))
            page.items.append(item)

    elif kind == "pattern_abc":
        rows = _row_count_for_grade_and_diff(cfg, grade_tag, default_even=4, default_odd=4, variant_index=rot_variant, rng=rng)
        srcs = pick_unique_sources(rows * 3, rng, pool)
        labels = ["A", "B", "C"]
        for i in range(rows):
            a, b, c_dist = srcs[3 * i], srcs[3 * i + 1], srcs[3 * i + 2]
            if (i + rot_variant) % 2 == 0:
                seq, correct = [a, b, a, b], a
            else:
                seq, correct = [a, a, b, b], b
            choices = [a, b, c_dist]
            rng.shuffle(choices)
            c_idx = choices.index(correct)
            item = {
                "idx": i + 1,
                "kind": "pattern_abc",
                "seq": seq,
                "choices": choices,
                "correct_idx": c_idx,
                "answer": f"{labels[c_idx]} ({_clean_label(correct[0])[:8]})",
            }
            _mark_seen(_item_signature(item))
            page.items.append(item)

    else:
        rows = 6 if cfg.difficulty == "Easy" else (10 if cfg.difficulty == "Medium" else 12)
        srcs = pick_unique_sources(rows, rng, pool)
        for i in range(rows):
            item = _build_expr_item(
                kind,
                i + 1,
                srcs[i],
                low,
                high,
                grade_tag,
                cfg.difficulty,
                rng,
                used_sigs=local_seen,
            )
            all_seen.add(_item_signature(item))
            page.items.append(item)

    return page


def _regenerate_single_item_distinct(
    item: dict,
    kind: str,
    idx: int,
    cfg: WorksheetConfig,
    pool: list[Path],
    rng: random.Random,
    forbidden_sigs: set[str],
) -> dict:
    grade_tag = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])["grade_tag"]
    low, high = _number_range(cfg, grade_tag)
    new_item = copy.deepcopy(item)

    if kind == "seq_5_fill2":
        src = new_item.get("src") or pick_unique_sources(1, rng, pool)[0]
        return _build_seq5_item(idx, src, low, high, grade_tag, cfg.difficulty, rng, used_sigs=forbidden_sigs)

    if kind in ("add_row", "sub_row", "double_add", "prek_plus_one", "prek_minus_one"):
        op_s = new_item.get("op_sym", "-" if kind in ("sub_row", "prek_minus_one") else "+")
        for _ in range(120):
            if kind == "prek_plus_one":
                base_n = rng.randint(1, max(1, high - 1))
                new_item["left_n"] = base_n
                new_item["right_n"] = 1
                new_item["answer"] = str(base_n + 1)
            elif kind == "prek_minus_one":
                base_n = rng.randint(2, max(2, high))
                new_item["left_n"] = base_n
                new_item["right_n"] = 1
                new_item["answer"] = str(base_n - 1)
            elif op_s == "-":
                hi_n = rng.randint(max(3, low + 1), max(4, high))
                lo_n = rng.randint(1, max(1, hi_n - 1))
                new_item["left_n"] = hi_n
                new_item["right_n"] = lo_n
                new_item["answer"] = str(hi_n - lo_n)
            elif kind == "double_add":
                half_cap = max(2, high // 2)
                a_new = rng.randint(1, half_cap)
                new_item["left_n"] = a_new
                new_item["right_n"] = a_new
                new_item["answer"] = str(a_new * 2)
            else:
                sum_n = rng.randint(max(2, low + 1), max(3, high))
                a_new = rng.randint(1, max(1, sum_n - 1))
                b_new = sum_n - a_new
                new_item["left_n"] = a_new
                new_item["right_n"] = b_new
                new_item["answer"] = str(sum_n)
            if _item_signature(new_item) not in forbidden_sigs:
                return new_item
        return new_item

    if kind in ("compare_sym", "pick_max", "pick_min", "prek_more_less"):
        for _ in range(120):
            a_new = rng.randint(low, high)
            b_new = rng.randint(low, high)
            if kind != "compare_sym" and a_new == b_new and (high - low) >= 1:
                b_new = a_new + 1 if a_new < high else max(low, a_new - 1)
            new_item["left_n"] = a_new
            new_item["right_n"] = b_new
            if kind == "compare_sym":
                new_item["answer"] = _cmp_symbol(a_new, b_new)
            elif kind in ("pick_max", "prek_more_less"):
                ask_max = new_item.get("ask_max", kind == "pick_max")
                new_item["answer"] = str(max(a_new, b_new) if ask_max else min(a_new, b_new))
            else:
                new_item["answer"] = str(min(a_new, b_new))
            if _item_signature(new_item) not in forbidden_sigs:
                return new_item
        return new_item

    if kind in ("count_box", "match_num", "prek_spot_count", "g1_tenframe_count"):
        for _ in range(120):
            c_new = rng.randint(low, high)
            new_item["count"] = c_new
            new_item["answer"] = str(c_new)
            if _item_signature(new_item) not in forbidden_sigs:
                return new_item
        return new_item

    src = new_item.get("src") or pick_unique_sources(1, rng, pool)[0]
    return _build_expr_item(kind, idx, src, low, high, grade_tag, cfg.difficulty, rng, used_sigs=forbidden_sigs)


def deduplicate_packet_items(
    pages: list[PageData],
    cfg: WorksheetConfig,
    categories_map: dict[str, list[Path]],
    rng: random.Random | None = None,
) -> list[PageData]:
    eff_offset = int(getattr(cfg, "variant_offset", 0) or 0)
    work_rng = rng if rng is not None else random.Random(cfg.seed + 777 + eff_offset * 1009)
    pool = get_pool_for_categories(categories_map, cfg.selected_categories)
    packet_seen: set[str] = set()

    for p in pages:
        p.title = _sanitize_text(p.title)
        p.instruction = _sanitize_text(p.instruction)
        page_seen: set[str] = set()
        for idx, item in enumerate(p.items):
            if p.format_kind == "compare_sym":
                ln = int(item.get("left_n", 1))
                rn = int(item.get("right_n", 1))
                item["answer"] = _cmp_symbol(ln, rn)
            sig = _item_signature(item)
            if sig in page_seen or sig in packet_seen:
                kind = item.get("kind", p.format_kind)
                forbidden = page_seen | packet_seen
                fresh = _regenerate_single_item_distinct(item, kind, idx + 1, cfg, pool, work_rng, forbidden)
                p.items[idx] = fresh
                sig = _item_signature(fresh)
            page_seen.add(sig)
            packet_seen.add(sig)

        if p.format_kind == "match_num" and p.items:
            r_nums = [it.get("count", 1) for it in p.items]
            orig = list(r_nums)
            while len(r_nums) > 1 and r_nums == orig:
                work_rng.shuffle(r_nums)
            if not isinstance(p.extra, dict):
                p.extra = {}
            p.extra["right_nums"] = r_nums

    return pages


def generate_packet_data(
    cfg: WorksheetConfig,
    categories_map: dict[str, list[Path]],
    variant_offset: int | None = None,
) -> list[PageData]:
    eff_offset = int(variant_offset if variant_offset is not None else getattr(cfg, "variant_offset", 0) or 0)
    rng = random.Random(int(cfg.seed) + eff_offset * 100003)
    pool = get_pool_for_categories(categories_map, cfg.selected_categories)
    grade_map = get_topics_for_grade(cfg.grade_level)
    valid_grade_keys = list(grade_map.keys())

    if cfg.topic_choice == "CUSTOM_TOPIC" and cfg.custom_topic.strip():
        active_topics = ["CUSTOM_TOPIC"]
    else:
        active_topics = [t for t in cfg.selected_topics if t in grade_map] or valid_grade_keys

    total_pages = max(1, min(100, int(cfg.total_pages)))
    single_topic_mode = len(active_topics) == 1

    topic_seq: list[tuple[str, int]] = []
    topic_counts: dict[str, int] = {}

    if single_topic_mode:
        only_t = active_topics[0]
        for idx in range(total_pages):
            topic_seq.append((only_t, idx + eff_offset))
    elif cfg.topic_order_mode == "Grouped by Topic":
        per_topic = max(1, total_pages // len(active_topics))
        for t in active_topics:
            for v_i in range(per_topic):
                topic_seq.append((t, v_i + eff_offset))
        while len(topic_seq) < total_pages:
            t_next = rng.choice(active_topics)
            v_next = topic_counts.get(t_next, 0) + eff_offset
            topic_seq.append((t_next, v_next))
            topic_counts[t_next] = topic_counts.get(t_next, 0) + 1
        topic_seq = topic_seq[:total_pages]
        if eff_offset and len(topic_seq) > 1:
            rot_p = eff_offset % len(topic_seq)
            topic_seq = topic_seq[rot_p:] + topic_seq[:rot_p]
    else:
        for idx in range(total_pages):
            t_pick = active_topics[(idx + eff_offset) % len(active_topics)]
            v_pick = topic_counts.get(t_pick, 0) + eff_offset
            topic_seq.append((t_pick, v_pick))
            topic_counts[t_pick] = topic_counts.get(t_pick, 0) + 1
        rng.shuffle(topic_seq)

    global_seen: set[str] = set()
    pages: list[PageData] = []
    for p_idx in range(total_pages):
        page_rng = random.Random(int(cfg.seed) + (p_idx + 1) * 7919 + eff_offset * 104729)
        page_obj = generate_single_page_data(
            p_idx + 1,
            topic_seq[p_idx][0],
            cfg,
            pool,
            page_rng,
            variant_index=topic_seq[p_idx][1],
            single_topic_mode=single_topic_mode,
            page_seen=set(),
            global_seen=global_seen,
            variant_offset=eff_offset,
        )
        pages.append(page_obj)
    return deduplicate_packet_items(pages, cfg, categories_map, rng=rng)


def rebind_page_to_categories(
    page: PageData,
    categories_map: dict[str, list[Path]],
    selected_categories: list[str],
    seed_salt: int = 0,
) -> PageData:
    updated = copy.deepcopy(page)
    pool = get_pool_for_categories(categories_map, selected_categories)
    rng = random.Random(updated.page_num * 97 + seed_salt)
    updated.badge_src = pick_unique_sources(1, rng, pool)[0]
    kind = updated.format_kind

    if kind in ("count_box", "match_num", "seq_5_fill2", "prek_spot_count", "g1_tenframe_count", "prek_plus_one", "prek_minus_one", "prek_neighbor_1_5"):
        srcs = pick_unique_sources(len(updated.items), rng, pool)
        for idx, it in enumerate(updated.items):
            it["src"] = srcs[idx]
    elif kind == "sub_row":
        srcs = pick_unique_sources(len(updated.items), rng, pool)
        for idx, it in enumerate(updated.items):
            it["left_src"] = srcs[idx]
            it["right_src"] = srcs[idx]
    elif kind in ("compare_sym", "pick_max", "pick_min", "prek_more_less", "add_row", "double_add"):
        srcs = pick_unique_sources(len(updated.items) * 2, rng, pool)
        for idx, it in enumerate(updated.items):
            it["left_src"] = srcs[2 * idx]
            it["right_src"] = srcs[2 * idx + 1]
    elif kind == "prek_ab_copy":
        srcs = pick_unique_sources(len(updated.items) * 2, rng, pool)
        for idx, it in enumerate(updated.items):
            a, b = srcs[2 * idx], srcs[2 * idx + 1]
            correct = a if idx % 2 == 0 else b
            choices = [a, b] if idx % 2 == 0 else [b, a]
            c_idx = choices.index(correct)
            it["seq"] = [a, b, a, b]
            it["choices"] = choices
            it["correct_idx"] = c_idx
            it["answer"] = f"{['A', 'B'][c_idx]} ({_clean_label(correct[0])[:8]})"
    elif kind == "pattern_abc":
        srcs = pick_unique_sources(len(updated.items) * 3, rng, pool)
        labels = ["A", "B", "C"]
        for idx, it in enumerate(updated.items):
            a, b, c_dist = srcs[3 * idx], srcs[3 * idx + 1], srcs[3 * idx + 2]
            if idx % 2 == 0:
                seq, correct = [a, b, a, b], a
            else:
                seq, correct = [a, a, b, b], b
            choices = [a, b, c_dist]
            rng.shuffle(choices)
            c_idx = choices.index(correct)
            it["seq"] = seq
            it["choices"] = choices
            it["correct_idx"] = c_idx
            it["answer"] = f"{labels[c_idx]} ({_clean_label(correct[0])[:8]})"
    else:
        srcs = pick_unique_sources(len(updated.items), rng, pool)
        for idx, it in enumerate(updated.items):
            it["src"] = srcs[idx]

    return updated


def apply_real_patch_to_pages(
    pages: list[PageData],
    page_num: int,
    item_num: int,
    action_type: str,
    custom_text: str,
    num_a: int | None,
    num_b: int | None,
    cfg: WorksheetConfig,
    categories_map: dict[str, list[Path]],
) -> tuple[list[PageData], str]:
    updated = copy.deepcopy(pages)
    if page_num < 1 or page_num > len(updated):
        return updated, f"ไม่พบหน้าที่ {page_num}"

    target_page = updated[page_num - 1]
    pool = get_pool_for_categories(categories_map, cfg.selected_categories)
    rng = random.Random(random.randint(10000, 99999999))

    if action_type == "เปลี่ยนหัวข้อหน้านี้ (Title)":
        if custom_text.strip():
            target_page.title = _sanitize_text(custom_text.strip())
            return updated, f"แก้สำเร็จแล้ว — เปลี่ยนหัวข้อหน้า {page_num} เป็น '{target_page.title}' เรียบร้อยแล้ว"

    if action_type == "เปลี่ยนคำสั่งหน้านี้ (Instruction)":
        if custom_text.strip():
            target_page.instruction = _sanitize_text(custom_text.strip())
            return updated, f"แก้สำเร็จแล้ว — เปลี่ยนคำสั่งหน้า {page_num} เรียบร้อยแล้ว"

    if action_type == "สุ่มหน้านี้ใหม่ทั้งหมด (Regenerate Page)":
        packet_other_sigs = {
            _item_signature(o_it)
            for p_i, p_obj in enumerate(updated)
            if p_i != (page_num - 1)
            for o_it in p_obj.items
        }
        new_p = generate_single_page_data(
            page_num,
            target_page.topic,
            cfg,
            pool,
            rng,
            variant_index=rng.randint(1, 500),
            single_topic_mode=(len(updated) > 1 and all(x.topic == target_page.topic for x in updated)),
            page_seen=set(),
            global_seen=packet_other_sigs,
        )
        updated[page_num - 1] = new_p
        return updated, f"แก้สำเร็จแล้ว — สร้างโจทย์ใหม่หน้า {page_num} เรียบร้อยแล้ว"

    if item_num < 1 or item_num > len(target_page.items):
        return updated, f"หน้า {page_num} มีทั้งหมด {len(target_page.items)} ข้อ กรุณาระบุข้อ 1-{len(target_page.items)}"

    item = target_page.items[item_num - 1]
    kind = item.get("kind", target_page.format_kind)

    if "แก้โจทย์ซ้ำ" in action_type or "Duplicate" in action_type:
        seen_now: set[str] = set()
        replaced_count = 0
        for i_idx, it_obj in enumerate(target_page.items):
            sig_now = _item_signature(it_obj)
            if sig_now in seen_now:
                other_sigs = {
                    _item_signature(o_it)
                    for j_idx, o_it in enumerate(target_page.items)
                    if j_idx != i_idx
                }
                k_now = it_obj.get("kind", target_page.format_kind)
                fresh_dup = _regenerate_single_item_distinct(
                    it_obj, k_now, i_idx + 1, cfg, pool, rng, forbidden_sigs=other_sigs
                )
                target_page.items[i_idx] = fresh_dup
                seen_now.add(_item_signature(fresh_dup))
                replaced_count += 1
            else:
                seen_now.add(sig_now)

        if replaced_count == 0:
            page_other_sigs: set[str] = {
                _item_signature(o_it)
                for j_idx, o_it in enumerate(target_page.items)
                if j_idx != (item_num - 1)
            }
            fresh_item = _regenerate_single_item_distinct(
                item,
                kind,
                item_num,
                cfg,
                pool,
                rng,
                forbidden_sigs=page_other_sigs,
            )
            target_page.items[item_num - 1] = fresh_item
            replaced_count = 1

        if kind == "match_num":
            r_nums = [it.get("count", 1) for it in target_page.items]
            orig = list(r_nums)
            while len(r_nums) > 1 and r_nums == orig:
                rng.shuffle(r_nums)
            if not isinstance(target_page.extra, dict):
                target_page.extra = {}
            target_page.extra["right_nums"] = r_nums

        return updated, f"แก้สำเร็จแล้ว — ตรวจสอบและอัปเดตโจทย์หน้า {page_num} ({replaced_count} ข้อ) ไม่ให้ซ้ำในหน้าเดียวกันเรียบร้อยแล้ว"

    if action_type == "สุ่มรูปภาพข้อนี้ใหม่ (Change Picture)":
        new_srcs = pick_unique_sources(3, rng, pool)
        if kind == "sub_row":
            item["left_src"] = new_srcs[0]
            item["right_src"] = new_srcs[0]
        else:
            if "src" in item:
                item["src"] = new_srcs[0]
            if "left_src" in item:
                item["left_src"] = new_srcs[0]
            if "right_src" in item:
                item["right_src"] = new_srcs[1]
        if kind in ("pattern_abc", "prek_ab_copy"):
            a, b, c_dist = new_srcs[0], new_srcs[1], new_srcs[2]
            item["seq"] = [a, b, a, b]
            choices = [a, b] if kind == "prek_ab_copy" else [a, b, c_dist]
            rng.shuffle(choices)
            c_idx = choices.index(a)
            item["choices"] = choices
            item["correct_idx"] = c_idx
            labels = ["A", "B"] if kind == "prek_ab_copy" else ["A", "B", "C"]
            item["answer"] = f"{labels[c_idx]} ({_clean_label(a[0])[:8]})"
        return updated, f"แก้สำเร็จแล้ว — เปลี่ยนรูปภาพหน้า {page_num} ข้อ {item_num} เรียบร้อยแล้ว"

    a_val = max(1, min(100, int(num_a or 1)))
    b_val = max(1, min(100, int(num_b or 1)))

    if kind in ("count_box", "match_num", "prek_spot_count", "g1_tenframe_count"):
        item["count"] = a_val
        item["answer"] = str(a_val)
        if kind == "match_num":
            if not isinstance(target_page.extra, dict):
                target_page.extra = {}
            target_page.extra["right_nums"] = [it.get("count", 1) for it in target_page.items]
            rng.shuffle(target_page.extra["right_nums"])
        return updated, f"แก้สำเร็จแล้ว — แก้จำนวนหน้า {page_num} ข้อ {item_num} เป็น {a_val} แล้ว"

    if kind == "compare_sym":
        item["left_n"] = a_val
        item["right_n"] = b_val
        item["answer"] = _cmp_symbol(a_val, b_val)
        return updated, f"แก้สำเร็จแล้ว — แก้ข้อเปรียบเทียบหน้า {page_num} ข้อ {item_num} เป็น {a_val} กับ {b_val} ({item['answer']}) แล้ว"

    if kind in ("pick_max", "pick_min", "prek_more_less"):
        if a_val == b_val:
            b_val = a_val + 1 if a_val < 100 else a_val - 1
        item["left_n"] = a_val
        item["right_n"] = b_val
        ask_max = item.get("ask_max", target_page.extra.get("ask_max", kind == "pick_max"))
        item["answer"] = str(max(a_val, b_val) if ask_max else min(a_val, b_val))
        return updated, f"แก้สำเร็จแล้ว — แก้หน้า {page_num} ข้อ {item_num} เป็น {a_val} กับ {b_val} (คำตอบ {item['answer']}) แล้ว"

    if kind in ("add_row", "sub_row", "double_add", "prek_plus_one", "prek_minus_one"):
        op_s = item.get("op_sym", "-" if kind in ("sub_row", "prek_minus_one") else "+")
        if op_s == "-":
            if a_val <= b_val:
                a_val = b_val + 1
            item["left_n"] = a_val
            item["right_n"] = b_val
            item["answer"] = str(a_val - b_val)
            return updated, f"แก้สำเร็จแล้ว — แก้โจทย์ลบหน้า {page_num} ข้อ {item_num} เป็น {a_val} - {b_val} = {a_val - b_val} แล้ว"
        item["left_n"] = a_val
        item["right_n"] = b_val
        item["answer"] = str(a_val + b_val)
        return updated, f"แก้สำเร็จแล้ว — แก้โจทย์บวกหน้า {page_num} ข้อ {item_num} เป็น {a_val} + {b_val} = {a_val + b_val} แล้ว"

    item["answer"] = str(a_val)
    return updated, f"แก้สำเร็จแล้ว — อัปเดตหน้า {page_num} ข้อ {item_num} เรียบร้อยแล้ว"


def _get_cached_reader(path_str: str):
    if path_str in _READER_CACHE:
        return _READER_CACHE[path_str]
    p = Path(path_str)
    if not p.exists():
        _READER_CACHE[path_str] = None
        return None
    try:
        reader = ImageReader(str(p))
        iw, ih = reader.getSize()
        if iw <= 0 or ih <= 0:
            _READER_CACHE[path_str] = None
            return None
        entry = (reader, (float(iw), float(ih)))
        _READER_CACHE[path_str] = entry
        return entry
    except Exception:
        _READER_CACHE[path_str] = None
        return None


def draw_fallback_animal(c: canvas.Canvas, x: float, y: float, w: float, h: float):
    c.saveState()
    c.setStrokeColor(colors.HexColor("#1E293B"))
    c.setFillColor(colors.HexColor("#E0F2FE"))
    c.setLineWidth(1.3)
    cx, cy = x + w / 2.0, y + h / 2.0
    r = min(w, h) * 0.38
    c.circle(cx, cy, r * 0.85, stroke=1, fill=1)
    c.circle(cx - r * 0.62, cy + r * 0.62, r * 0.26, stroke=1, fill=1)
    c.circle(cx + r * 0.62, cy + r * 0.62, r * 0.26, stroke=1, fill=1)
    c.restoreState()


def draw_animal_image(
    c: canvas.Canvas,
    src: tuple[str, str | None],
    x: float,
    y: float,
    w: float,
    h: float,
    max_dim: float | None = None,
):
    if w <= 3 or h <= 3:
        return
    eff_w = min(w, max_dim) if max_dim is not None else w
    eff_h = min(h, max_dim) if max_dim is not None else h
    ox = x + (w - eff_w) / 2.0
    oy = y + (h - eff_h) / 2.0

    _, path_str = src
    if not path_str:
        draw_fallback_animal(c, ox, oy, eff_w, eff_h)
        return
    cached = _get_cached_reader(path_str)
    if cached is None:
        draw_fallback_animal(c, ox, oy, eff_w, eff_h)
        return
    reader, (iw, ih) = cached
    pad_x = max(0.8, eff_w * 0.035)
    pad_y = max(0.8, eff_h * 0.035)
    avail_w = max(2.0, eff_w - 2 * pad_x)
    avail_h = max(2.0, eff_h - 2 * pad_y)
    scale = min(avail_w / iw, avail_h / ih)
    dw = max(2.0, iw * scale)
    dh = max(2.0, ih * scale)
    dx = ox + (eff_w - dw) / 2.0
    dy = oy + (eff_h - dh) / 2.0

    c.saveState()
    clip = c.beginPath()
    clip.rect(x, y, w, h)
    c.clipPath(clip, stroke=0)
    c.drawImage(
        reader,
        dx,
        dy,
        width=dw,
        height=dh,
        mask="auto",
        preserveAspectRatio=True,
    )
    c.restoreState()


def _cluster_grid_dims(count: int, w: float, h: float) -> tuple[int, int]:
    if count <= 1:
        return (1, 1)
    if count == 2:
        return (1, 2) if w >= h * 1.1 else (2, 1)
    if count <= 4:
        return (2, 2)
    if count <= 6:
        return (2, 3) if w >= h * 0.95 else (3, 2)
    if count <= 9:
        return (3, 3)
    if count <= 12:
        return (3, 4) if w >= h * 0.95 else (4, 3)
    if count <= 15:
        return (3, 5) if w >= h * 1.1 else (5, 3)
    if count <= 20:
        return (4, 5) if w >= h * 0.9 else (5, 4)
    return (5, 6)


def draw_animal_cluster(
    c: canvas.Canvas,
    src: tuple[str, str | None],
    x: float,
    y: float,
    w: float,
    h: float,
    count: int,
    jitter_seed: int = 0,
):
    if count <= 0 or w <= 4 or h <= 4:
        return

    c.saveState()
    clip_path = c.beginPath()
    clip_path.rect(x, y, w, h)
    c.clipPath(clip_path, stroke=0)

    rows, cols = _cluster_grid_dims(count, w, h)
    rows = max(rows, math.ceil(count / cols))

    gap_x = min(3.5, max(0.8, w * 0.015))
    gap_y = min(3.5, max(0.8, h * 0.02))
    slot_w = max(2.0, (w - gap_x * (cols - 1)) / cols)
    slot_h = max(2.0, (h - gap_y * (rows - 1)) / rows)
    max_single_dim = min(slot_w, slot_h, 96.0 if count <= 2 else (82.0 if count <= 5 else 70.0))

    for idx in range(count):
        r, col = divmod(idx, cols)
        items_in_row = min(cols, count - r * cols)
        row_w = items_in_row * slot_w + max(0, items_in_row - 1) * gap_x
        row_x = x + (w - row_w) / 2.0
        ix = row_x + col * (slot_w + gap_x)
        iy = y + h - (r + 1) * slot_h - r * gap_y
        draw_animal_image(c, src, ix, iy, slot_w, slot_h, max_dim=max_single_dim)

    _ = jitter_seed
    c.restoreState()


def draw_answer_box(
    c: canvas.Canvas,
    bx: float,
    by: float,
    bw: float,
    bh: float,
    accent: colors.Color,
    hint: str = "",
    overlay_answer: str | None = None,
    font_size_override: float | None = None,
    font_name: str = "Helvetica-Bold",
):
    c.saveState()
    is_ans = overlay_answer is not None
    c.setStrokeColor(colors.HexColor("#DC2626") if is_ans else accent)
    c.setFillColor(colors.HexColor("#FEF2F2") if is_ans else colors.white)
    c.setLineWidth(2.2 if is_ans else 1.6)
    if not is_ans:
        c.setDash([4, 2.5])
    c.roundRect(bx, by, bw, bh, radius=6, stroke=1, fill=1)
    c.setDash([])

    if hint and not is_ans:
        c.setFillColor(colors.HexColor("#475569"))
        c.setFont("Helvetica-Bold", 7.0)
        c.drawCentredString(bx + bw / 2.0, by + bh + 2.0, hint)

    if is_ans:
        c.setFillColor(colors.HexColor("#DC2626"))
        ans_text = str(overlay_answer)
        if font_size_override is not None:
            font_sz = font_size_override
        else:
            font_sz = 14.0 if len(ans_text) <= 2 else (10.5 if len(ans_text) <= 6 else 8.0)
        c.setFont(font_name, font_sz)
        c.drawCentredString(bx + bw / 2.0, by + bh / 2.0 - font_sz * 0.35, ans_text)
    c.restoreState()


def _resolve_frame_mode(page: PageData, frame_style: str) -> int:
    fixed = FRAME_OPTIONS.get(frame_style, -1)
    if fixed >= 0:
        return fixed
    return page.layout_id % len(FRAME_OPTIONS)


def draw_page_chrome(
    c: canvas.Canvas,
    font_name: str,
    page_w: float,
    page_h: float,
    page: PageData,
    total_pages: int,
    cfg: WorksheetConfig,
    is_answer_overlay: bool = False,
):
    accent = colors.HexColor("#DC2626") if is_answer_overlay else colors.HexColor(page.accent_hex)
    tint = colors.HexColor("#FEF2F2") if is_answer_overlay else colors.HexColor(page.tint_hex)
    margin_x = 0.34 * inch
    margin_top = 0.28 * inch
    margin_bottom = 0.38 * inch
    content_w = page_w - 2 * margin_x

    c.saveState()
    mode = _resolve_frame_mode(page, cfg.frame_style)
    c.setStrokeColor(accent)
    frame_bottom = 20.0
    frame_h = page_h - 32.0
    fx, fy, fw = 14.0, frame_bottom, page_w - 28.0

    if mode == 0:
        c.setLineWidth(2.0)
        c.roundRect(fx, fy, fw, frame_h, radius=12, stroke=1, fill=0)
    elif mode == 1:
        c.setLineWidth(1.6)
        c.rect(fx, fy, fw, frame_h, stroke=1, fill=0)
        c.setDash([5, 3])
        c.rect(fx + 4.5, fy + 4.5, fw - 9, frame_h - 9, stroke=1, fill=0)
    elif mode == 2:
        c.setLineWidth(2.2)
        c.roundRect(fx + 2, fy, fw - 4, frame_h, radius=16, stroke=1, fill=0)
    elif mode == 3:
        c.setFillColor(accent)
        c.rect(fx, page_h - 18, fw, 6, stroke=1, fill=1)
        c.rect(fx, fy, fw, 6, stroke=1, fill=1)
        c.setLineWidth(1.1)
        c.line(fx, fy + 6, fx, page_h - 18)
        c.line(fx + fw, fy + 6, fx + fw, page_h - 18)
    elif mode == 4:
        c.setLineWidth(2.0)
        c.roundRect(fx, fy, fw, frame_h, radius=10, stroke=1, fill=0)
        c.setFillColor(accent)
        for corner_x, corner_y in [
            (fx, fy + frame_h),
            (fx + fw, fy + frame_h),
            (fx, fy),
            (fx + fw, fy),
        ]:
            c.circle(corner_x, corner_y, 5.5, stroke=1, fill=1)
    elif mode == 5:
        c.setLineWidth(1.8)
        c.roundRect(fx, fy, fw, frame_h, radius=14, stroke=1, fill=0)
        c.setDash([2.5, 4.5])
        c.setLineWidth(2.4)
        c.roundRect(fx + 5, fy + 5, fw - 10, frame_h - 10, radius=11, stroke=1, fill=0)
    elif mode == 6:
        c.setLineWidth(1.5)
        c.rect(fx, fy, fw, frame_h, stroke=1, fill=0)
        c.setDash([7, 4])
        c.line(fx + 6, fy + 6, fx + fw - 6, fy + 6)
        c.line(fx + 6, fy + frame_h - 6, fx + fw - 6, fy + frame_h - 6)
        c.line(fx + 6, fy + 6, fx + 6, fy + frame_h - 6)
        c.line(fx + fw - 6, fy + 6, fx + fw - 6, fy + frame_h - 6)
    elif mode == 7:
        c.setLineWidth(1.8)
        c.roundRect(fx, fy, fw, frame_h, radius=8, stroke=1, fill=0)
        c.setFillColor(accent)
        step_x = 26.0
        cur = fx + 12.0
        while cur < fx + fw - 10.0:
            c.circle(cur, fy + frame_h - 3.0, 2.0, stroke=0, fill=1)
            c.circle(cur, fy + 3.0, 2.0, stroke=0, fill=1)
            cur += step_x
    else:
        c.setLineWidth(2.2)
        c.setDash([1.5, 5.0])
        c.roundRect(fx, fy, fw, frame_h, radius=14, stroke=1, fill=0)
        c.setDash([])
        c.setLineWidth(1.0)
        c.roundRect(fx + 4.0, fy + 4.0, fw - 8.0, frame_h - 8.0, radius=11, stroke=1, fill=0)
    c.restoreState()

    clean_title = _sanitize_text(page.title)
    clean_inst = _sanitize_text(page.instruction)

    header_h = 52.0
    hy = page_h - margin_top
    c.saveState()
    c.setStrokeColor(accent)
    c.setFillColor(tint)
    c.setLineWidth(1.2)
    c.roundRect(margin_x, hy - header_h, content_w, header_h, radius=8, stroke=1, fill=1)

    if is_answer_overlay:
        display_title = f"[ANSWER KEY — Page {page.page_num}] {clean_title}"
        title_font_sz = 12.0 if len(display_title) > 54 else 13.5
    else:
        display_title = clean_title
        title_font_sz = 13.5 if len(display_title) > 46 else 15.5

    c.setFillColor(accent)
    c.setFont(font_name, title_font_sz)
    c.drawCentredString(margin_x + content_w / 2.0, hy - 21, display_title)

    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica-Bold" if is_answer_overlay else "Helvetica", 9.0)
    sub_line = (
        f"Answer Key for Page {page.page_num} of {total_pages}  •  {cfg.grade_level}  •  {cfg.difficulty}"
        if is_answer_overlay
        else "Name: _____________________________     Date: ___________________"
    )
    c.drawCentredString(margin_x + content_w / 2.0, hy - header_h + 9, sub_line)
    c.restoreState()

    inst_h = 24.0
    iy = hy - header_h - 5.0
    c.saveState()
    c.setStrokeColor(accent)
    c.setFillColor(colors.white)
    c.setLineWidth(1.0)
    c.roundRect(margin_x, iy - inst_h, content_w, inst_h, radius=6, stroke=1, fill=1)
    draw_animal_image(c, page.badge_src, margin_x + 6, iy - inst_h + 2, inst_h - 4, inst_h - 4, max_dim=inst_h - 4)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(margin_x + inst_h + 4, iy - inst_h / 2.0 - 3.0, clean_inst)
    c.restoreState()

    c.saveState()
    c.setFillColor(colors.HexColor("#DC2626") if is_answer_overlay else colors.HexColor("#475569"))
    c.setFont("Helvetica-Bold" if is_answer_overlay else "Helvetica", 8.5)
    footer_str = (
        f"ANSWER KEY — Page {page.page_num} of {total_pages}  •  {cfg.grade_level}  •  {cfg.difficulty}"
        if is_answer_overlay
        else f"Page {page.page_num} of {total_pages}  •  {cfg.grade_level}  •  {cfg.difficulty}"
    )
    c.drawCentredString(page_w / 2.0, 9.0, footer_str)
    c.restoreState()

    body_top = iy - inst_h - 6.0
    body_h = body_top - margin_bottom
    return margin_x, body_top, content_w, body_h


def render_page_items(
    c: canvas.Canvas,
    x: float,
    top_y: float,
    w: float,
    h: float,
    page: PageData,
    is_answer_overlay: bool = False,
    font_name: str = "Helvetica-Bold",
):
    accent = colors.HexColor(page.accent_hex)
    tint = colors.HexColor(page.tint_hex)
    kind = page.format_kind

    if kind == "prek_neighbor_1_5":
        rows = max(1, len(page.items))
        gap = 8.0
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.4)
            c.roundRect(x, ry, w, rh, radius=10, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 12.0)
            c.drawString(x + 12, ry + rh - 18, f"{item['idx']}.")
            icon_sz = min(56.0, rh * 0.62)
            draw_animal_image(c, item.get("src") or page.badge_src, x + 30, ry + (rh - icon_sz) / 2.0, icon_sz, icon_sz, max_dim=icon_sz)
            vals3 = item.get("seq_vals", [1, 2, 3])
            blank_pos = int(item.get("blank_idx", 1))
            box_w, box_h = 64.0, min(44.0, rh * 0.56)
            step_w = 96.0
            start_x = x + (w - (3 * box_w + 2 * (step_w - box_w))) / 2.0 + 24.0
            mid_y = ry + rh / 2.0
            for pos in range(3):
                sx = start_x + pos * step_w
                if pos == blank_pos:
                    draw_answer_box(c, sx, mid_y - box_h / 2.0, box_w, box_h, accent, "", overlay_answer=str(vals3[pos]) if is_answer_overlay else None, font_size_override=18.0, font_name=font_name)
                else:
                    c.setFillColor(colors.HexColor("#0F172A"))
                    c.setFont(font_name, 22.0)
                    c.drawCentredString(sx + box_w / 2.0, mid_y - 7.0, str(vals3[pos]))
                if pos < 2:
                    c.setFillColor(accent)
                    c.setFont("Helvetica-Bold", 14.0)
                    c.drawCentredString(sx + box_w + (step_w - box_w) / 2.0, mid_y - 5.0, "->")
            c.restoreState()

    elif kind in ("prek_plus_one", "prek_minus_one"):
        rows = max(1, len(page.items))
        gap = 8.0
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.4)
            c.roundRect(x, ry, w, rh, radius=10, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 12.0)
            c.drawString(x + 12, ry + rh - 18, f"{item['idx']}.")
            ln = int(item.get("left_n", 1))
            op_s = item.get("op_sym", "+")
            cluster_w = w * 0.48
            draw_animal_cluster(c, item.get("src") or page.badge_src, x + 28, ry + 6, cluster_w, max(26.0, rh - 12), ln, jitter_seed=page.layout_id + idx)
            eq_x = x + 36 + cluster_w
            mid_y = ry + rh / 2.0
            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(font_name, 20.0)
            eq_txt = f"{ln} {op_s} 1 ="
            c.drawString(eq_x, mid_y - 6.0, eq_txt)
            eq_w = c.stringWidth(eq_txt, font_name, 20.0)
            draw_answer_box(c, eq_x + eq_w + 12.0, mid_y - 21.0, 62.0, 42.0, accent, "", overlay_answer=str(item.get("answer", "")) if is_answer_overlay else None, font_size_override=18.0, font_name=font_name)
            c.restoreState()

    elif kind == "prek_ab_copy":
        rows = max(1, len(page.items))
        gap = 7.0
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)
            panel_w = w * 0.28
            panel_x = x + w - panel_w - 8
            c.setFillColor(tint)
            c.roundRect(panel_x, ry + 6, panel_w, rh - 12, radius=7, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawCentredString(panel_x + panel_w / 2.0, ry + rh - 15, "Pick A or B:")
            seq = item.get("seq", [])
            seq_w = max(30.0, panel_x - 16 - (x + 10))
            slot_w = max(18.0, (seq_w - 8 * max(1, len(seq) - 1)) / max(1, len(seq)))
            for s_idx, src in enumerate(seq):
                draw_animal_image(c, src, x + 10 + s_idx * (slot_w + 8), ry + 6, slot_w, max(22.0, rh - 12), max_dim=min(slot_w, rh - 12, 78.0))
            choices = item.get("choices", [])
            c_idx_ans = item.get("correct_idx", 0)
            ch_w = max(20.0, (panel_w - 18) / 2.0)
            ch_h = max(24.0, rh - 26)
            for c_i, c_src in enumerate(choices[:2]):
                cx = panel_x + 6 + c_i * (ch_w + 6)
                cy = ry + 7
                is_right = is_answer_overlay and (c_i == c_idx_ans)
                c.setStrokeColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFillColor(colors.HexColor("#FEF2F2") if is_right else colors.white)
                c.setLineWidth(2.2 if is_right else 1.2)
                c.roundRect(cx, cy, ch_w, ch_h, radius=6, stroke=1, fill=1)
                c.setFillColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFont(font_name, 9.0)
                c.drawString(cx + 4, cy + ch_h - 11, ["A", "B"][c_i])
                draw_animal_image(c, c_src, cx + 4, cy + 4, max(12.0, ch_w - 8), max(14.0, ch_h - 15), max_dim=min(ch_w - 8, ch_h - 15, 64.0))
            c.restoreState()

    elif kind == "seq_5_fill2":
        rows = max(1, len(page.items))
        gap = 7.0
        rh = (h - gap * max(0, rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)

            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 11.0)
            c.drawString(x + 10, ry + rh - 15, f"{item['idx']}.")

            icon_sz = min(46.0, max(28.0, rh * 0.58))
            draw_animal_image(c, item.get("src") or page.badge_src, x + 26.0, ry + (rh - icon_sz) / 2.0, icon_sz, icon_sz, max_dim=icon_sz)

            seq_vals = item.get("seq_vals", [1, 2, 3, 4, 5])
            blanks = set(item.get("blank_indices", [1, 3]))
            track_left = x + 26.0 + icon_sz + 12.0
            track_w = max(140.0, (x + w - 12.0) - track_left)
            slot_gap = min(12.0, max(6.0, track_w * 0.02))
            box_w = min(56.0, max(34.0, (track_w - 4.0 * slot_gap) / 5.0))
            box_h = min(36.0, max(26.0, rh * 0.52))
            total_slots_w = 5.0 * box_w + 4.0 * slot_gap
            start_x = track_left + max(0.0, (track_w - total_slots_w) / 2.0)
            mid_y = ry + rh / 2.0

            for pos in range(5):
                sx = start_x + pos * (box_w + slot_gap)
                val_str = str(seq_vals[pos])
                if pos in blanks:
                    draw_answer_box(c, sx, mid_y - box_h / 2.0, box_w, box_h, accent, "", overlay_answer=val_str if is_answer_overlay else None, font_size_override=15.0 if box_w >= 46.0 else 12.5, font_name=font_name)
                else:
                    c.setFillColor(colors.HexColor("#0F172A"))
                    f_sz = 18.0 if len(val_str) <= 2 else 14.5
                    c.setFont(font_name, f_sz)
                    c.drawCentredString(sx + box_w / 2.0, mid_y - f_sz * 0.34, val_str)

                if pos < 4:
                    c.setFillColor(colors.HexColor("#64748B"))
                    c.setFont("Helvetica-Bold", 12.0)
                    c.drawCentredString(sx + box_w + slot_gap / 2.0, mid_y - 4.0, ",")
            c.restoreState()

    elif kind in ("count_box", "prek_spot_count", "g1_tenframe_count"):
        rows = page.extra.get("rows", 2)
        cols = page.extra.get("cols", 3)
        box_flip = page.extra.get("box_flip", False)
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

            bw = min(68.0, cw * 0.46)
            bh = min(28.0 if kind == "prek_spot_count" else 26.0, max(19.0, ch * 0.16))
            bx = cx + (cw - bw) / 2.0
            ans_reserve = bh + 12.0
            if box_flip and (idx % 2 == 1):
                by = cy + ch - bh - 16.0
                draw_answer_box(c, bx, by, bw, bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None, font_name=font_name)
                img_top = by - 5.0
                img_bot = cy + 5.0
            else:
                by = cy + 5.0
                draw_answer_box(c, bx, by, bw, bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None, font_name=font_name)
                img_top = cy + ch - 16.0
                img_bot = cy + 5.0 + ans_reserve

            img_h = max(18.0, img_top - img_bot)
            draw_animal_cluster(c, item["src"], cx + 5, img_bot, cw - 10, img_h, item["count"], jitter_seed=page.layout_id + idx)
            c.restoreState()

    elif kind == "compare_sym":
        rows = max(1, len(page.items))
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=9, stroke=1, fill=1)

            box_sz = min(36.0, max(24.0, rh * 0.34))
            mid_x = x + w / 2.0 - box_sz / 2.0
            mid_y = ry + (rh - box_sz) / 2.0 - 2.0
            ln = int(item.get("left_n", 1))
            rn = int(item.get("right_n", 1))
            ans_sym = _cmp_symbol(ln, rn)
            draw_answer_box(c, mid_x, mid_y, box_sz, box_sz, accent, "> / < / =", overlay_answer=ans_sym if is_answer_overlay else None, font_name=font_name)

            left_x = x + 7
            left_w = max(24.0, (mid_x - 7) - left_x)
            right_x = mid_x + box_sz + 7
            right_w = max(24.0, (x + w - 7) - right_x)
            inner_y = ry + 5
            inner_h = max(18.0, rh - 10)
            draw_animal_cluster(c, item["left_src"], left_x, inner_y, left_w, inner_h, ln, jitter_seed=page.layout_id + idx * 2)
            draw_animal_cluster(c, item["right_src"], right_x, inner_y, right_w, inner_h, rn, jitter_seed=page.layout_id + idx * 2 + 1)
            c.restoreState()

    elif kind == "match_num":
        rows = max(1, len(page.items))
        right_nums = page.extra.get("right_nums", [it["count"] for it in page.items])
        if len(right_nums) < rows:
            right_nums = list(right_nums) + [it.get("count", 1) for it in page.items[len(right_nums):]]
        gap = 6.5
        rh = (h - gap * (rows - 1)) / rows
        left_w = w * 0.65
        right_w = w * 0.17
        num_box_h = min(50.0, max(32.0, rh * 0.56))
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.2)
            c.roundRect(x, ry, left_w, rh, radius=8, stroke=1, fill=1)
            draw_animal_cluster(c, item["src"], x + 5, ry + 4, left_w - 10, max(18.0, rh - 8), item["count"], jitter_seed=page.layout_id + idx)

            rx = x + w - right_w
            ny = ry + (rh - num_box_h) / 2.0
            c.setFillColor(tint)
            c.roundRect(rx, ny, right_w, num_box_h, radius=8, stroke=1, fill=1)
            c.setFillColor(accent)
            c.setFont(font_name, 20)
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

    elif kind in ("pick_max", "pick_min", "prek_more_less"):
        rows = max(1, len(page.items))
        gap = 6.5
        rh = (h - gap * max(0, rows - 1)) / rows
        for idx, item in enumerate(page.items):
            ry = top_y - (idx + 1) * rh - idx * gap
            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if idx % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(x, ry, w, rh, radius=8, stroke=1, fill=1)

            prompt_h = 16.0
            img_bot = ry + prompt_h + 5.0
            img_top = ry + rh - 5.0
            img_h = max(16.0, img_top - img_bot)

            ans_bw = 62.0
            ans_bh = min(26.0, max(18.0, img_h * 0.42))
            ans_bx = x + w - ans_bw - 10.0
            ans_by = img_bot + (img_h - ans_bh) / 2.0
            draw_answer_box(c, ans_bx, ans_by, ans_bw, ans_bh, accent, "Answer", overlay_answer=item["answer"] if is_answer_overlay else None, font_name=font_name)

            groups_w = max(44.0, (ans_bx - 12.0) - (x + 8.0))
            half_w = max(18.0, (groups_w - 12.0) / 2.0)

            draw_animal_cluster(c, item["left_src"], x + 8.0, img_bot, half_w, img_h, item["left_n"], jitter_seed=page.layout_id + idx * 2)
            draw_animal_cluster(c, item["right_src"], x + 8.0 + half_w + 12.0, img_bot, half_w, img_h, item["right_n"], jitter_seed=page.layout_id + idx * 2 + 1)

            ask_max = item.get("ask_max", page.extra.get("ask_max", kind == "pick_max"))
            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 8.5)
            prompt_txt = (
                f"{item['idx']}. Write MORE / GREATER ({item['left_n']} or {item['right_n']}):"
                if ask_max
                else f"{item['idx']}. Write FEWER / LESS ({item['left_n']} or {item['right_n']}):"
            )
            c.drawString(x + 10.0, ry + 5.0, prompt_txt)
            c.restoreState()

    elif kind in ("add_row", "sub_row", "double_add"):
        n_items = len(page.items)
        cols = 2
        rows = max(1, math.ceil(n_items / cols))
        gap_x = 12.0
        gap_y = 7.0
        cw = (w - gap_x * (cols - 1)) / cols
        ch = (h - gap_y * (rows - 1)) / rows

        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap_x)
            cy = top_y - (r + 1) * ch - r * gap_y
            op_sym = item.get("op_sym", "-" if kind == "sub_row" else "+")
            left_n = item.get("left_n", 0)
            right_n = item.get("right_n", 0)
            ans_str = str(item.get("answer", ""))

            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if (r + col) % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(cx, cy, cw, ch, radius=9, stroke=1, fill=1)

            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 11.0)
            c.drawString(cx + 10, cy + ch - 15, f"{item['idx']}.")

            num_font_sz = 19.0
            eq_str = f"{left_n} {op_sym} {right_n} ="
            box_w = 60.0
            box_h = min(38.0, max(28.0, ch * 0.50))

            eq_w = c.stringWidth(eq_str, font_name, num_font_sz)
            total_w = eq_w + 10.0 + box_w
            start_x = cx + max(24.0, (cw - total_w) / 2.0 + 8.0)
            mid_y = cy + ch / 2.0 - 2.0

            c.setFillColor(colors.HexColor("#0F172A"))
            c.setFont(font_name, num_font_sz)
            c.drawString(start_x, mid_y - num_font_sz * 0.34, eq_str)

            bx = start_x + eq_w + 10.0
            by = mid_y - box_h / 2.0
            draw_answer_box(c, bx, by, box_w, box_h, accent, "", overlay_answer=ans_str if is_answer_overlay else None, font_size_override=16.5, font_name=font_name)
            c.restoreState()

    elif kind == "pattern_abc":
        rows = max(1, len(page.items))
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
            seq_w = max(24.0, (panel_x - 14) - (x + 8))
            slot_w = max(14.0, (seq_w - 6 * (len(seq) - 1)) / len(seq))
            for s_idx, src in enumerate(seq):
                sx = x + 8 + s_idx * (slot_w + 6)
                draw_animal_image(c, src, sx, ry + 6, slot_w, max(20.0, rh - 12), max_dim=min(slot_w, rh - 12, 74.0))

            choices = item["choices"]
            labels = ["A", "B", "C"]
            correct_idx = item.get("correct_idx", 0)
            ch_w = max(14.0, (choice_panel_w - 22) / 3.0)
            ch_h = max(20.0, rh - 24)
            for c_idx, c_src in enumerate(choices):
                cx = panel_x + 5 + c_idx * (ch_w + 6)
                cy = ry + 7
                is_right = is_answer_overlay and (c_idx == correct_idx)
                c.setStrokeColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFillColor(colors.HexColor("#FEF2F2") if is_right else colors.white)
                c.setLineWidth(2.2 if is_right else 1.1)
                c.roundRect(cx, cy, ch_w, ch_h, radius=5, stroke=1, fill=1)
                c.setFillColor(colors.HexColor("#DC2626") if is_right else accent)
                c.setFont(font_name, 8.0)
                c.drawString(cx + 3, cy + ch_h - 10, labels[c_idx])
                draw_animal_image(c, c_src, cx + 3, cy + 3, max(10.0, ch_w - 6), max(12.0, ch_h - 13), max_dim=min(ch_w - 6, ch_h - 13, 58.0))
            c.restoreState()

    else:
        n_items = len(page.items)
        cols = 2
        rows = max(1, math.ceil(n_items / cols))
        gap_x = 12.0
        gap_y = 6.5
        cw = (w - gap_x * (cols - 1)) / cols
        ch = (h - gap_y * (rows - 1)) / rows

        for idx, item in enumerate(page.items):
            r, col = divmod(idx, cols)
            cx = x + col * (cw + gap_x)
            cy = top_y - (r + 1) * ch - r * gap_y
            tokens = item.get("tokens", [("txt", _sanitize_text(item.get("expr", ""))), ("box", "ans")])
            ans_str = _sanitize_text(str(item.get("answer", "")))

            c.saveState()
            c.setStrokeColor(accent)
            c.setFillColor(colors.white if (r + col) % 2 == 0 else tint)
            c.setLineWidth(1.3)
            c.roundRect(cx, cy, cw, ch, radius=9, stroke=1, fill=1)

            c.setFillColor(accent)
            c.setFont("Helvetica-Bold", 11.0)
            c.drawString(cx + 9, cy + ch - 14, f"{item['idx']}.")

            txt_font_sz = 17.5
            box_w = 50.0
            box_h = min(36.0, max(26.0, ch * 0.52))

            avail_start = cx + 24.0
            avail_end = cx + cw - 10.0
            avail_w = max(50.0, avail_end - avail_start)

            total_tok_w = sum(
                (c.stringWidth(_sanitize_text(t_val), font_name, txt_font_sz) + 7.0)
                if t_type == "txt"
                else (box_w + 7.0)
                for t_type, t_val in tokens
            )
            if total_tok_w > avail_w:
                txt_font_sz = 14.5
                box_w = 44.0
                total_tok_w = sum(
                    (c.stringWidth(_sanitize_text(t_val), font_name, txt_font_sz) + 5.0)
                    if t_type == "txt"
                    else (box_w + 5.0)
                    for t_type, t_val in tokens
                )

            cur_x = avail_start + max(0.0, (avail_w - total_tok_w) / 2.0)
            mid_y = cy + ch / 2.0 - 2.0

            for t_type, t_val in tokens:
                if t_type == "txt":
                    clean_t = _sanitize_text(t_val)
                    c.setFillColor(colors.HexColor("#0F172A"))
                    c.setFont(font_name, txt_font_sz)
                    c.drawString(cur_x, mid_y - txt_font_sz * 0.34, clean_t)
                    cur_x += c.stringWidth(clean_t, font_name, txt_font_sz) + 6.0
                else:
                    by = mid_y - box_h / 2.0
                    draw_answer_box(c, cur_x, by, box_w, box_h, accent, "", overlay_answer=ans_str if is_answer_overlay else None, font_size_override=15.5, font_name=font_name)
                    cur_x += box_w + 6.0

            c.restoreState()


def render_pdf_from_pages(
    pages: list[PageData],
    cfg: WorksheetConfig,
    custom_font_path: Path | str | None = None,
    page_subset: list[int] | None = None,
    include_answer_key: bool = False,
) -> bytes:
    font_name = register_display_font(
        font_choice=cfg.font_choice,
        custom_font_path=custom_font_path,
    )
    page_w, page_h = letter
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle(f"Math Worksheets - {cfg.grade_level}")

    allowed = set(page_subset) if page_subset else None
    total_count = len(pages)
    selected_pages = [p for p in pages if allowed is None or p.page_num in allowed]

    for p in selected_pages:
        mx, b_top, cw, bh = draw_page_chrome(c, font_name, page_w, page_h, p, total_count, cfg, is_answer_overlay=False)
        render_page_items(c, mx, b_top, cw, bh, p, is_answer_overlay=False, font_name=font_name)
        c.showPage()

    if include_answer_key and allowed is None:
        for p in selected_pages:
            mx, b_top, cw, bh = draw_page_chrome(c, font_name, page_w, page_h, p, total_count, cfg, is_answer_overlay=True)
            render_page_items(c, mx, b_top, cw, bh, p, is_answer_overlay=True, font_name=font_name)
            c.showPage()

    c.save()
    return buf.getvalue()


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] = (255, 255, 255),
    width: int = 4,
):
    x, y = xy
    step = 2 if width >= 6 else 1
    for dx in range(-width, width + 1, step):
        for dy in range(-width, width + 1, step):
            if dx != 0 or dy != 0:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def _draw_starburst_polygon(draw: ImageDraw.ImageDraw, cx: int, cy: int, outer_r: int, inner_r: int, points: int, fill, outline, width: int = 5):
    pts: list[tuple[int, int]] = []
    for k in range(points * 2):
        ang = math.radians(k * (180.0 / points) - 90.0)
        rad = outer_r if k % 2 == 0 else inner_r
        pts.append((int(cx + math.cos(ang) * rad), int(cy + math.sin(ang) * rad)))
    draw.polygon(pts, fill=fill, outline=outline)
    if width > 0:
        draw.line(pts + [pts[0]], fill=outline, width=width)


def _collect_real_worksheet_images(pages: list[PageData], categories_map: dict[str, list[Path]], cfg: WorksheetConfig) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()

    def push_src(src_obj):
        if isinstance(src_obj, (list, tuple)) and len(src_obj) >= 2 and src_obj[1]:
            p = Path(str(src_obj[1]))
            if p.exists() and p.is_file():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)

    for p in pages:
        push_src(p.badge_src)
        for it in getattr(p, "items", []):
            if not isinstance(it, dict):
                continue
            push_src(it.get("src"))
            push_src(it.get("left_src"))
            push_src(it.get("right_src"))
            for s in it.get("seq", []) or []:
                push_src(s)
            for ch in it.get("choices", []) or []:
                push_src(ch)

    for pool_p in get_pool_for_categories(categories_map, cfg.selected_categories):
        if len(found) >= 12:
            break
        rp = pool_p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(pool_p)

    return found


def _draw_detective_mascot(draw: ImageDraw.ImageDraw, cx: int, cy: int, scale_px: int = 230):
    r = int(scale_px * 0.42)
    fur = (232, 166, 92)
    fur_dark = (182, 114, 52)
    coat = (156, 86, 42)
    cream = (255, 248, 235)
    ink = (30, 35, 42)
    lens_col = (186, 235, 255)

    draw.rounded_rectangle([cx - int(r * 0.72), cy + int(r * 0.45), cx + int(r * 0.72), cy + int(r * 1.65)], radius=24, fill=coat, outline=ink, width=4)
    draw.polygon([(cx - 18, cy + int(r * 0.45)), (cx + 18, cy + int(r * 0.45)), (cx, cy + int(r * 1.15))], fill=cream, outline=ink)

    draw.ellipse([cx - int(r * 1.15), cy - int(r * 0.35), cx - int(r * 0.55), cy + int(r * 0.55)], fill=fur_dark, outline=ink, width=4)
    draw.ellipse([cx + int(r * 0.55), cy - int(r * 0.35), cx + int(r * 1.15), cy + int(r * 0.55)], fill=fur_dark, outline=ink, width=4)

    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fur, outline=ink, width=4)
    draw.ellipse([cx - int(r * 0.42), cy - int(r * 0.1), cx + int(r * 0.42), cy + int(r * 0.65)], fill=cream, outline=ink, width=3)

    draw.ellipse([cx - int(r * 0.45), cy - int(r * 0.35), cx - int(r * 0.15), cy - int(r * 0.05)], fill=ink)
    draw.ellipse([cx + int(r * 0.15), cy - int(r * 0.35), cx + int(r * 0.45), cy - int(r * 0.05)], fill=ink)
    draw.ellipse([cx - 10, cy + 4, cx + 10, cy + 20], fill=ink)

    draw.pieslice([cx - int(r * 0.95), cy - int(r * 1.45), cx + int(r * 0.95), cy - int(r * 0.35)], start=180, end=360, fill=coat, outline=ink, width=4)
    draw.ellipse([cx - int(r * 1.12), cy - int(r * 0.98), cx + int(r * 1.12), cy - int(r * 0.72)], fill=coat, outline=ink, width=3)

    mx, my, mr = cx - int(r * 0.85), cy + int(r * 0.85), int(r * 0.45)
    draw.line([(mx + int(mr * 0.7), my + int(mr * 0.7)), (mx + int(mr * 1.55), my + int(mr * 1.55))], fill=ink, width=9)
    draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=lens_col, outline=ink, width=5)


def _make_vertical_gradient_fast(size_px: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    steps = min(size_px, 128)
    strip = Image.new("RGB", (1, steps))
    px = strip.load()
    for y in range(steps):
        t = y / max(1, steps - 1)
        px[0, y] = tuple(max(0, min(255, int(top_rgb[i] * (1.0 - t) + bot_rgb[i] * t))) for i in range(3))
    return strip.resize((size_px, size_px), Image.Resampling.BILINEAR)


def render_square_cover_png(
    cfg: WorksheetConfig,
    pages: list[PageData],
    worksheet_png_pages: list[bytes],
    categories_map: dict[str, list[Path]],
    size_px: int = 1200,
    cover_plan=None,
) -> bytes:
    eff_offset = int(getattr(cfg, "variant_offset", 0) or 0)
    bg_top = getattr(cover_plan, "bg_top_rgb", None) or (228, 247, 255)
    bg_bot = getattr(cover_plan, "bg_bot_rgb", None) or (208, 239, 255)
    fc = getattr(cfg, "font_choice", "Auto (Default)") or "Auto (Default)"

    cover = _make_vertical_gradient_fast(size_px, bg_top, bg_bot)
    draw = ImageDraw.Draw(cover)

    dot_col = (180, 224, 246)
    for dx, dy, dr in [(95, 310, 8), (1105, 290, 9), (1125, 650, 7), (75, 760, 8), (620, 1130, 7)]:
        draw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=dot_col)

    grade_short = GRADE_LEVELS.get(cfg.grade_level, {}).get("grade_tag", cfg.grade_level)
    raw_head = _sanitize_text(getattr(cover_plan, "headline", "") or f"{grade_short.upper()} MATH").strip().upper()
    parts = [p.strip() for p in raw_head.split() if p.strip()]
    if len(parts) >= 3:
        top_left_txt = " ".join(parts[:-1])
        top_right_txt = parts[-1]
    elif len(parts) == 2:
        top_left_txt, top_right_txt = parts[0], parts[1]
    else:
        top_left_txt, top_right_txt = raw_head, "PACK"

    font_big_title = _fit_font_to_width(top_left_txt, max_width=680, start_size=118, bold=True, font_choice=fc)
    font_right_title = _fit_font_to_width(top_right_txt, max_width=430, start_size=118, bold=True, font_choice=fc)
    draw.text((47, 30), top_left_txt, font=font_big_title, fill=(20, 83, 45))
    draw.text((740, 40), top_right_txt, font=font_right_title, fill=(20, 83, 45))
    _draw_outlined_text(draw, (42, 24), top_left_txt, font_big_title, (22, 163, 74), (255, 255, 255), width=6)
    _draw_outlined_text(draw, (735, 34), top_right_txt, font_right_title, (22, 163, 74), (255, 255, 255), width=6)

    _draw_starburst_polygon(draw, cx=1050, cy=215, outer_r=118, inner_r=86, points=14, fill=(138, 226, 232), outline=(45, 130, 148), width=4)
    badge_txt = _sanitize_text(getattr(cover_plan, "badge_text", "") or "NO PREP").strip()
    b_words = badge_txt.split()
    f_badge_1 = _fit_font_to_width(b_words[0] if b_words else "NO", max_width=135, start_size=40, bold=True, font_choice=fc)
    f_badge_2 = _fit_font_to_width(" ".join(b_words[1:]) if len(b_words) > 1 else "PREP", max_width=135, start_size=40, bold=True, font_choice=fc)
    w1 = f_badge_1.getbbox(b_words[0] if b_words else "NO")[2]
    w2 = f_badge_2.getbbox(" ".join(b_words[1:]) if len(b_words) > 1 else "PREP")[2]
    draw.text((1050 - w1 // 2, 174), b_words[0] if b_words else "NO", fill=(22, 78, 99), font=f_badge_1)
    draw.text((1050 - w2 // 2, 214), " ".join(b_words[1:]) if len(b_words) > 1 else "PREP", fill=(22, 78, 99), font=f_badge_2)

    ws_only_count = len(pages)
    avail_ws_pngs = worksheet_png_pages[:ws_only_count] if ws_only_count > 0 else worksheet_png_pages
    n_avail = len(avail_ws_pngs)
    card_specs = [
        (0, -10.0, 225, 430, (370, 470)),
        (1, 8.0, 565, 420, (370, 470)),
        (2, -6.0, 210, 815, (350, 445)),
        (3, 5.0, 560, 775, (370, 470)),
    ]
    for slot_i, (base_i, angle_deg, px_c, py_c, (max_w, max_h)) in enumerate(card_specs):
        if n_avail > 0:
            p_idx = (base_i + eff_offset + slot_i) % n_avail
            try:
                pg_img = Image.open(io.BytesIO(avail_ws_pngs[p_idx])).convert("RGBA")
                pg_img.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)
                framed = Image.new("RGBA", (pg_img.width + 14, pg_img.height + 14), (255, 255, 255, 255))
                f_draw = ImageDraw.Draw(framed)
                f_draw.rectangle([0, 0, framed.width - 1, framed.height - 1], outline=(55, 65, 81), width=3)
                framed.paste(pg_img, (7, 7), pg_img)
                rot = framed.rotate(angle_deg, expand=True, resample=Image.Resampling.BILINEAR)
                cover.paste(rot, (int(px_c - rot.width // 2), int(py_c - rot.height // 2)), rot)
            except Exception:
                pass

    _draw_starburst_polygon(draw, cx=845, cy=935, outer_r=112, inner_r=82, points=14, fill=(134, 239, 172), outline=(22, 163, 74), width=4)
    pg_num_str = str(len(pages))
    f_pg_big = _fit_font_to_width(pg_num_str, max_width=130, start_size=52, bold=True, font_choice=fc)
    f_pg_sub = _load_pil_font(20, bold=True, font_choice=fc)
    wn = f_pg_big.getbbox(pg_num_str)[2]
    draw.text((845 - wn // 2, 886), pg_num_str, fill=(21, 128, 61), font=f_pg_big)
    draw.text((845 - 50, 938), "PRINTABLE", fill=(21, 128, 61), font=f_pg_sub)
    draw.text((845 - 28, 958), "PAGES", fill=(21, 128, 61), font=f_pg_sub)

    _draw_detective_mascot(draw, cx=1055, cy=945, scale_px=235)

    brand_box = [42, 1085, 825, 1168]
    draw.rounded_rectangle(brand_box, radius=24, fill=(254, 249, 195), outline=(202, 138, 4), width=5)
    f_brand = _fit_font_to_width("Happy paws learning", max_width=730, start_size=70, bold=True, font_choice=fc)
    draw.text((72, 1098), "Happy paws learning", font=f_brand, fill=(20, 83, 45))
    _draw_outlined_text(draw, (68, 1094), "Happy paws learning", f_brand, (22, 163, 74), (255, 255, 255), width=4)

    mini_tag = [845, 1106, 1162, 1158]
    draw.rounded_rectangle(mini_tag, radius=14, fill=(254, 240, 138), outline=(180, 83, 9), width=3)
    f_mini = _load_pil_font(18, bold=True, font_choice=fc)
    draw.text((860, 1121), "HAPPY PAWS LEARNING", fill=(120, 53, 15), font=f_mini)

    _ = _collect_real_worksheet_images(pages, categories_map, cfg)
    out_buf = io.BytesIO()
    cover.save(out_buf, format="PNG", compress_level=3)
    return out_buf.getvalue()


def select_4_preview_pages(pages: list[PageData]) -> list[int]:
    if len(pages) <= 4:
        return [p.page_num for p in pages]
    picked: list[int] = []
    seen_topics: set[str] = set()
    for p in pages:
        if p.topic not in seen_topics:
            seen_topics.add(p.topic)
            picked.append(p.page_num)
        if len(picked) == 4:
            break
    if len(picked) < 4:
        step = max(1, len(pages) // 4)
        for num in range(1, len(pages) + 1, step):
            if num not in picked:
                picked.append(num)
            if len(picked) == 4:
                break
    return sorted(picked[:4])


def build_tpt_listing_kit(cfg: WorksheetConfig, pages: list[PageData]) -> dict[str, str]:
    grade_tag = GRADE_LEVELS.get(cfg.grade_level, GRADE_LEVELS["Kindergarten (Ages 5-6)"])["grade_tag"]
    topic_names = []
    for p in pages:
        clean_t = _sanitize_text(p.title).split(" — ")[0].split(" (Page")[0].split(" (")[0]
        if clean_t not in topic_names:
            topic_names.append(clean_t)
    topics_bullet = "\n".join(f"• {t}" for t in topic_names[:15])
    if len(topic_names) > 15:
        topics_bullet += f"\n• ...and {len(topic_names) - 15} more math activities"

    title = (
        f"{grade_tag} Math No Prep Printable Worksheets | {len(pages)} Pages {cfg.difficulty} "
        f"(Answer Key Included)"
    )[:100]

    tags = ", ".join([
        "no prep printable",
        f"{grade_tag.lower()} math",
        f"{grade_tag.lower()} worksheets",
        "printable worksheets",
        "morning work",
        "math centers",
        "homeschool math",
        "answer key included",
        "elementary math",
        cfg.difficulty.lower(),
    ])

    description = f"""Save time with these No Prep Printable {grade_tag} Math Worksheets ({len(pages)} worksheet pages, {cfg.difficulty} level) plus a full Answer Key overlaid directly on matching worksheet pages, formatted on standard 8.5" x 11" pages!

WHAT IS INCLUDED ({len(pages)} WORKSHEET PAGES + ANSWER KEY):
{topics_bullet}
• Matching Answer Key pages showing answers right on the worksheet layout

KEY FEATURES:
• No prep printable — just print and go on 8.5" x 11" US Letter paper
• Distinct activities and layouts tailored to {grade_tag} learners
• Selectable frames and fonts with instant preview
• Ideal for morning work, math centers, small groups, homework, and sub plans"""

    return {"title": title, "tags": tags, "description": description}


def build_zip_bundle(
    full_pdf: bytes,
    preview_pdf: bytes,
    cover_png: bytes,
    preview_pngs: list[tuple[int, bytes]],
    listing_kit: dict[str, str],
    seed: int,
) -> bytes:
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        zf.writestr(f"no_prep_printable_math_worksheet_8.5x11_seed_{seed}.pdf", full_pdf)
        zf.writestr(f"tpt_4_page_preview_seed_{seed}.pdf", preview_pdf)
        zf.writestr("cover_1x1_square_no_prep_printable.png", cover_png)
        for p_num, png_b in preview_pngs:
            zf.writestr(f"tpt_preview_page_{p_num}.png", png_b)
        zf.writestr(
            "tpt_listing_details.txt",
            f"TITLE:\n{listing_kit['title']}\n\nTAGS:\n{listing_kit['tags']}\n\nDESCRIPTION:\n{listing_kit['description']}\n",
        )
    return zbuf.getvalue()