"""
ai_tutor_inference.py
======================
Serving-side engine for the AI Tutor. Loads the Qwen2.5-3B base model ONCE
and switches between the three LoRA adapters (qa / qgen / eval), instead of
loading three separate full model copies.

v2 changes (combining the dataset-fine-tuned engine with the older
LangChain/LangGraph framework notebook's adaptive-difficulty design):
  - Added PPTX document loading (python-pptx) -- was missing from both
    earlier codebases despite being a stated required format.
  - TopicMasteryTracker now keeps a flat chronological score list so
    overall (not just per-topic) recent performance can be read -- needed
    because a question's topic is only known AFTER it's generated (topic
    hints come from the generated question text itself), so per-topic
    difficulty lookup before generation is circular. Global recency-based
    difficulty (mirroring the old notebook's get_next_difficulty) sidesteps
    that.
  - generate_open_question() / generate_mcq() / generate_quiz() now accept
    and act on a difficulty level ("easy" / "medium" / "hard") -- this is
    the actual adaptive-tutor behavior; previously mastery was tracked but
    never fed back into question generation.

Point ADAPTERS_DIR at the `ai_tutor/adapters` folder (Kaggle Dataset mount,
downloaded copy, or local disk). If GROQ_API_KEY is set and
use_groq_fallback is True, any adapter that isn't trained yet falls back
to Groq's hosted llama-3.3-70b.
"""

from __future__ import annotations

import gc
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# ── Document loaders (multi-format ingestion) ────────────────────────────────
import fitz  # pymupdf
import pytesseract
from docx import Document as DocxDocument
from pptx import Presentation
from PIL import Image

# ── Retrieval ─────────────────────────────────────────────────────────────
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer, util

# ── Model + adapters ──────────────────────────────────────────────────────
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ══════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = False  # T4 (Turing) has no native bf16 tensor cores -- fp16 throughout


def load_causal_lm(model_name: str, quantization_config, dtype):
    """`dtype=` is the current from_pretrained kwarg (transformers v5+); `torch_dtype=`
    is what older transformers expect. Try the new name first and fall back on
    TypeError so this works across versions without guessing which is installed."""
    common = dict(quantization_config=quantization_config, device_map="auto", trust_remote_code=True)
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **common)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **common)


CFG = {
    "base_model": "Qwen/Qwen2.5-3B-Instruct",
    "embedding_model": "BAAI/bge-base-en-v1.5",
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "sim_model": "sentence-transformers/all-MiniLM-L6-v2",

    "chunk_size": 600,
    "chunk_overlap": 100,
    "top_k_dense": 20,
    "top_k_bm25": 10,
    "top_k_rerank": 5,

    "max_new_tokens_qa": 400,
    "max_new_tokens_qgen": 96,
    "max_new_tokens_mcq": 256,
    "max_new_tokens_eval": 200,

    "mastery_window": 5,
    "mastery_threshold": 0.75,
    "weak_threshold": 0.45,
    "difficulty_window": 3,       # how many recent answers decide the next difficulty
    "sem_weight": 0.6,
    "kw_weight": 0.4,

    # "base": generate questions / reference answers with the BASE model (adapters off).
    # "adapter": use the fine-tuned qgen / qa adapters. The adapters were trained on
    # SQuAD/CoQA-style span extraction, so "base" is the default -- flip this to "adapter"
    # to A/B the two on the same document.
    "generation_backend": "base",
    # Mark open answers by meaning with a base-model judge, blended 50/50 with the
    # semantic+keyword score. False -> old behaviour (eval adapter, usually templated).
    "judge_with_base": True,

    # Verdict thresholds on the combined 0-1 score (tune to taste).
    "correct_threshold": 0.65,      # >= this -> CORRECT
    "partial_threshold": 0.40,      # >= this -> PARTIALLY CORRECT, below -> NEEDS IMPROVEMENT
    "num_rel_tol": 0.01,            # numbers in an answer match the reference within 1%
    "dedupe_threshold": 0.97,       # drop chunks this similar to an earlier chunk (repeated pages/papers)
    "max_topics": 15,               # upper bound on topic clusters per document

    # Scanned pages / broken math text layers are read by a local vision model (Qwen2.5-VL).
    "vision_dpi": 150,              # page render resolution handed to the vision model
    "vision_max_pixels": 1_300_000, # image is shrunk to this many pixels first (~1,650 visual tokens). Without a cap
                                    # a full page became ~11k tokens and attention asked for 100 GiB of GPU memory.
    "vision_max_new_tokens": 1400,
    "vision_max_pages": 30,         # at most this many pages per document go through the (slow) vision model
    "vision_rescue_garbled": True,  # also re-read pages whose text layer has broken math-font glyphs
    "garble_threshold": 6,          # page "garble score" at or above this triggers the rescue
    "max_table_rows": 3000,         # rows read per CSV / Excel sheet

    # MCQ quality gate: every generated MCQ is validated, shuffled, and (optionally) answered independently by the
    # base model; if that second opinion disagrees with the key the question is thrown away and regenerated.
    "verify_mcq": True,
    "mcq_option_max_words": 22,
    "mcq_similarity_max": 0.8,      # token-overlap above this between two options = near-duplicates

    # Hosted APIs are OFF. Nothing in the pipeline needs one; set True AND provide a key to re-enable.
    "use_groq_fallback": False,
    "groq_model": "llama-3.3-70b-versatile",
}


# ══════════════════════════════════════════════════════════════════════════
# Document loaders
# ══════════════════════════════════════════════════════════════════════════

# Text extracted from PDFs carries typographic ligatures ("diﬀerentiation" contains ONE character "ﬀ"), which
# breaks keyword and BM25 matching. NFKC is NOT used because it also flattens superscripts ("x²" -> "x2"),
# which changes mathematical meaning; only the safe substitutions below are applied.
_CHAR_FIXES = str.maketrans({
    0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl", 0xFB05: "st", 0xFB06: "st",
    0x00A0: " ", 0x00AD: None, 0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0x0000: " ",
})
_DOT_LEADERS = re.compile(r"(?:\s?\.){4,}")        # table-of-contents ". . . . . . 7"


def _clean_text(text: str) -> str:
    text = text.translate(_CHAR_FIXES)
    text = _DOT_LEADERS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


Segment = Tuple[str, str]        # (text, where it came from: "page 12", "slide 3", "sheet 'A' rows 1-10", ...)
OCR_STATS: Counter = Counter()   # how scanned / garbled pages were actually read (shown on the System tab)
LAST_LOAD_INFO: Dict[str, Any] = {}


# ── OCR: local vision model first, Tesseract as the fallback ─────────────────
# A vision-capable model reads the page IMAGE, so it is immune to broken text layers and understands math
# notation; Tesseract guesses the nearest-looking Latin character ("x7 --x--1=0" for "x^3 - x - 1 = 0").
_VISION_GENERATE_FN = None  # Optional[Callable[[Image.Image], str]]
_VISION_FAILS = 0
_VISION_DISABLED = False

_OCR_PROMPT = (
    "Transcribe ALL text from this page exactly as written, including mathematical equations, Greek letters, "
    "special operators (nabla, delta, summation, integrals), superscripts/subscripts, and tables. Write equations "
    "in plain readable notation (e.g. x^3 for cubed). Preserve table structure using markdown tables. "
    "Output ONLY the transcription -- no commentary, no preamble."
)


def set_vision_generate_fn(fn):
    """AITutorEngine.load_model() registers a lazy local Qwen2.5-VL reader here -- no API key involved."""
    global _VISION_GENERATE_FN, _VISION_FAILS, _VISION_DISABLED
    _VISION_GENERATE_FN, _VISION_FAILS, _VISION_DISABLED = fn, 0, False


def _fit_pixels(img: "Image.Image", max_pixels: int) -> "Image.Image":
    """Shrink to at most `max_pixels`, with both sides a multiple of 28 (the vision model's patch grid)."""
    w, h = img.size
    if w * h > max_pixels:
        k = (max_pixels / (w * h)) ** 0.5
        w, h = int(w * k), int(h * k)
    w, h = max(28, (w // 28) * 28), max(28, (h // 28) * 28)
    return img if (w, h) == img.size else img.resize((w, h), Image.LANCZOS)


def _ocr_page_with_vision(img: "Image.Image") -> Optional[str]:
    """Returns text, or None on failure. Two failures in a row switch vision OCR off for the rest of the
    session (instead of retrying - and failing - on every remaining page)."""
    global _VISION_FAILS, _VISION_DISABLED
    if _VISION_GENERATE_FN is None or _VISION_DISABLED:
        return None
    try:
        text = _VISION_GENERATE_FN(_fit_pixels(img, CFG["vision_max_pixels"]))
        _VISION_FAILS = 0
        return text or None
    except Exception as e:
        _VISION_FAILS += 1
        OCR_STATS["vision_failed"] += 1
        print(f"[vision OCR failed -> falling back to Tesseract, math will be garbled] {type(e).__name__}: {str(e)[:300]}")
        if _VISION_FAILS >= 2:
            _VISION_DISABLED = True
            print("[vision OCR switched OFF for this session after 2 failures in a row; Tesseract only]")
        return None


def _ocr_page_with_tesseract(img: "Image.Image") -> str:
    from PIL import ImageOps
    gray = ImageOps.autocontrast(ImageOps.grayscale(img))
    return pytesseract.image_to_string(gray)


def _render(page, dpi: int) -> "Image.Image":
    pix = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


_PQ_TOKEN = re.compile(r"(?<![A-Za-z])[A-Za-z]{1,3}p[A-Za-z0-9+\-*/,]{1,10}q(?![A-Za-z])")   # fpxq = f(x), xp0q = x(0)
_ODD_LETTERS = set("ăąěďľ")


def _garble_score(text: str) -> int:
    """How much of a page's text layer looks like mis-encoded math fonts: "(" "x" ")" printed as "p" "x" "q",
    modifier glyphs (ˇ ´ ˆ) standing in for | and -, and a few accented letters standing in for < and >."""
    # ASCII "^" and "`" are also "modifier symbols" in Unicode but are perfectly normal in plain-text math,
    # so only NON-ASCII modifier glyphs (the caron, acute accent etc. that stand in for | and -) count.
    mods = sum(1 for ch in text if ord(ch) > 127 and unicodedata.category(ch) in ("Sk", "Lm"))
    odd = sum(1 for ch in text if ch in _ODD_LETTERS)
    return 2 * len(_PQ_TOKEN.findall(text)) + mods + odd


def _ocr_page(page, allow_vision: bool, allow_tesseract: bool):
    if allow_vision and _VISION_GENERATE_FN is not None and not _VISION_DISABLED:
        t0 = time.time()
        text = _ocr_page_with_vision(_render(page, CFG["vision_dpi"]))
        if text:
            OCR_STATS["vision"] += 1
            return text, "vision", time.time() - t0
    if allow_tesseract:
        t0 = time.time()
        OCR_STATS["tesseract"] += 1
        return _ocr_page_with_tesseract(_render(page, 300)), "tesseract", time.time() - t0
    return None, None, 0.0


# ── Legacy formats (.doc .ppt .xls ...) need LibreOffice to convert; say so clearly when it is missing ──
_LEGACY = {".doc": "docx", ".rtf": "docx", ".odt": "docx", ".ppt": "pptx", ".odp": "pptx",
           ".xls": "xlsx", ".ods": "xlsx"}


def _convert_legacy(path: str) -> str:
    ext = pathlib.Path(path).suffix.lower()
    target = _LEGACY[ext]
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        raise ValueError(
            f"'{ext}' is an old binary format and needs LibreOffice to read it, which is not installed here. "
            f"Either save the file as .{target} and upload that, or run  !apt-get install -y libreoffice  "
            f"(takes a few minutes) and try again.")
    outdir = tempfile.mkdtemp(prefix="tutor_convert_")
    r = subprocess.run([office, "--headless", "--convert-to", target, "--outdir", outdir, path],
                       capture_output=True, text=True, timeout=240)
    out = pathlib.Path(outdir) / (pathlib.Path(path).stem + "." + target)
    if r.returncode != 0 or not out.exists():
        raise ValueError(f"LibreOffice could not convert {pathlib.Path(path).name} to .{target}: {r.stderr[-300:]}")
    return str(out)


def _group(blocks: List[str], label: str, budget: int = 3500) -> List[Segment]:
    """Group paragraphs into ~`budget`-character segments labelled 'part 1', 'part 2', ..."""
    groups, cur, size = [], [], 0
    for b in blocks:
        if cur and size + len(b) > budget:
            groups.append("\n".join(cur)); cur, size = [], 0
        cur.append(b); size += len(b)
    if cur:
        groups.append("\n".join(cur))
    cleaned = [_clean_text(g) for g in groups]
    return [(t, f"{label} {n}") for n, t in enumerate([c for c in cleaned if c], 1)]


def segments_pdf(path: str, max_pages: Optional[int] = None) -> List[Segment]:
    doc = fitz.open(path)
    segs: List[Segment] = []
    vision_used = scanned = flagged = rescued = 0
    total = len(doc)
    for pno, page in enumerate(doc, 1):
        if max_pages and pno > max_pages:
            break
        text = page.get_text("text")
        ref = f"page {pno}"
        no_text = len(text.strip()) < 50
        garbled = (not no_text) and CFG["vision_rescue_garbled"] and _garble_score(text) >= CFG["garble_threshold"]
        scanned += 1 if no_text else 0
        flagged += 1 if garbled else 0
        if no_text or garbled:
            can_vision = vision_used < CFG["vision_max_pages"]
            # A garbled TYPED page is only replaced by vision text: Tesseract is no better on math than the text layer.
            ocr, how, secs = _ocr_page(page, allow_vision=can_vision, allow_tesseract=no_text)
            if ocr and how == "vision":
                vision_used += 1
                rescued += 1 if garbled else 0
                text, ref = ocr, f"page {pno} (vision OCR)"
                print(f"[ocr] page {pno}/{total}: vision {secs:.0f}s")
            elif ocr:
                text, ref = ocr, f"page {pno} (Tesseract OCR)"
        c = _clean_text(text)
        if c:
            segs.append((c, ref))
    LAST_LOAD_INFO.update(pages=total, scanned_pages=scanned, garbled_flagged=flagged, garbled_rescued=rescued,
                          vision_pages=vision_used)
    return segs


def segments_docx(path: str, max_pages=None) -> List[Segment]:
    doc = DocxDocument(path)
    blocks = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            blocks.append(" | ".join(c.text.strip() for c in row.cells))
    return _group(blocks, "section")


def _shape_type(sh):
    try:
        return sh.shape_type
    except Exception:                      # python-pptx raises for a few placeholder kinds
        return None


def _iter_shapes(shapes):
    for sh in shapes:
        if _shape_type(sh) == 6 and getattr(sh, "shapes", None) is not None:      # 6 = group
            yield from _iter_shapes(sh.shapes)
        else:
            yield sh


def segments_pptx(path: str, max_pages=None) -> List[Segment]:
    import io
    prs = Presentation(path)
    segs: List[Segment] = []
    for n, slide in enumerate(prs.slides, 1):
        parts, pics = [], []
        for sh in _iter_shapes(slide.shapes):
            if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip():
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False):
                for row in sh.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            if _shape_type(sh) == 13:                                             # 13 = picture
                pics.append(sh)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("Notes: " + slide.notes_slide.notes_text_frame.text)
        ref = f"slide {n}"
        if not "".join(parts).strip() and pics:                                   # image-only slide -> OCR the pictures
            for sh in pics[:3]:
                try:
                    parts.append(_ocr_page_with_tesseract(Image.open(io.BytesIO(sh.image.blob)).convert("RGB")))
                    ref = f"slide {n} (picture OCR)"
                except Exception:
                    pass
        c = _clean_text("\n".join(parts))
        if c:
            segs.append((c, ref))
    return segs


def segments_txt(path: str, max_pages=None) -> List[Segment]:
    return _group(pathlib.Path(path).read_text(encoding="utf-8", errors="replace").split("\n"), "part")


def segments_table(path: str, max_pages=None) -> List[Segment]:
    import pandas as pd
    ext = pathlib.Path(path).suffix.lower()
    if ext == ".csv":
        try:
            frames = {"table": pd.read_csv(path, nrows=CFG["max_table_rows"])}
        except UnicodeDecodeError:
            frames = {"table": pd.read_csv(path, nrows=CFG["max_table_rows"], encoding="latin-1")}
    else:
        frames = pd.read_excel(path, sheet_name=None, nrows=CFG["max_table_rows"])
    segs: List[Segment] = []
    for name, df in frames.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        head = [f"Sheet '{name}' has {len(df)} data rows and {df.shape[1]} columns.",
                "Columns: " + ", ".join(map(str, df.columns))]
        num = df.select_dtypes(include=np.number)
        if not num.empty:
            head += ["Numeric summary (count, mean, std, min, max):",
                     num.describe().loc[["count", "mean", "std", "min", "max"]].round(3).to_string()]
        segs.append((_clean_text("\n".join(head)), f"sheet '{name}' summary"))
        step = 10
        for start in range(0, len(df), step):
            block = df.iloc[start:start + step]
            lines = [" | ".join(f"{c}: {v}" for c, v in row.items() if pd.notna(v)) for _, row in block.iterrows()]
            segs.append((_clean_text("\n".join(lines)), f"sheet '{name}' rows {start + 1}-{start + len(block)}"))
    return segs


def segments_image(path: str, max_pages=None) -> List[Segment]:
    c = _clean_text(pytesseract.image_to_string(Image.open(path)))
    return [(c, "image")] if c else []


SEGMENT_LOADERS = {
    ".pdf": segments_pdf, ".docx": segments_docx, ".pptx": segments_pptx, ".txt": segments_txt, ".md": segments_txt,
    ".csv": segments_table, ".xlsx": segments_table, ".xlsm": segments_table,
    ".png": segments_image, ".jpg": segments_image, ".jpeg": segments_image,
}
LOADERS = {**SEGMENT_LOADERS, **{ext: None for ext in _LEGACY}}      # every extension the app accepts


def load_segments(path: str, max_pages: Optional[int] = None) -> List[Segment]:
    p = pathlib.Path(path)
    if p.is_dir():
        found = sorted(f.name for f in p.iterdir() if f.suffix.lower() in LOADERS)
        raise ValueError(
            f"'{path}' is a folder, not a file. Supported files inside it: {found or 'none'}. "
            f"Pass the full path to ONE file, e.g. '{path}/{found[0] if found else 'your_file.pdf'}'.")
    ext = p.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: '{ext or '(no extension)'}' for {path}. Supported: {sorted(LOADERS)}")
    LAST_LOAD_INFO.clear()
    segs = None
    if ext == ".xls":                          # pandas reads old .xls itself (needs the xlrd package) -- no LibreOffice needed
        try:
            segs = segments_table(path)
        except Exception:
            segs = None
    if segs is None and ext in _LEGACY:
        path = _convert_legacy(path)
        ext = pathlib.Path(path).suffix.lower()
    if segs is None:
        segs = SEGMENT_LOADERS[ext](path, max_pages)
    LAST_LOAD_INFO["segments"] = len(segs)
    return segs


def load_document(path: str) -> str:
    return "\n\n".join(t for t, _ in load_segments(path))


def diagnose_extraction(path: str, preview_chars: int = 800, max_pages: Optional[int] = 15) -> Dict[str, Any]:
    """Reads (up to `max_pages` pages of) a document through the real loader and reports whether the text looks
    trustworthy, in particular for math. `garble_scores` lists each page's score (see _garble_score): scores at
    or above CFG["garble_threshold"] mean broken math-font text. Vision OCR only runs after engine.load_model()."""
    segs = load_segments(path, max_pages=max_pages)
    text = "\n".join(t for t, _ in segs)
    total = max(len(text), 1)
    return {
        "chars_extracted": len(text),
        "digit_ratio": round(sum(c.isdigit() for c in text) / total, 3),
        "alpha_ratio": round(sum(c.isalpha() for c in text) / total, 3),
        "symbol_ratio": round(sum(not c.isalnum() and not c.isspace() for c in text) / total, 3),
        "preview": text[:preview_chars],
        "segments": len(segs), "refs": [r for _, r in segs[:5]],
        "load_info": dict(LAST_LOAD_INFO),
        "garble_scores": [(r, _garble_score(t)) for t, r in segs],
    }


@dataclass
class Chunk:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def split_text(text: str, chunk_size: int = 600, overlap: int = 100) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            lo = start + int(chunk_size * 0.75)
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, lo, end)
                if cut != -1:
                    end = cut + 1
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        space = text.find(" ", nxt, end)
        if space != -1:
            nxt = space + 1
        start = max(nxt, start + 1)
    return chunks


_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is", "it",
    "its", "of", "on", "that", "the", "to", "was", "were", "will", "with", "what", "which", "who",
    "how", "why", "when", "where", "does", "do", "did", "this", "these", "those", "or", "not",
}


def _load_stopwords() -> set:
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        try:
            import nltk
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except Exception:
            return set(_FALLBACK_STOPWORDS)


LEVELS = ["easy", "medium", "hard"]


@dataclass
class Question:
    qtype: str                    # 'open' | 'mcq'
    text: str
    options: List[str] = field(default_factory=list)
    correct_answer: str = ""
    context_chunk: str = ""
    topic_hint: str = ""          # kept for backward compatibility; same value as `topic`
    difficulty: str = "medium"
    topic: str = ""               # document topic this question belongs to
    source_chunk: int = -1        # chunk_id the question was generated from
    source_ref: str = ""          # where in the document ("page 45", "slide 3", "sheet 'A' rows 1-10")
    explanation: str = ""         # MCQ: one line on why the key is right


@dataclass
class EvalResult:
    semantic_score: float
    keyword_score: float
    combined: float
    correct: bool
    feedback: str
    missed_keywords: List[str] = field(default_factory=list)
    confidence: float = 0.0       # agreement between the independent scorers (see evaluate())
    verdict: str = ""             # CORRECT | PARTIALLY CORRECT | NEEDS IMPROVEMENT | INCORRECT
    matched_keywords: List[str] = field(default_factory=list)
    tip: str = ""
    topic: str = ""
    difficulty: str = "medium"
    mastery_before: Optional[float] = None   # None = first attempt on this topic
    mastery_after: float = 0.0
    next_difficulty: str = "medium"
    weakness: str = ""
    judge_score: Optional[float] = None      # the base-model judge's own score (None if it could not be parsed)


class TopicMasteryTracker:
    """Per-topic score history -> mastery, plus a flat chronological log used for the
    overall recent-performance difficulty and for the session report."""

    def __init__(self):
        self.history: Dict[str, List[float]] = {}
        self.streak: Dict[str, int] = {}
        self.all_scores: List[float] = []
        self.all_correct: List[bool] = []
        self.log: List[Dict[str, Any]] = []

    def record(self, topic: str, score: float, correct: bool, qtype: str = "open",
               confidence: Optional[float] = None, verdict: Optional[str] = None,
               difficulty: Optional[str] = None):
        score = max(0.0, min(1.0, float(score)))   # cosine similarity can be negative
        h = self.history.setdefault(topic, [])
        h.append(score)
        if len(h) > CFG["mastery_window"]:
            h.pop(0)
        self.streak[topic] = self.streak.get(topic, 0) + 1 if correct else 0
        self.all_scores.append(score)
        self.all_correct.append(bool(correct))
        self.log.append({"topic": topic, "qtype": qtype, "score": score, "correct": bool(correct),
                         "confidence": confidence, "verdict": verdict, "difficulty": difficulty})

    def attempts(self, topic: str) -> int:
        return sum(1 for e in self.log if e["topic"] == topic)

    def mastery(self, topic: str) -> float:
        h = self.history.get(topic, [])
        if not h:
            return 0.5
        weights = list(range(1, len(h) + 1))
        return sum(w * s for w, s in zip(weights, h)) / sum(weights)

    def difficulty_for(self, topic: str) -> str:
        m = self.mastery(topic)
        if m >= CFG["mastery_threshold"]:
            return "hard"
        if m <= CFG["weak_threshold"]:
            return "easy"
        return "medium"

    def get_next_difficulty(self) -> str:
        """Overall difficulty from the last few answers across the whole session."""
        if not self.all_scores:
            return "medium"
        recent = self.all_scores[-CFG["difficulty_window"]:]
        avg = sum(recent) / len(recent)
        if avg >= 0.80:
            return "hard"
        if avg >= 0.50:
            return "medium"
        return "easy"

    def effective_difficulty(self, topic: Optional[str] = None) -> str:
        """The LOWER of the recent overall trend and this topic's own level -- so a learner who is
        struggling is never pushed up just because one topic went well, and a weak topic stays
        easy even after a few good answers elsewhere."""
        overall = self.get_next_difficulty()
        if topic and topic in self.history:
            return LEVELS[min(LEVELS.index(overall), LEVELS.index(self.difficulty_for(topic)))]
        return overall

    def weak_topics(self) -> List[str]:
        return sorted((t for t in self.history if self.mastery(t) <= CFG["weak_threshold"]), key=self.mastery)

    def strong_topics(self) -> List[str]:
        return sorted((t for t in self.history if self.mastery(t) >= CFG["mastery_threshold"]),
                      key=self.mastery, reverse=True)

    def summary(self) -> Dict[str, Dict]:
        return {
            t: {
                "mastery": round(self.mastery(t), 3),
                "difficulty": self.difficulty_for(t),
                "streak": self.streak.get(t, 0),
                "attempts": self.attempts(t),
            }
            for t in self.history
        }


# ── answer-checking helpers (numbers matter for mathematical answers) ──────
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")


def _numbers(text: str) -> List[float]:
    out = []
    for m in _NUM.findall(_LIST_MARKER.sub("", text)):     # "1. step one" is a list marker, not data
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, CFG["num_rel_tol"] * max(abs(a), abs(b)))


def make_plan(n_open: int, n_mcq: int) -> List[str]:
    """Interleave question types: open, mcq, open, mcq, ... then whatever is left."""
    plan, o, m = [], int(n_open), int(n_mcq)
    while o > 0 or m > 0:
        if o > 0:
            plan.append("open"); o -= 1
        if m > 0:
            plan.append("mcq"); m -= 1
    return plan


_DIFFICULTY_INSTRUCTIONS = {
    "easy":   "Write a SIMPLE question that checks the learner knows the basic idea or definition.",
    "medium": "Write a question that checks the learner UNDERSTANDS the concept (why or how), not just recall.",
    "hard":   "Write a CHALLENGING question needing multi-step reasoning, a calculation, or comparing ideas.",
}

_QUESTION_RULES = (
    "Rules: the question must make sense on its own without seeing the material (never say "
    "'the passage', 'the text', 'the study' or 'the author'); test the underlying concept instead "
    "of copying a sentence from the material; end with a question mark."
)

_META_REFERENCE = re.compile(
    r"\b(the passage|the text|the author|the study|the material|the given (?:material|text|passage|document)|"
    r"the provided (?:material|text|passage|document)|according to the (?:given|provided|above))\b", re.I)

# "How does equation (3.3.49) show...", "Why does Remark 3.71 hold" -- the learner cannot see those labels.
_DOC_REF = re.compile(
    r"\b(?:equation|eq\.?|remark|theorem|lemma|corollary|proposition|definition|example|exercise|problem|figure|fig\.?|"
    r"table|section|chapter|algorithm|hypothesis|page)\s*\(?\s*\d[\d.\-]*\)?|\(\s*\d+(?:\.\d+)+\s*\)|\(H\d\)", re.I)

# Back-of-book index / table-of-contents text: "Forward difference 33 error 54 substitution 54, 59 Gaussian rules 86".
_INDEX_ENTRY = re.compile(r"[A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,4} \d{1,4}(?:, ?\d{1,4})*(?= [A-Za-z]|$)")
_NUM_THEN_WORD = re.compile(r"^\d{1,4}(?:\s*,\s*\d{1,4})*\s+[A-Za-z]")


def _chunk_usable(text: str) -> bool:
    """False for chunks that are not study material: table of contents, back-of-book index, page furniture.
    Questions are never generated from them (they stay searchable)."""
    words = text.split()
    if len(words) < 12:
        return False
    if sum(1 for w in words if re.search(r"[A-Za-z]", w)) / len(words) < 0.25:
        return False
    entries = _INDEX_ENTRY.findall(text)
    if len(entries) >= 4 and sum(len(e.split()) for e in entries) / len(words) >= 0.5:
        return False
    return True


def _mcq_options_ok(opts: List[str]) -> bool:
    """Reject option sets that are index debris: a mix of 'number word' fragments and plain phrases."""
    if any(re.match(r"^\d{1,4}\s*,\s*\d{1,4}", o) for o in opts):
        return False
    starts_num = sum(1 for o in opts if _NUM_THEN_WORD.match(o))
    return starts_num in (0, len(opts))              # "2 iterations / 3 iterations / ..." is fine; a mixture is not


_VAGUE_OPTION = re.compile(r"\b(all|none|both) of the (above|these|options)\b|\bnone of these\b|\ball the above\b", re.I)


def _tokens(t: str) -> set:
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def mcq_problems(question: str, opts: List[str], key_idx: int) -> List[str]:
    """Why an MCQ is unusable (empty list = fine). Pure function so it can be tested without a model.
    Catches the failure seen in the first Kaggle run: options such as '3.', '54, 59', 'Newton S Form'."""
    probs: List[str] = []
    if len(opts) != 4:
        return ["needs exactly 4 options"]
    if len({o.lower() for o in opts}) != 4:
        probs.append("duplicate options")
    if not _mcq_options_ok(opts):
        probs.append("index-like option fragments")
    for o in opts:
        words = o.split()
        if len(o) < 1 or not re.search(r"[A-Za-z0-9]", o):
            probs.append(f"empty/punctuation option {o!r}")
        elif len(words) > CFG["mcq_option_max_words"]:
            probs.append("option too long")
        if _VAGUE_OPTION.search(o):
            probs.append("'all/none of the above' option")
        if _garble_score(o) >= 2:
            probs.append(f"garbled option {o!r}")
    numeric = [bool(re.fullmatch(r"[-+]?[\d.,/ ^eE]+", o.strip())) for o in opts]
    if any(numeric) and not all(numeric):
        probs.append("mix of numeric and text options")
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = _tokens(opts[i]), _tokens(opts[j])
            if a and b and len(a & b) / len(a | b) > CFG["mcq_similarity_max"] and not all(numeric):
                probs.append("near-duplicate options")
    key = opts[key_idx].lower().strip(" .")
    if len(key) > 3 and key in question.lower():
        probs.append("question already contains the answer")
    return list(dict.fromkeys(probs))


class AITutorEngine:
    """
    Loads the base model + up to three named LoRA adapters ONCE, and
    switches the *active* adapter per call (`model.set_adapter(name)`).

    adapters_dir should contain `qa/`, `qgen/`, `eval/` sub-folders, each
    with an `adapter_model.safetensors`. Any missing adapter falls back to
    Groq (if configured).
    """

    def __init__(self, adapters_dir: Optional[str] = None, groq_api_key: Optional[str] = None):
        self.adapters_dir = pathlib.Path(adapters_dir) if adapters_dir else None
        self.groq_client = None
        if CFG["use_groq_fallback"]:
            key = groq_api_key or os.environ.get("GROQ_API_KEY")
            if key:
                from groq import Groq
                self.groq_client = Groq(api_key=key)

        self._vision_model = None
        self._vision_processor = None

        self.tokenizer = None
        self.model: Optional[PeftModel] = None
        self._loaded_adapters: List[str] = []

        self._sim_model: Optional[SentenceTransformer] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._reranker: Optional[CrossEncoder] = None

        self.index = None
        self.bm25 = None
        self.docs: List[Chunk] = []
        self.stop_words = set()

        self.topics: List[str] = []
        self.topic_chunks: Dict[str, List[int]] = {}
        self.doc_name = ""
        self.load_info: Dict[str, Any] = {}
        self._used_chunks: set = set()

        # Audit trail: which model/adapter actually served each task, and why generated questions were rejected.
        self.route_log: Counter = Counter()      # (task, "base" | adapter | "groq") -> calls
        self.gen_stats: Counter = Counter()      # (backend, qtype, outcome) -> count

        self.mastery = TopicMasteryTracker()

    # ── Lazy singletons ──────────────────────────────────────────────────

    @property
    def sim_model(self) -> SentenceTransformer:
        if self._sim_model is None:
            self._sim_model = SentenceTransformer(CFG["sim_model"], device=DEVICE)
        return self._sim_model

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(CFG["reranker_model"], device=DEVICE)
        return self._reranker

    # ── Model + adapter loading ──────────────────────────────────────────
    #
    # PEFT stores each adapter's LoRA sub-layers in an nn.ModuleDict keyed by
    # adapter name, and every nn.Module already has a built-in `.eval()`
    # method -- so naming an adapter "eval" collides on the SECOND adapter
    # loaded (`KeyError: attribute 'eval' already exists`). The folder on
    # disk stays named "eval"; only the internal PEFT-facing name changes.
    _PEFT_SAFE_NAME = {"eval": "evaluator"}

    @classmethod
    def _safe_name(cls, name: str) -> str:
        return cls._PEFT_SAFE_NAME.get(name, name)

    def _adapter_path(self, name: str) -> Optional[pathlib.Path]:
        if self.adapters_dir is None:
            return None
        p = self.adapters_dir / name
        return p if (p / "adapter_model.safetensors").exists() else None

    def load_model(self):
        if self.model is not None:
            return

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if USE_BF16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(CFG["base_model"], trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        base = load_causal_lm(CFG["base_model"], bnb_config,
                               torch.bfloat16 if USE_BF16 else torch.float16)

        first_path = None
        for name in ("qa", "qgen", "eval"):
            p = self._adapter_path(name)
            if p is not None:
                first_path = (name, p)
                break

        if first_path is None:
            raise RuntimeError(
                "No trained adapters found under adapters_dir -- check the path, "
                "or pass groq_api_key to run purely on Groq."
            )

        name, path = first_path
        self.model = PeftModel.from_pretrained(base, str(path), adapter_name=self._safe_name(name))
        self._loaded_adapters.append(self._safe_name(name))

        for name in ("qa", "qgen", "eval"):
            if self._safe_name(name) in self._loaded_adapters:
                continue
            p = self._adapter_path(name)
            if p is not None:
                self.model.load_adapter(str(p), adapter_name=self._safe_name(name))
                self._loaded_adapters.append(self._safe_name(name))

        self.model.eval()
        set_vision_generate_fn(self._vision_ocr)  # enables local vision OCR for scanned pages

    def _load_vision_model(self):
        """Lazy-loads Qwen2.5-VL-3B-Instruct in 4-bit, only on first scanned
        page encountered -- most documents have a real text layer and never
        need this, so it shouldn't cost VRAM unless actually used."""
        if self._vision_model is not None:
            return
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        kwargs = dict(quantization_config=bnb_config, device_map="auto", trust_remote_code=True)
        try:                                   # sdpa attention is memory-efficient; eager attention is what hit 100 GiB
            self._vision_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2.5-VL-3B-Instruct", attn_implementation="sdpa", **kwargs)
        except (TypeError, ValueError):
            self._vision_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2.5-VL-3B-Instruct", **kwargs)
        self._vision_processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True
        )

    def _vision_ocr(self, img: "Image.Image") -> str:
        self._load_vision_model()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": _OCR_PROMPT},
        ]}]
        text_prompt = self._vision_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._vision_processor(text=[text_prompt], images=[img], return_tensors="pt").to(
            self._vision_model.device
        )
        try:
            with torch.no_grad():
                out = self._vision_model.generate(**inputs, max_new_tokens=CFG["vision_max_new_tokens"], do_sample=False)
        except Exception:
            if DEVICE == "cuda":
                gc.collect(); torch.cuda.empty_cache()      # don't leave a failed allocation fragmenting the GPU
            raise
        result = self._vision_processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]
        return result.strip()

    def _gen_adapter(self, name: str) -> str:
        """Which adapter to use for question/reference generation -- see CFG["generation_backend"]."""
        return "base" if CFG["generation_backend"] == "base" else name

    @staticmethod
    def _sampling(temperature: float) -> Dict[str, Any]:
        return dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)

    def _generate(self, adapter: str, prompt: str, max_new_tokens: int, temperature: float = 0.7, task: str = "") -> str:
        """`task` is only for the audit trail (engine.route_log / the System tab): which model served what."""
        adapter = self._safe_name(adapter)
        task = task or "unlabelled"
        if adapter == "base" and self.model is not None:
            self.route_log[(task, "base")] += 1
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
            with torch.no_grad(), self.model.disable_adapter():   # pure base Qwen
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id,
                                          **self._sampling(temperature))
            return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if adapter in self._loaded_adapters and self.model is not None:
            self.route_log[(task, adapter)] += 1
            self.model.set_adapter(adapter)
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id,
                                          **self._sampling(temperature))
            return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        if self.groq_client is not None:                       # only if explicitly enabled AND a key was given
            self.route_log[(task, "groq")] += 1
            resp = self.groq_client.chat.completions.create(
                model=CFG["groq_model"], messages=[{"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=max_new_tokens)
            return resp.choices[0].message.content.strip()

        raise RuntimeError(f"Adapter '{adapter}' is not loaded and no hosted fallback is configured (by design).")

    def reset_session(self):
        """Fresh mastery tracker. ingest() calls this automatically so one document's
        scores / weak topics never bleed into the next document's report."""
        self.mastery = TopicMasteryTracker()
        self._used_chunks = set()

    # ── Ingestion + hybrid retrieval ─────────────────────────────────────

    @staticmethod
    def _dedupe(embeddings, threshold: float) -> List[int]:
        """Indices to keep: a chunk is dropped if it is (nearly) identical to an earlier one --
        e.g. the same exam paper or slide deck included twice in one PDF."""
        keep, buf, k = [], np.empty_like(embeddings), 0
        for i in range(len(embeddings)):
            if k and float(np.max(buf[:k] @ embeddings[i])) >= threshold:
                continue
            buf[k] = embeddings[i]
            k += 1
            keep.append(i)
        return keep

    def ingest(self, path: str) -> Dict[str, Any]:
        segments = load_segments(path)
        load_info = dict(LAST_LOAD_INFO)
        pieces, refs = [], []
        for seg_text, ref in segments:                     # chunk PER page / slide / sheet so every chunk knows where it came from
            for piece in split_text(seg_text, CFG["chunk_size"], CFG["chunk_overlap"]):
                pieces.append(piece)
                refs.append(ref)
        if not pieces:
            raise ValueError("No text could be extracted from this document.")
        source = pathlib.Path(path).name

        if self._embedder is None:
            self._embedder = SentenceTransformer(CFG["embedding_model"], device=DEVICE)
        embeddings = self._embedder.encode(
            pieces, normalize_embeddings=True, batch_size=32,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype("float32")

        keep = self._dedupe(embeddings, CFG["dedupe_threshold"])
        removed = len(pieces) - len(keep)
        pieces = [pieces[i] for i in keep]
        refs = [refs[i] for i in keep]
        embeddings = np.ascontiguousarray(embeddings[keep])

        self.reset_session()           # a new document starts a new quiz history
        self.doc_name = source
        self.docs = [Chunk(page_content=p, metadata={"source": source, "chunk_id": i, "ref": refs[i]})
                     for i, p in enumerate(pieces)]
        self.load_info = load_info
        self.index = faiss.IndexFlatIP(embeddings.shape[1])   # cosine == inner product on normalized vectors
        self.index.add(embeddings)

        self.stop_words = _load_stopwords()
        tokenized = [[w.lower() for w in d.page_content.split() if w.lower() not in self.stop_words] for d in self.docs]
        self.bm25 = BM25Okapi(tokenized)

        self._build_topics(embeddings)
        return {"source": source, "chunks": len(self.docs), "duplicates_removed": removed,
                "topics": {t: len(self.topic_chunks[t]) for t in self.topics},
                "segments": len(segments), "load_info": load_info,
                "ocr": dict(OCR_STATS), "refs_sample": list(dict.fromkeys(refs))[:6]}

    # ── Topics ───────────────────────────────────────────────────────────
    # A topic is a cluster of similar chunks, named by the base model (keyword fallback). Knowing the
    # topic of every chunk BEFORE a question is generated is what makes per-topic mastery, "weak topic"
    # detection and targeted practice possible.

    def _build_topics(self, embeddings):
        n = len(self.docs)
        self.topics, self.topic_chunks = [], {}
        try:
            if n < 4:
                groups = [list(range(n))]
            else:
                from sklearn.cluster import KMeans
                k = min(n, max(2, min(CFG["max_topics"], int(round((n / 2) ** 0.5)))))
                labels = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(embeddings)
                groups = [[i for i in range(n) if labels[i] == c] for c in range(k)]
                groups = [g for g in groups if g]
        except Exception as e:
            print(f"[topics] clustering failed ({type(e).__name__}: {e}) -- treating the document as ONE topic")
            groups = [list(range(n))]
        groups.sort(key=len, reverse=True)

        used = set()
        for gi, members in enumerate(groups, 1):
            centroid = embeddings[members].mean(axis=0)
            order = sorted(members, key=lambda i: -float(embeddings[i] @ centroid))
            texts = [self.docs[i].page_content for i in order[:3]]
            label = self._label_topic(texts) or self._keyword_label(texts) or f"Topic {gi}"
            base, suffix = label, 2
            while label.lower() in used:
                label = f"{base} ({suffix})"
                suffix += 1
            used.add(label.lower())
            for i in members:
                self.docs[i].metadata["topic"] = label
            self.topics.append(label)
            self.topic_chunks[label] = members

    def _label_topic(self, texts: List[str]) -> Optional[str]:
        if self.model is None:
            return None
        prompt = (
            "<|im_start|>system\nYou name study topics. Reply with ONLY a 2-4 word topic name in Title Case "
            "(for example: Bisection Method). No punctuation, no explanation.<|im_end|>\n"
            "<|im_start|>user\nPassages from a document:\n" + "\n---\n".join(t[:500] for t in texts[:3]) +
            "\n\nTopic name:<|im_end|>\n<|im_start|>assistant\n"
        )
        try:
            raw = self._generate("base", prompt, 14, temperature=0.0, task="topic_label")
        except Exception:
            return None
        line = raw.strip().splitlines()[0] if raw.strip() else ""
        label = re.sub(r"[^A-Za-z0-9 \-+/&']", "", line).strip(" -")
        label = re.sub(r"\bS\b", "'s", label).replace(" 's", "'s")      # "Newton S Form" -> "Newton's Form"
        label = re.sub(r"^(topic( name)?|title)\s*[:\-]?\s*", "", label, flags=re.I).strip()
        if not 1 <= len(label.split()) <= 6 or len(label) < 4 or _garble_score(label) >= 2:
            return None
        if label.lower() in {"general", "document", "text", "passage", "unknown", "none", "mathematics", "study material"}:
            return None
        return label if any(c.isupper() for c in label) else label.title()

    def _keyword_label(self, texts: List[str]) -> Optional[str]:
        stop = self.stop_words or _load_stopwords()
        words = [w for w in re.findall(r"[A-Za-z]{4,}", " ".join(texts).lower()) if w not in stop]
        top = [w for w, _ in Counter(words).most_common(2)]
        return " ".join(top).title() if top else None

    def retrieve(self, query: str, k_final: int = None) -> List[Chunk]:
        if self.index is None or not self.docs:
            raise RuntimeError("Call ingest(path) before retrieving.")
        k_final = k_final or CFG["top_k_rerank"]

        q_emb = self._embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        _, dense_idx = self.index.search(q_emb, min(CFG["top_k_dense"], len(self.docs)))
        dense_ids = [int(i) for i in dense_idx[0] if i != -1]

        q_tokens = [w.lower() for w in query.split() if w.lower() not in self.stop_words]
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_ids = [int(i) for i in np.argsort(bm25_scores)[::-1][:CFG["top_k_bm25"]]]

        seen, merged = set(), []
        for i in dense_ids + bm25_ids:
            key = self.docs[i].page_content[:100]
            if key not in seen:
                seen.add(key)
                merged.append(i)

        scores = self.reranker.predict([[query, self.docs[i].page_content] for i in merged])
        ranked = sorted(zip(scores, merged), key=lambda x: x[0], reverse=True)
        return [self.docs[i] for _, i in ranked[:k_final]]

    # ── QA ────────────────────────────────────────────────────────────
    #
    # NOTE: ask() deliberately does NOT use the fine-tuned "qa" adapter.
    # That adapter was trained on SQuAD/MS MARCO -- short EXTRACTIVE spans,
    # not explanations. Narrow fine-tuning on that task actively suppresses
    # Qwen's own pretrained ability to write a structured, multi-part
    # explanation (confirmed: adapter answers came back noticeably worse
    # than the base/Groq model on the exact same conceptual questions).
    # _generate_general() prefers Groq (70B, strong general knowledge, no
    # narrow-task bias) and falls back to the BASE model with adapters
    # disabled -- the "qa" adapter is reserved for generate_open_question()'s
    # internal reference-answer step, where a short grounded span is fine.

    def _generate_general(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        if self.groq_client is not None:
            self.route_log[("ask", "groq")] += 1
            resp = self.groq_client.chat.completions.create(
                model=CFG["groq_model"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.5,
                max_tokens=max_new_tokens,
            )
            return resp.choices[0].message.content.strip()

        if self.model is not None:
            self.route_log[("ask", "base")] += 1
            prompt = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
            with torch.no_grad(), self.model.disable_adapter():  # pure base Qwen, no narrow-task adapter
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=0.6, top_p=0.9, pad_token_id=self.tokenizer.eos_token_id,
                )
            return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        raise RuntimeError("No generation path available -- load_model() first, or configure GROQ_API_KEY.")

    def ask(self, query: str) -> Dict[str, Any]:
        docs = self.retrieve(query)
        context = "\n\n".join(d.page_content for d in docs)[:2500]
        system_prompt = (
            "You are an expert tutor. Ground your answer primarily in the provided document "
            "context. If the context is thin or the question needs broader explanation, you may "
            "supplement with your own general knowledge -- say so briefly where you do. "
            "Structure the answer clearly: start with a one-line definition, then a 'How it "
            "works' section if it's a method or process (numbered steps), and note any relevant "
            "trade-offs or caveats. If the question involves a calculation, show each step and "
            "the final value. Keep it readable, not just technically correct."
        )
        user_prompt = f"Document context:\n{context}\n\nQuestion: {query}"
        answer = self._generate_general(system_prompt, user_prompt, CFG["max_new_tokens_qa"] * 2)
        topics = list(dict.fromkeys(d.metadata["topic"] for d in docs if d.metadata.get("topic")))
        return {
            "answer": answer, "context": context, "sources": [d.metadata for d in docs],
            "source_file": self.doc_name, "chunk_ids": [d.metadata.get("chunk_id", -1) for d in docs],
            "refs": list(dict.fromkeys(d.metadata.get("ref", "") for d in docs if d.metadata.get("ref"))),
            "topics": topics, "retrieval": "FAISS + BM25 + cross-encoder rerank",
        }

    # ── Question generation (difficulty-aware, one question at a time) ──────

    def generate_open_question(self, chunk: str, difficulty: str = "medium") -> Optional[Question]:
        instruction = _DIFFICULTY_INSTRUCTIONS.get(difficulty, _DIFFICULTY_INSTRUCTIONS["medium"])
        prompt = (
            f"<|im_start|>system\nYou are an expert teacher writing exam questions. {instruction} "
            f"{_QUESTION_RULES} Output ONLY the question.<|im_end|>\n"
            f"<|im_start|>user\nStudy material:\n{chunk[:1200]}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        q_text = self._generate(self._gen_adapter("qgen"), prompt, CFG["max_new_tokens_qgen"], task="question_open").replace("\n", " ").strip()
        if "?" not in q_text:
            self.gen_stats[("open", "rejected", "not a question")] += 1
            return None                      # fragments like "The true value of 3.14 is" are not questions
        q_text = q_text.split("?")[0].strip() + "?"
        if len(q_text.split()) < 4 or _META_REFERENCE.search(q_text):
            return None

        ans_prompt = (
            f"<|im_start|>system\nYou are an expert tutor. Answer the question in 2-3 sentences. "
            f"Use the study material first, and your own subject knowledge to make the answer "
            f"complete and correct. For a calculation give the key steps and the final value."
            f"<|im_end|>\n"
            f"<|im_start|>user\nStudy material:\n{chunk[:1200]}\n\nQuestion: {q_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        answer = self._generate(self._gen_adapter("qa"), ans_prompt, 160, temperature=0.3, task="reference_answer")
        if len(answer.split()) < 3:
            return None
        self.gen_stats[("open", "accepted", "")] += 1
        return Question(qtype="open", text=q_text, correct_answer=answer,
                         context_chunk=chunk[:300], topic_hint=q_text[:50], difficulty=difficulty)

    def generate_mcq(self, chunk: str, difficulty: str = "medium") -> Optional[Question]:
        instruction = _DIFFICULTY_INSTRUCTIONS.get(difficulty, _DIFFICULTY_INSTRUCTIONS["medium"])
        prompt = (
            f"<|im_start|>system\nYou are an expert teacher writing multiple-choice questions. {instruction} "
            f"{_QUESTION_RULES} Give exactly 4 plausible, distinct options with exactly ONE correct. "
            f'Output JSON only: {{"question":"...","options":["A. ...","B. ...","C. ...","D. ..."],'
            f'"correct":"A","explanation":"one sentence on why that option is right"}}'
            f"<|im_end|>\n"
            f"<|im_start|>user\nStudy material:\n{chunk[:1200]}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        raw = self._generate(self._gen_adapter("qgen"), prompt, CFG["max_new_tokens_mcq"], task="question_mcq")
        data = self._parse_json(raw)
        if not data or not all(k in data for k in ("question", "options", "correct")):
            return None
        if not isinstance(data["options"], list) or len(data["options"]) != 4:
            return None
        q_text = str(data["question"]).strip()
        if len(q_text.split()) < 4 or _META_REFERENCE.search(q_text):
            return None

        # Re-label A-D ourselves so the answer key can't depend on how the model formatted options.
        opts = [re.sub(r"^\s*[A-Da-d][\.\)\:]\s*", "", str(o)).strip() for o in data["options"]]
        letter = str(data["correct"]).strip().upper()[:1]
        if not letter or letter not in "ABCD":
            self.gen_stats[("mcq", "rejected", "bad key letter")] += 1
            return None                      # was: silently defaulted to option A
        problems = mcq_problems(q_text, opts, "ABCD".index(letter))
        if problems:
            self.gen_stats[("mcq", "rejected", problems[0])] += 1
            return None
        # Models put the right answer first/at A far too often: shuffle, and track the key by VALUE.
        key_text = opts["ABCD".index(letter)]
        random.shuffle(opts)
        key_idx = opts.index(key_text)
        labeled = [f"{'ABCD'[i]}. {o}" for i, o in enumerate(opts)]
        if CFG["verify_mcq"] and self.model is not None:
            chosen = self._answer_mcq(chunk, q_text, labeled)
            if chosen is not None and chosen != "ABCD"[key_idx]:
                self.gen_stats[("mcq", "rejected", "verifier disagrees with key")] += 1
                return None
            self.gen_stats[("mcq", "verified" if chosen else "unverified", "")] += 1
        self.gen_stats[("mcq", "accepted", "")] += 1
        return Question(qtype="mcq", text=q_text, options=labeled, correct_answer=labeled[key_idx],
                         context_chunk=chunk[:300], topic_hint=q_text[:60], difficulty=difficulty,
                         explanation=str(data.get("explanation", "")).strip())

    def _answer_mcq(self, chunk: str, q_text: str, labeled: List[str]) -> Optional[str]:
        """Independent second opinion: the base model answers the MCQ WITHOUT seeing the key."""
        prompt = (
            "<|im_start|>system\nAnswer the multiple-choice question using the study material and your own subject "
            "knowledge. Reply with ONLY the letter A, B, C or D.<|im_end|>\n"
            f"<|im_start|>user\nStudy material:\n{chunk[:1200]}\n\nQuestion: {q_text}\n" + "\n".join(labeled) +
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        try:
            raw = self._generate("base", prompt, 4, temperature=0.0, task="mcq_verify")
        except Exception:
            return None
        m = re.search(r"\b([ABCD])\b", raw.upper())
        return m.group(1) if m else None

    def pick_topic(self, candidates: Optional[List[str]] = None,
                   asked_topics: Optional[List[str]] = None) -> Optional[str]:
        """Spread questions across topics: fewest-asked first, then the lowest mastery."""
        cands = [t for t in (candidates or self.topics) if t in self.topic_chunks] or list(self.topics)
        if not cands:
            return None
        counts = Counter(asked_topics or [])

        def key(t):
            m = self.mastery.mastery(t) if t in self.mastery.history else 0.5
            return (counts[t], m, random.random())
        return min(cands, key=key)

    def generate_question(self, qtype: str, difficulty: Optional[str] = None, topic: Optional[str] = None,
                          asked: Optional[List[Question]] = None, tries: int = 8) -> Optional[Question]:
        """One question of `qtype` from `topic` (or anywhere). `difficulty=None` means adaptive: decided
        now from the learner's recent answers and this topic's mastery."""
        if not self.docs:
            raise RuntimeError("Call ingest(path) before generating questions.")
        pool = list(self.topic_chunks.get(topic, [])) if topic else []
        if not pool:
            pool = list(range(len(self.docs)))
        random.shuffle(pool)
        pool = [i for i in pool if len(self.docs[i].page_content.split()) >= 8] or pool
        pool.sort(key=lambda i: i in self._used_chunks)          # unused chunks first (stable sort)
        gen = self.generate_open_question if qtype == "open" else self.generate_mcq
        for i in pool[:tries]:
            chunk = self.docs[i]
            diff = difficulty or self.mastery.effective_difficulty(chunk.metadata.get("topic"))
            q = gen(chunk.page_content, diff)
            if q is None:
                continue
            if asked and self._is_duplicate(q, asked):
                continue
            q.topic = chunk.metadata.get("topic", "")
            q.topic_hint = q.topic or q.topic_hint
            q.source_chunk = chunk.metadata.get("chunk_id", i)
            q.source_ref = chunk.metadata.get("ref", "")
            self._used_chunks.add(i)
            return q
        return None

    def generate_quiz(self, n_open: int = 3, n_mcq: int = 2, difficulty: Optional[str] = None) -> List[Question]:
        """Non-interactive helper (used by the sanity/A-B cells). The app itself asks one question at a
        time through AdaptiveQuizOrchestrator so difficulty can change after every answer."""
        if not self.docs:
            raise RuntimeError("Call ingest(path) before generating a quiz.")
        quiz: List[Question] = []
        topics_asked: List[str] = []
        for qtype in make_plan(n_open, n_mcq):
            q = self.generate_question(qtype, difficulty, self.pick_topic(asked_topics=topics_asked), asked=quiz)
            if q:
                quiz.append(q)
                topics_asked.append(q.topic)
        return quiz

    def _is_duplicate(self, new_q: Question, existing: List[Question]) -> bool:
        if not existing:
            return False
        new_emb = self.sim_model.encode(new_q.text, convert_to_tensor=True)
        for q in existing:
            old_emb = self.sim_model.encode(q.text, convert_to_tensor=True)
            if util.cos_sim(new_emb, old_emb).item() > 0.85:
                return True
        return False

    @staticmethod
    def _parse_json(raw: str) -> Optional[dict]:
        try:
            return json.loads(raw)
        except Exception:
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    return None
        return None

    # ── Evaluation ────────────────────────────────────────────────────
    #
    # Open answers are scored by three independent signals:
    #   semantic   - embedding similarity to the reference answer
    #   keyword    - share of the reference's key terms AND numbers found in the answer
    #                (numbers match within CFG["num_rel_tol"], so "3.14" matches 3.1428571)
    #   judge      - the base model marking by meaning (CFG["judge_with_base"])
    # combined = 50% (0.6 semantic + 0.4 keyword) + 50% judge. "confidence" is how closely those
    # signals agree -- it says nothing about whether the REFERENCE answer is itself correct.

    def _concept_check(self, reference: str, answer: str, question_text: str = ""):
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        stop = self.stop_words or _load_stopwords()

        def words(t):
            return [w.lower() for w in re.findall(r"[A-Za-z]+", t)]

        ans_stems = {stemmer.stem(w) for w in words(answer)}
        seen, ref_terms = set(), []
        for w in words(reference):
            if len(w) > 2 and w not in stop:
                st = stemmer.stem(w)
                if st not in seen:
                    seen.add(st)
                    ref_terms.append((w, st))
        matched = [w for w, st in ref_terms if st in ans_stems]
        missed = [w for w, st in ref_terms if st not in ans_stems]
        word_score = len(matched) / len(ref_terms) if ref_terms else 1.0

        # Required numbers = numbers in the reference that are NOT just the question's own data (a student
        # shouldn't lose marks for not repeating "3.1428571" from the question), de-duplicated.
        given = _numbers(question_text)
        ref_nums: List[float] = []
        for n in _numbers(reference):
            if not any(_close(n, g) for g in given) and not any(_close(n, r) for r in ref_nums):
                ref_nums.append(n)
        ans_nums = _numbers(answer)
        self._last_numbers = (len(ref_nums), 0)
        if ref_nums:
            hit = [n for n in ref_nums if any(_close(n, a) for a in ans_nums)]
            miss = [n for n in ref_nums if n not in hit]
            self._last_numbers = (len(ref_nums), len(hit))
            matched += [f"{n:.8g}" for n in hit]
            missed += [f"{n:.8g}" for n in miss]
            return 0.5 * word_score + 0.5 * (len(hit) / len(ref_nums)), matched, missed
        return word_score, matched, missed

    def _judge_with_base(self, question: Question, student_answer: str):
        """Marks by MEANING using the base model's own subject knowledge. Returns
        (score 0-1, feedback, tip) or None if the reply can't be parsed."""
        prompt = (
            "<|im_start|>system\nYou are a fair teacher marking a student's answer. Compare it with "
            "the reference answer for MEANING, not wording: a correct answer in different words gets "
            "full credit; a partly correct answer gets partial credit. For numerical answers the "
            "numbers must be right. Output JSON only: "
            '{"score": <number from 0.0 to 1.0>, "feedback": "<one or two sentences: what was right, '
            'what is missing>", "tip": "<one short sentence starting with Next time,>"}<|im_end|>\n'
            f"<|im_start|>user\nQuestion: {question.text}\nReference answer: {question.correct_answer}\n"
            f"Student answer: {student_answer}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        parsed = self._parse_json(self._generate("base", prompt, CFG["max_new_tokens_eval"], temperature=0.1, task="judge"))
        if not parsed or "score" not in parsed:
            return None
        try:
            score = max(0.0, min(1.0, float(parsed["score"])))
        except (TypeError, ValueError):
            return None
        return score, str(parsed.get("feedback", "")).strip(), str(parsed.get("tip", "")).strip()

    def _judge_with_adapter(self, question: Question, student_answer: str):
        """Legacy path (CFG["judge_with_base"] = False): the fine-tuned eval adapter. Its feedback is
        often a memorised training template, in which case it is ignored."""
        prompt = (
            f"<|im_start|>system\nYou are a strict but fair AI evaluator. Score the student's "
            f'answer from 0.0 to 1.0. Output JSON only: '
            f'{{"score": 0.0-1.0, "correct": true/false, "feedback": "..."}}<|im_end|>\n'
            f"<|im_start|>user\nQuestion: {question.text}\nReference: {question.correct_answer}\n"
            f"Student answer: {student_answer}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        parsed = self._parse_json(self._generate("eval", prompt, CFG["max_new_tokens_eval"], temperature=0.2, task="judge"))
        if not parsed or "score" not in parsed or "feedback" not in parsed:
            return None
        if self._is_templated_feedback(str(parsed["feedback"])):
            return None
        try:
            return max(0.0, min(1.0, float(parsed["score"]))), str(parsed["feedback"]), ""
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _is_templated_feedback(feedback: str) -> bool:
        text = feedback.strip()
        return text == "Correct and complete answer." or text.startswith("Incorrect. The correct answer is:")

    def _finish(self, q: Question, topic: str, before: Optional[float], sem: float, kw: float, combined: float,
                correct: bool, feedback: str, matched: List[str], missed: List[str], confidence: float,
                verdict: str, tip: str) -> EvalResult:
        self.mastery.record(topic, combined, correct, qtype=q.qtype, confidence=confidence,
                            verdict=verdict, difficulty=q.difficulty)
        after = self.mastery.mastery(topic)
        weakness = ""
        if after <= CFG["weak_threshold"]:
            weakness = topic
        elif missed and not correct:
            weakness = f"{topic} - " + ", ".join(missed[:3])
        return EvalResult(
            semantic_score=round(sem, 4), keyword_score=round(kw, 4), combined=round(combined, 4),
            correct=correct, feedback=feedback, missed_keywords=missed[:6], confidence=round(confidence, 2),
            verdict=verdict, matched_keywords=matched[:8], tip=tip, topic=topic, difficulty=q.difficulty,
            mastery_before=None if before is None else round(before, 3), mastery_after=round(after, 3),
            next_difficulty=self.mastery.effective_difficulty(topic), weakness=weakness,
        )

    def evaluate(self, question: Question, student_answer: str) -> EvalResult:
        topic = question.topic or question.topic_hint or "General"
        answer = student_answer.strip()
        before = self.mastery.mastery(topic) if topic in self.mastery.history else None

        if question.qtype == "mcq":
            ok = answer.upper()[:1] == question.correct_answer.strip().upper()[:1]
            expl = f" {question.explanation}" if question.explanation else ""
            feedback = ("Correct." + expl) if ok else (f"The right answer is {question.correct_answer}." + expl)
            score = 1.0 if ok else 0.0
            return self._finish(question, topic, before, score, score, score, ok, feedback, [], [], 1.0,
                                "CORRECT" if ok else "INCORRECT", "")

        if len(answer.split()) < 2:
            return self._finish(question, topic, before, 0.0, 0.0, 0.0, False,
                                "Answer too short -- try explaining in a sentence or two.", [], [], 0.0,
                                "NEEDS IMPROVEMENT", "")

        emb = self.sim_model.encode([question.correct_answer, answer], convert_to_tensor=True)
        sem = max(0.0, min(1.0, float(util.cos_sim(emb[0], emb[1]).item())))
        kw, matched, missed = self._concept_check(question.correct_answer, answer, question.text)
        lexical = CFG["sem_weight"] * sem + CFG["kw_weight"] * kw

        try:
            judged = (self._judge_with_base if CFG["judge_with_base"] else self._judge_with_adapter)(question, answer)
        except Exception as e:              # no model / OOM: still mark the answer from the lexical scorers
            print(f"[evaluate] LLM judge unavailable ({type(e).__name__}); scoring with semantic+keyword only")
            judged = None
        if judged is not None:
            judge_score, feedback, tip = judged
            combined = 0.5 * lexical + 0.5 * judge_score
            confidence = 1.0 - abs(lexical - judge_score)
        else:
            feedback, tip, combined = "", "", lexical
            confidence = 1.0 - abs(sem - kw)
        combined = max(0.0, min(1.0, combined))
        confidence = max(0.0, min(1.0, confidence))
        n_req, n_hit = getattr(self, "_last_numbers", (0, 0))
        if n_req and n_hit == 0:
            # A numerical question whose required value(s) the student did not give cannot be CORRECT, however
            # well the wording matches the reference (semantic similarity cannot tell 1.5 from 2.5).
            combined = min(combined, CFG["partial_threshold"] - 0.01)
            tip = tip or "Next time, check the final numerical value."
        if not feedback:
            feedback = (f"Covered: {', '.join(matched[:5]) or 'nothing yet'}. "
                        f"Missing: {', '.join(missed[:5]) or 'nothing'}.")
        if not tip and missed:
            tip = "Next time, mention: " + ", ".join(missed[:3]) + "."

        if combined >= CFG["correct_threshold"]:
            verdict = "CORRECT"
        elif combined >= CFG["partial_threshold"]:
            verdict = "PARTIALLY CORRECT"
        else:
            verdict = "NEEDS IMPROVEMENT"
        return self._finish(question, topic, before, sem, kw, combined, verdict == "CORRECT", feedback,
                            matched, missed, confidence, verdict, tip)

    # ── Audit: what is actually running (verification items from the review) ───────

    # The policy: which model does each task, and why.
    ROUTING_POLICY = {
        "ask":              ("base",      "needs fluent multi-part explanations; the SQuAD/MARCO adapter only writes short spans"),
        "question_open":    ("base|qgen", "CFG['generation_backend'] decides; 'base' by default"),
        "question_mcq":     ("base|qgen", "CFG['generation_backend'] decides; 'base' by default"),
        "reference_answer": ("base|qa",   "CFG['generation_backend'] decides; 'base' by default"),
        "mcq_verify":       ("base",      "independent second opinion on every MCQ key"),
        "judge":            ("base",      "CFG['judge_with_base']; the eval adapter is used only when that is False"),
        "topic_label":      ("base",      "names topic clusters"),
        "ocr":              ("Qwen2.5-VL-3B (local) -> Tesseract", "scanned pages and garbled math text"),
        "scoring":          ("MiniLM + keyword/number code", "no LLM"),
    }

    def adapter_info(self) -> Dict[str, Any]:
        """Evidence that the fine-tuned adapters exist and are real LoRA weights (not an empty folder)."""
        info: Dict[str, Any] = {}
        for name in ("qa", "qgen", "eval"):
            p = self._adapter_path(name)
            if p is None:
                info[name] = {"found": False}
                continue
            cfg = {}
            try:
                cfg = json.loads((p / "adapter_config.json").read_text())
            except Exception:
                pass
            info[name] = {"found": True, "path": str(p),
                          "size_mb": round((p / "adapter_model.safetensors").stat().st_size / 1e6, 1),
                          "rank": cfg.get("r"), "alpha": cfg.get("lora_alpha"),
                          "target_modules": sorted(cfg.get("target_modules", []))[:8],
                          "base_model": cfg.get("base_model_name_or_path"),
                          "loaded_in_engine": self._safe_name(name) in self._loaded_adapters}
        return info

    def audit(self) -> Dict[str, Any]:
        keys_present = [k for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY") if os.environ.get(k)]
        routed = {}
        for (task, who), n in self.route_log.items():
            routed.setdefault(task, {})[who] = n
        return {
            "no_api": {"hosted_fallback_enabled": bool(CFG["use_groq_fallback"]),
                       "hosted_client_active": self.groq_client is not None,
                       "api_keys_in_environment_ignored": keys_present,
                       "verdict": "NO hosted API is used" if self.groq_client is None else "A hosted API IS active"},
            "model_loaded": self.model is not None, "base_model": CFG["base_model"],
            "adapters": self.adapter_info(),
            "policy": self.ROUTING_POLICY,
            "generation_backend": CFG["generation_backend"], "judge_with_base": CFG["judge_with_base"],
            "calls_by_task": routed,
            "question_generation": {f"{a}/{b}" + (f": {c}" if c else ""): n for (a, b, c), n in sorted(self.gen_stats.items())},
            "ocr": dict(OCR_STATS), "vision_disabled": _VISION_DISABLED,
            "document": {"name": self.doc_name, "chunks": len(self.docs), "topics": len(self.topics),
                         "load_info": self.load_info},
        }

    # ── Reports + recommendations ──────────────────────────────────────

    def recommend_next_session(self) -> Dict[str, Any]:
        s = self.mastery.summary()
        weak = self.mastery.weak_topics()
        strong = self.mastery.strong_topics()
        mid = sorted((t for t in s if t not in weak and t not in strong), key=lambda t: s[t]["mastery"])
        fresh = [t for t in self.topics if t not in s]
        plan: List[Dict[str, Any]] = []
        lines: List[str] = []
        for t in weak[:3]:
            plan += [{"qtype": "open", "topic": t}, {"qtype": "mcq", "topic": t}]
            lines.append(f"2 revision questions on {t} (starting easy)")
        for t in mid[:2]:
            plan += [{"qtype": "open", "topic": t}, {"qtype": "mcq", "topic": t}]
            lines.append(f"2 questions on {t}")
        for t in strong[:2]:
            plan.append({"qtype": "open", "topic": t})
            lines.append(f"1 challenge question on {t}")
        for t in fresh[:2]:
            plan.append({"qtype": "mcq", "topic": t})
        if fresh[:2]:
            lines.append("1 question each on topics you haven't tried: " + ", ".join(fresh[:2]))
        if not lines:
            lines = ["Take a first quiz to build your mastery map."]
        return {"lines": lines, "plan": plan[:8]}

    def session_report(self) -> Dict[str, Any]:
        log = self.mastery.log
        total = len(log)
        correct = sum(1 for e in log if e["verdict"] == "CORRECT")
        partial = sum(1 for e in log if e["verdict"] == "PARTIALLY CORRECT")
        scores = [e["score"] for e in log]
        confs = [e["confidence"] for e in log if e["confidence"] is not None]
        summary = self.mastery.summary()
        n_att = sum(v["attempts"] for v in summary.values())
        overall = (sum(v["mastery"] * v["attempts"] for v in summary.values()) / n_att) if n_att else None
        return {
            "document": self.doc_name,
            "total_attempts": total, "correct": correct, "partial": partial,
            "incorrect": total - correct - partial,
            "average_score": round(sum(scores) / total, 4) if total else 0.0,
            "average_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
            "composition": {"open": sum(1 for e in log if e["qtype"] == "open"),
                            "mcq": sum(1 for e in log if e["qtype"] == "mcq")},
            "current_difficulty": self.mastery.get_next_difficulty(),
            "topics": summary,
            "strong_topics": self.mastery.strong_topics(),
            "weak_topics": self.mastery.weak_topics(),
            "overall_mastery": overall,
            "recommendation": self.recommend_next_session(),
        }
