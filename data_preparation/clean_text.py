"""Clean and quality-flag extracted page-level text for Canto 1, Volume 1.

Reads intermediate JSONL (pages.jsonl) produced by extract_text.py (or falls back
to pages/page_XXXX.txt), normalizes Unicode and line-break hyphenations, extracts
and removes running headers/footers, and FLAGS (never silently removes) any OCR
or script anomalies such as stray non-Devanagari characters inside verses.

Output:
    data/processed/canto_01/volume_01/cleaned_pages.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

DEFAULT_INPUT_JSONL = Path("data/processed/canto_01/volume_01/pages.jsonl")
DEFAULT_PAGES_DIR = Path("data/processed/canto_01/volume_01/pages")
DEFAULT_OUTPUT_JSONL = Path("data/processed/canto_01/volume_01/cleaned_pages.jsonl")

IAST_CHARS = set("āīūṛṝḷḹṃṁḥśṣṇṭḍñṅĀĪŪṚṜḶḸṂṀḤŚṢṆṬḌÑṄ")
ALLOWED_EXTRA_PUNCT = set("—–-’‘“”\"'()[]{}:;,.!?/*•·|¦&+=%$#@~`<>\\^_©®™ \t\r\n\u2002\u2003\u2009\u200c\u200d")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Running header / footer patterns observed on 1972 Srimad-Bhagavatam pages
HEADER_EVEN_RE = re.compile(
    r"^\s*(\d{1,3})\s+(?:Śrīmad-?Bhāgavatam|Srimad-?Bhagavatam|Preface|Introduction)(?:\s+\[[^\]]*\]?)?\s*$",
    re.IGNORECASE,
)
HEADER_ODD_RE = re.compile(
    r"^\s*(?:Text\s+\d+(?:-\d+)?\]?\s+)?(?:Questions by the Sages|Divinity and Divine Service|[A-Z][A-Za-zāīūṛśṣṇṭḍṁḥ' ,-]{3,45})\s+(\d{1,3})\s*$",
)
STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*(\d{1,3})\s*$")
STANDALONE_ROMAN_RE = re.compile(r"^\s*([ivxlc]{1,6})\s*$", re.IGNORECASE)
BRACKET_CANTO_RE = re.compile(r"^\s*\[?Canto\s+\d+\s*,\s*Ch\.?\s+\d+\]?\s*$", re.IGNORECASE)
HEADER_TEXT_NUM_RE = re.compile(r"^\s*Text\s+\d+(?:\s*[-–]\s*\d+)?\]\s*$", re.IGNORECASE)


def is_devanagari(ch: str) -> bool:
    code = ord(ch)
    return 0x0900 <= code <= 0x097F or 0xA8E0 <= code <= 0xA8FF or 0x1CD0 <= code <= 0x1CFF


def is_allowed_char(ch: str) -> bool:
    code = ord(ch)
    if code < 128:
        return True
    if is_devanagari(ch):
        return True
    if ch in IAST_CHARS or ch in ALLOWED_EXTRA_PUNCT:
        return True
    # Allow Latin-1/Extended letters (e.g. é, ñ, ü, ā, etc.) and combining diacritics
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Mc") and code < 0x0370:
        return True
    if 0x00C0 <= code <= 0x024F:
        return True
    return False


def find_unexpected_chars(text: str) -> list[dict]:
    """Identify stray non-Devanagari/non-Latin-IAST characters (e.g., Arabic ي)."""
    found: dict[str, dict] = {}
    for ch in text:
        if is_allowed_char(ch):
            continue
        if ch not in found:
            found[ch] = {
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "name": unicodedata.name(ch, "UNKNOWN"),
                "count": 0,
            }
        found[ch]["count"] += 1
    return list(found.values())


def strip_running_headers_footers(text: str) -> tuple[str, int | str | None, list[str]]:
    """Strip top/bottom running headers & page numbers while capturing printed_page."""
    lines = text.splitlines()
    removed: list[str] = []
    printed_page: int | str | None = None

    # Inspect up to 2 non-empty leading lines
    start = 0
    checked_top = 0
    while start < len(lines) and checked_top < 2:
        ln = lines[start].strip()
        if not ln:
            start += 1
            continue
        m_even = HEADER_EVEN_RE.match(ln)
        if m_even:
            if printed_page is None:
                printed_page = int(m_even.group(1))
            removed.append(ln)
            start += 1
            checked_top += 1
            continue
        if BRACKET_CANTO_RE.match(ln) or HEADER_TEXT_NUM_RE.match(ln):
            removed.append(ln)
            start += 1
            checked_top += 1
            continue
        # Odd-page running header only if line ends with a page number and starts with "Text X]" or short title
        if ln.lower().startswith("text ") and "]" in ln:
            m_num = re.search(r"(\d{1,3})\s*$", ln)
            if m_num and printed_page is None:
                printed_page = int(m_num.group(1))
            removed.append(ln)
            start += 1
            checked_top += 1
            continue
        break

    # Inspect up to 2 non-empty trailing lines
    end = len(lines)
    checked_bot = 0
    while end > start and checked_bot < 2:
        ln = lines[end - 1].strip()
        if not ln:
            end -= 1
            continue
        m_pg = STANDALONE_PAGE_NUM_RE.match(ln)
        if m_pg:
            if printed_page is None:
                printed_page = int(m_pg.group(1))
            removed.append(ln)
            end -= 1
            checked_bot += 1
            continue
        m_rom = STANDALONE_ROMAN_RE.match(ln)
        if m_rom and len(ln) <= 5:
            if printed_page is None:
                printed_page = ln.lower()
            removed.append(ln)
            end -= 1
            checked_bot += 1
            continue
        break

    cleaned = "\n".join(lines[start:end]).strip()
    return cleaned, printed_page, removed


def rejoin_line_break_hyphens(text: str) -> tuple[str, int]:
    """Rejoin ordinary English words split across lines with trailing hyphens.

    Conservative rule: only joins when the previous chunk ends with [a-z]{2,}-
    and the next line begins with [a-z]{2,}, skipping obvious Sanskrit/compound
    prefixes like 'Bhagavad-', 'Śrīmad-', 'sri-', 'mahā-'.
    """
    keep_prefixes = {
        "bhagavad", "srimad", "śrīmad", "mahā", "maha", "para", "ātma",
        "atma", "tri", "sva", "ādi", "adi", "viśva", "karma", "bhakti",
        "jñāna", "yoga", "rāja", "brahma", "kṛṣṇa", "viṣṇu", "hari",
        "non", "self", "all", "well", "semi", "anti", "co", "re",
        "word", "half", "full", "two", "one", "three", "four", "five",
    }
    joins = 0

    def repl(match: re.Match) -> str:
        nonlocal joins
        left = match.group(1)
        right = match.group(2)
        if left.lower() in keep_prefixes:
            return match.group(0)
        joins += 1
        return left + right

    # Avoid touching synonym lines (contain "—") or pure Devanagari/short lines
    out_lines: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        curr = lines[i]
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            # Only join prose-like lines (not section headers, not synonym blocks with em-dash)
            if (
                curr.endswith("-")
                and "—" not in curr
                and not any(is_devanagari(c) for c in curr)
                and not curr.strip().isupper()
                and nxt
                and nxt[0].islower()
            ):
                joined = re.sub(
                    r"([A-Za-zāīūṛśṣṇṭḍṁḥ]{2,})-$",
                    lambda m: (
                        m.group(0)
                        if m.group(1).lower() in keep_prefixes
                        else m.group(1)
                    ),
                    curr,
                )
                if joined != curr:
                    m_right = re.match(r"^([A-Za-zāīūṛśṣṇṭḍṁḥ]+)(.*)$", nxt)
                    if m_right:
                        joins += 1
                        lines[i + 1] = m_right.group(2).lstrip()
                        curr = joined + m_right.group(1)
                        if not lines[i + 1]:
                            i += 1
                        out_lines.append(curr)
                        i += 1
                        continue
        out_lines.append(curr)
        i += 1

    return "\n".join(out_lines), joins


def clean_page_record(rec: dict) -> dict:
    """Clean one page JSONL record and attach QA diagnostics."""
    raw = rec.get("raw_text") or ""
    status = rec.get("status", "ok")
    warnings: list[str] = []

    if status != "ok" or not raw.strip():
        warnings.append(f"extraction_failed_or_empty (status={status})")
        return {
            **rec,
            "cleaned_text": "",
            "printed_page": None,
            "removed_headers_footers": [],
            "hyphen_joins": 0,
            "devanagari_count": 0,
            "iast_count": 0,
            "unexpected_chars": [],
            "ocr_warnings": warnings,
            "needs_review": True,
        }

    # Normalize Unicode & drop soft hyphens / stray control chars / stray HTML tags
    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\u00ad", "")
    text = re.sub(r"</?span[^>]*>", "", text, flags=re.IGNORECASE)
    text = CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip running headers/footers & record printed page number
    text, printed_page, removed_hf = strip_running_headers_footers(text)

    # Rejoin prose end-of-line hyphens
    text, hyphen_joins = rejoin_line_break_hyphens(text)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # Script & anomaly checks
    devanagari_count = sum(1 for ch in text if is_devanagari(ch))
    iast_count = sum(1 for ch in text if ch in IAST_CHARS)
    unexpected = find_unexpected_chars(text)

    if "\ufffd" in text:
        warnings.append("contains_replacement_char_U+FFFD")
    if unexpected:
        codes = ", ".join(f"{u['char']!r} ({u['codepoint']} x{u['count']})" for u in unexpected[:5])
        warnings.append(f"unexpected_script_or_symbol: {codes}")
    if len(text) < 40 and "[BLANK PAGE]" not in text.upper() and "plate" not in text.lower():
        warnings.append(f"very_short_text ({len(text)} chars)")

    return {
        **rec,
        "cleaned_text": text,
        "printed_page": printed_page,
        "removed_headers_footers": removed_hf,
        "hyphen_joins": hyphen_joins,
        "devanagari_count": devanagari_count,
        "iast_count": iast_count,
        "unexpected_chars": unexpected,
        "ocr_warnings": warnings,
        "needs_review": bool(warnings),
    }


def load_source_records(
    input_jsonl: Path,
    pages_dir: Path,
    canto: int = 1,
    volume: int = 1,
    source_pdf: str = "volume_01.pdf",
) -> list[dict]:
    """Load extracted records from JSONL, falling back to per-page .txt files."""
    by_page: dict[int, dict] = {}
    if input_jsonl.exists():
        for line in input_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec.get("pdf_page"), int):
                by_page[rec["pdf_page"]] = rec
    elif pages_dir.exists():
        for txt_path in sorted(pages_dir.glob("page_*.txt")):
            m = re.search(r"page_(\d+)\.txt$", txt_path.name)
            if not m:
                continue
            p = int(m.group(1))
            by_page[p] = {
                "canto": canto,
                "volume": volume,
                "source_pdf": source_pdf,
                "pdf_page": p,
                "raw_text": txt_path.read_text(encoding="utf-8"),
                "status": "ok",
                "extraction_source": "txt_checkpoint",
            }
    return [by_page[p] for p in sorted(by_page)]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Clean extracted pages.jsonl and flag OCR/script anomalies.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSONL, help="Input pages.jsonl path.")
    parser.add_argument("--pages-dir", type=Path, default=DEFAULT_PAGES_DIR, help="Fallback dir with page_XXXX.txt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSONL, help="Output cleaned_pages.jsonl path.")
    parser.add_argument("--canto", type=int, default=1, help="Canto number fallback (default: 1).")
    parser.add_argument("--volume", type=int, default=1, help="Volume number fallback (default: 1).")
    parser.add_argument("--source-pdf", type=str, default="volume_01.pdf", help="Source PDF filename fallback.")
    args = parser.parse_args()

    source_records = load_source_records(
        args.input,
        args.pages_dir,
        canto=args.canto,
        volume=args.volume,
        source_pdf=args.source_pdf,
    )
    if not source_records:
        raise SystemExit(f"ERROR: No extracted page records found at {args.input} or {args.pages_dir}")

    cleaned = [clean_page_record(rec) for rec in source_records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned) + "\n",
        encoding="utf-8",
    )

    flagged = [r["pdf_page"] for r in cleaned if r["needs_review"]]
    total_deva = sum(r["devanagari_count"] for r in cleaned)
    total_iast = sum(r["iast_count"] for r in cleaned)
    total_joins = sum(r["hyphen_joins"] for r in cleaned)

    print(f"Cleaned pages     : {len(cleaned)} -> {args.output.as_posix()}")
    print(f"Devanagari chars  : {total_deva:,}")
    print(f"IAST chars        : {total_iast:,}")
    print(f"Hyphens rejoined  : {total_joins:,}")
    print(f"Pages flagged QA  : {len(flagged)} {flagged[:25] if flagged else ''}")


if __name__ == "__main__":
    main()
