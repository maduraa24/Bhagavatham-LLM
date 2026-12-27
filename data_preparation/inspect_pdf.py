"""Temporary inspection script for Phase 1 of the Bhagavatam AI project.

Inspects the first 5 pages of data/raw/canto_01/volume_01.pdf using PyMuPDF
without modifying the PDF, extracting the full document, or generating outputs.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pymupdf

PDF_RELATIVE_PATH = Path("data/raw/canto_01/volume_01.pdf")
PAGES_TO_INSPECT = 5

# Unicode ranges and character sets for Sanskrit checks
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
IAST_CHARS = set("āīūṛṝḷḹṃṁḥśṣṇṭḍñṅĀĪŪṚṜḶḸṂṀḤŚṢṆṬḌÑṄ")
REPLACEMENT_CHARS = {"\ufffd"}

# Heuristics for structural elements
CHAPTER_RE = re.compile(r"\b(chapter\s+\d+|canto\s+\d+|chapter\s+[a-z]+)\b", re.IGNORECASE)
VERSE_RE = re.compile(
    r"\b(text\s+\d+|verse\s+\d+|\d+\.\d+\.\d+)\b",
    re.IGNORECASE,
)
TRANSLATION_RE = re.compile(r"\b(translation|synonyms|purport|word[- ]for[- ]word)\b", re.IGNORECASE)

# Typical mojibake / OCR artifacts
ARTIFACT_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def resolve_pdf_path() -> Path:
    """Resolve the PDF path relative to CWD or repository root."""
    if PDF_RELATIVE_PATH.exists():
        return PDF_RELATIVE_PATH.resolve()
    repo_root = Path(__file__).resolve().parent.parent
    candidate = repo_root / PDF_RELATIVE_PATH
    return candidate


def analyze_sanskrit_chars(text: str) -> dict:
    """Inspect extracted text for Devanagari, IAST diacritics, and encoding anomalies."""
    devanagari = DEVANAGARI_RE.findall(text)
    iast = [ch for ch in text if ch in IAST_CHARS]
    replacement = [ch for ch in text if ch in REPLACEMENT_CHARS]
    private_use = [ch for ch in text if 0xE000 <= ord(ch) <= 0xF8FF]
    combining_marks = [ch for ch in text if unicodedata.category(ch).startswith("M")]
    non_ascii = sorted({ch for ch in text if ord(ch) > 127})

    return {
        "devanagari_count": len(devanagari),
        "devanagari_sample": "".join(sorted(set(devanagari))[:30]),
        "iast_count": len(iast),
        "iast_unique": "".join(sorted(set(iast))),
        "combining_mark_count": len(combining_marks),
        "replacement_count": len(replacement),
        "private_use_count": len(private_use),
        "non_ascii_unique": non_ascii,
    }


def detect_formatting_issues(text: str) -> list[str]:
    """Check extracted text for common formatting or OCR-layer problems."""
    issues: list[str] = []
    if not text.strip():
        issues.append("No selectable text found on page.")
        return issues

    if ARTIFACT_RE.search(text):
        issues.append("Contains replacement or control characters.")

    lines = text.splitlines()
    short_lines = sum(1 for ln in lines if 0 < len(ln.strip()) <= 2)
    if lines and short_lines >= 5:
        issues.append(f"Many very short lines ({short_lines} lines with <= 2 chars) — possible layout/OCR fragmentation.")

    double_spaces = len(re.findall(r" {2,}", text))
    if double_spaces > 3:
        issues.append(f"Repeated multiple spaces ({double_spaces} occurrences).")

    hyphen_breaks = re.findall(r"[A-Za-z]-\n[A-Za-z]", text)
    if hyphen_breaks:
        issues.append(f"Line-break hyphenations detected ({len(hyphen_breaks)} occurrences).")

    # Detect stray single-character tokens separated by spaces (common in bad OCR)
    weird_chars = sorted({ch for ch in text if ch in "~`|\\^{}[]<>_"})
    if weird_chars:
        issues.append(f"Suspicious punctuation/symbols (possible OCR noise): {''.join(weird_chars)}")

    return issues


def classify_page_type(text: str, max_img_coverage: float, img_count: int) -> tuple[str, bool]:
    """Classify a page as text-only, scanned/image-only, hybrid (OCR layer over image), or blank."""
    stripped = text.strip()
    has_text = len(stripped) > 0
    is_full_image = img_count > 0 and max_img_coverage >= 0.70

    if not has_text and is_full_image:
        return "Scanned / image-only (no selectable text)", True
    if has_text and is_full_image:
        return "Image with selectable text layer (likely scanned + OCR)", len(stripped) < 100
    if has_text and img_count > 0:
        return "Mixed (selectable text + embedded images)", False
    if has_text:
        return "Selectable text only", False
    if img_count > 0:
        return "Image(s) only (no selectable text)", True
    return "Blank / empty", False


def inspect_page_images(doc: pymupdf.Document, page: pymupdf.Page) -> tuple[int, float, list[dict]]:
    """Gather embedded image count, largest bounding-box coverage ratio, and details."""
    images = page.get_images(full=True)
    page_area = max(page.rect.width * page.rect.height, 1.0)
    details: list[dict] = []
    max_coverage = 0.0

    for img in images:
        xref = img[0]
        width = img[2]
        height = img[3]
        bpc = img[4]
        colorspace = img[5]
        rects = page.get_image_rects(xref)
        coverage = 0.0
        if rects:
            for r in rects:
                clipped = r & page.rect
                if not clipped.is_empty:
                    coverage = max(coverage, (clipped.width * clipped.height) / page_area)
        max_coverage = max(max_coverage, coverage)
        details.append(
            {
                "xref": xref,
                "width": width,
                "height": height,
                "bpc": bpc,
                "colorspace": colorspace,
                "coverage_pct": coverage * 100.0,
            }
        )

    return len(images), max_coverage, details


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    pdf_path = resolve_pdf_path()
    print("=" * 80)
    print("BHAGAVATAM AI — PHASE 1 PDF INSPECTION REPORT")
    print("=" * 80)
    print(f"Target path      : {PDF_RELATIVE_PATH.as_posix()}")
    print(f"Resolved path    : {pdf_path}")

    if not pdf_path.exists():
        print("Exists           : NO")
        print("\nERROR: PDF file not found at the specified path.")
        sys.exit(1)

    file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
    print("Exists           : YES")
    print(f"File size        : {file_size_mb:.2f} MB ({pdf_path.stat().st_size:,} bytes)")

    doc = pymupdf.open(pdf_path)
    try:
        total_pages = len(doc)
        pages_to_check = min(PAGES_TO_INSPECT, total_pages)

        print(f"Total pages      : {total_pages}")
        print(f"Pages inspected  : 1 to {pages_to_check} (first {pages_to_check} pages only)")
        print(f"PDF metadata     : {doc.metadata}")
        print(f"Encrypted        : {doc.is_encrypted}")
        print(f"Table of contents: {len(doc.get_toc())} entries")

        page_classifications: list[str] = []
        pages_needing_ocr: list[int] = []
        total_images = 0
        total_devanagari = 0
        total_iast = 0
        total_replacement = 0
        total_private_use = 0
        all_chapters: list[tuple[int, list[str]]] = []
        all_verses: list[tuple[int, list[str]]] = []
        all_translations: list[tuple[int, list[str]]] = []
        all_fonts: set[str] = set()

        for page_index in range(pages_to_check):
            page_num = page_index + 1
            page = doc[page_index]
            text = page.get_text("text")
            fonts = page.get_fonts(full=False)
            font_names = sorted({f[3] for f in fonts if f[3]})
            all_fonts.update(font_names)

            img_count, max_coverage, img_details = inspect_page_images(doc, page)
            total_images += img_count

            classification, might_need_ocr = classify_page_type(text, max_coverage, img_count)
            page_classifications.append(classification)
            if might_need_ocr:
                pages_needing_ocr.append(page_num)

            sanskrit = analyze_sanskrit_chars(text)
            total_devanagari += sanskrit["devanagari_count"]
            total_iast += sanskrit["iast_count"]
            total_replacement += sanskrit["replacement_count"]
            total_private_use += sanskrit["private_use_count"]

            chapters = CHAPTER_RE.findall(text)
            verses = VERSE_RE.findall(text)
            translations = TRANSLATION_RE.findall(text)
            if chapters:
                all_chapters.append((page_num, chapters))
            if verses:
                all_verses.append((page_num, verses))
            if translations:
                all_translations.append((page_num, translations))

            issues = detect_formatting_issues(text)

            print("\n" + "-" * 80)
            print(f"PAGE {page_num} OF {total_pages}")
            print("-" * 80)
            print(f"Dimensions       : {page.rect.width:.1f} x {page.rect.height:.1f} pt")
            print(f"Classification   : {classification}")
            print(f"OCR likely needed: {'YES' if might_need_ocr else 'NO (based on text presence; verify visually)'}")
            print(f"Selectable chars : {len(text.strip())} (raw length: {len(text)})")
            print(f"Embedded images  : {img_count}")
            for idx, info in enumerate(img_details, start=1):
                print(
                    f"  - Image {idx}: xref={info['xref']}, {info['width']}x{info['height']} px, "
                    f"bpc={info['bpc']}, cs={info['colorspace']}, page coverage={info['coverage_pct']:.1f}%"
                )
            print(f"Fonts used       : {font_names if font_names else 'None'}")

            print(
                f"Sanskrit check   : Devanagari={sanskrit['devanagari_count']}, "
                f"IAST={sanskrit['iast_count']} ({sanskrit['iast_unique'] or 'none'}), "
                f"combining={sanskrit['combining_mark_count']}, "
                f"replacement={sanskrit['replacement_count']}, "
                f"private_use={sanskrit['private_use_count']}"
            )
            if sanskrit["devanagari_sample"]:
                print(f"  Devanagari set : {sanskrit['devanagari_sample']}")
            if sanskrit["non_ascii_unique"]:
                sample = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in sanskrit["non_ascii_unique"])
                print(f"  Non-ASCII chars: {sample}")

            print(f"Chapter markers  : {chapters if chapters else 'None detected'}")
            print(f"Verse markers    : {verses if verses else 'None detected'}")
            print(f"Translation hdrs : {translations if translations else 'None detected'}")

            print("Formatting notes :")
            if issues:
                for issue in issues:
                    print(f"  - {issue}")
            else:
                print("  - No automated formatting anomalies detected.")

            print("Extracted selectable text:")
            print("<<<BEGIN TEXT>>>")
            if text.strip():
                print(text.rstrip())
            else:
                print("[EMPTY — NO SELECTABLE TEXT]")
            print("<<<END TEXT>>>")

        # Overall summary
        print("\n" + "=" * 80)
        print("SUMMARY (FIRST 5 PAGES ONLY)")
        print("=" * 80)
        print(f"Total PDF pages          : {total_pages}")
        print(f"Embedded images (p.1-5)  : {total_images}")
        print(f"Fonts across p.1-5       : {sorted(all_fonts) if all_fonts else 'None'}")
        print(f"Unique page types        : {sorted(set(page_classifications))}")
        print(f"Pages flagged for OCR    : {pages_needing_ocr if pages_needing_ocr else 'None (check visual vs. OCR-layer accuracy)'}")
        print(f"Sanskrit Devanagari total: {total_devanagari}")
        print(f"Sanskrit IAST char total : {total_iast}")
        print(f"Replacement chars (U+FFFD): {total_replacement}")
        print(f"Private-use chars        : {total_private_use}")
        print(f"Chapter headings found   : {all_chapters if all_chapters else 'None in pages 1-5'}")
        print(f"Verse numbers found      : {all_verses if all_verses else 'None in pages 1-5'}")
        print(f"Translation markers found: {all_translations if all_translations else 'None in pages 1-5'}")
        print("\nNote: Only pages 1-5 were inspected. Body pages (chapters, Sanskrit")
        print("verses, synonyms, translations, purports) were NOT inspected yet.")
    finally:
        doc.close()


if __name__ == "__main__":
    main()
