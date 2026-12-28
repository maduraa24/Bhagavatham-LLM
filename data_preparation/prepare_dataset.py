"""Build structured JSON dataset, enriched image metadata, and Phase 5 validation report.

Reads cleaned_pages.jsonl + image_metadata.json and outputs:
    data/processed/canto_01/volume_01/volume_01.json
    data/processed/canto_01/volume_01/image_metadata.json (enriched with OCR captions)
    data/processed/canto_01/volume_01/extraction_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

DEFAULT_PDF = Path("data/raw/canto_01/volume_01.pdf")
DEFAULT_CLEANED_JSONL = Path("data/processed/canto_01/volume_01/cleaned_pages.jsonl")
DEFAULT_IMAGE_META = Path("data/processed/canto_01/volume_01/image_metadata.json")
DEFAULT_DATASET_OUT = Path("data/processed/canto_01/volume_01/volume_01.json")
DEFAULT_REPORT_OUT = Path("data/processed/canto_01/volume_01/extraction_report.json")

CANTO = 1
VOLUME = 1

WORD_TO_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
}

CHAPTER_HDR_RE = re.compile(r"^\s*[#*_]*\s*CHAPTER\s+([A-Z]+|\d+)\s*[*_]*\s*$", re.IGNORECASE)
TEXT_HDR_RE = re.compile(r"^\s*[#*_]*\s*TEXTS?\s+(\d+(?:\s*[-–]\s*\d+)?)\s*[.*_]*\s*$", re.IGNORECASE)
SECTION_HDR_RE = re.compile(r"^\s*[#*_]*\s*(TRANSLATION|PURPORT|SYNONYMS|TRANSLITERATION|DEVANAGARI|SANSKRIT)\s*:?\s*[*_]*\s*$", re.IGNORECASE)
PLATE_RE = re.compile(r"\bplate\s+\d+\b", re.IGNORECASE)
IAST_CHARS = set("āīūṛṝḷḹṃṁḥśṣṇṭḍñṅĀĪŪṚṜḶḸṂṀḤŚṢṆṬḌÑṄ")


def is_devanagari(ch: str) -> bool:
    code = ord(ch)
    return 0x0900 <= code <= 0x097F or 0xA8E0 <= code <= 0xA8FF or 0x1CD0 <= code <= 0x1CFF


def has_devanagari(text: str) -> bool:
    return any(is_devanagari(ch) for ch in text)


def parse_chapter_num(token: str) -> int | None:
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    return WORD_TO_NUM.get(t)


def make_record(
    *,
    canto: int = CANTO,
    volume: int = VOLUME,
    chapter: int | None = None,
    verse: str | None = None,
    content_type: str = "page_content",
    section_title: str | None = None,
    sanskrit: str | None = None,
    transliteration: str | None = None,
    synonyms: str | None = None,
    translation: str | None = None,
    purport: str | None = None,
    raw_text: str | None = None,
    source_pdf: str = "volume_01.pdf",
    pdf_page: int,
    printed_page: int | str | None = None,
    image_files: list[str] | None = None,
    ocr_warnings: list[str] | None = None,
) -> dict:
    return {
        "canto": canto,
        "volume": volume,
        "chapter": chapter,
        "verse": verse,
        "content_type": content_type,
        "section_title": section_title,
        "sanskrit": sanskrit,
        "transliteration": transliteration,
        "synonyms": synonyms,
        "translation": translation,
        "purport": purport,
        "source_pdf": source_pdf,
        "pdf_page": pdf_page,
        "pdf_pages": [pdf_page],
        "printed_page": printed_page,
        "raw_text": raw_text,
        "image_files": image_files or [],
        "ocr_warnings": list(ocr_warnings or []),
        "verification_status": "pending",
    }


def append_field(rec: dict, field: str, text: str) -> None:
    chunk = text.strip()
    if not chunk:
        return
    if rec.get(field):
        rec[field] = rec[field].rstrip() + "\n\n" + chunk
    else:
        rec[field] = chunk


def merge_page_meta(rec: dict, page_num: int, images: list[str], warnings: list[str]) -> None:
    if page_num not in rec["pdf_pages"]:
        rec["pdf_pages"].append(page_num)
    for img in images:
        if img not in rec["image_files"]:
            rec["image_files"].append(img)
    for w in warnings:
        tag = f"p.{page_num}: {w}"
        if tag not in rec["ocr_warnings"]:
            rec["ocr_warnings"].append(tag)


def classify_front_matter_page(text: str, page_num: int) -> str:
    low = text.lower()
    if page_num == 1:
        return "cover"
    if PLATE_RE.search(text) and len(text) < 400:
        return "illustration"
    if "table of contents" in low:
        return "table_of_contents"
    if has_devanagari(text) and page_num <= 23:
        return "invocation"
    if re.search(r"^\s*preface\s*$", text, re.IGNORECASE | re.MULTILINE):
        return "preface"
    if re.search(r"^\s*introduction\s*$", text, re.IGNORECASE | re.MULTILINE):
        return "introduction"
    if page_num in (2, 3, 4) and len(text) < 350:
        return "portrait"
    if len(text.strip()) < 80 and ("śrīmad" in low or "srimad" in low) and "bhāgavatam" in low.replace("bhagavatam", "bhāgavatam"):
        return "title_page"
    return "front_matter"


def is_plate_page(text: str) -> bool:
    return bool(PLATE_RE.search(text)) and len(text.strip()) < 450 and "TEXT " not in text and "PURPORT" not in text


def assign_unlabeled_verse_block(rec: dict, text: str) -> None:
    """Heuristically place an unlabeled block after TEXT N into sanskrit/transliteration/synonyms."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for p in paragraphs:
        if has_devanagari(p):
            append_field(rec, "sanskrit", p)
        elif "—" in p and p.count("—") >= 2:
            append_field(rec, "synonyms", p)
        elif rec.get("transliteration") is None and rec.get("synonyms") is None and rec.get("translation") is None:
            append_field(rec, "transliteration", p)
        elif rec.get("purport"):
            append_field(rec, "purport", p)
        elif rec.get("translation") and not rec.get("purport"):
            append_field(rec, "translation", p)
        elif rec.get("synonyms"):
            append_field(rec, "synonyms", p)
        else:
            append_field(rec, "raw_text", p)


def build_records(
    cleaned_pages: list[dict],
    images_by_page: dict[int, list[str]],
    source_pdf_name: str,
    canto: int = CANTO,
    volume: int = VOLUME,
) -> tuple[list[dict], dict[int, str]]:
    """Parse all cleaned pages in order into structured dataset records."""
    records: list[dict] = []
    plate_captions: dict[int, str] = {}

    def new_rec(**kwargs) -> dict:
        return make_record(canto=canto, volume=volume, source_pdf=source_pdf_name, **kwargs)

    current_chapter: int | None = None
    current_chapter_title: str | None = None
    active_verse: dict | None = None
    active_section: str | None = None  # sanskrit|transliteration|synonyms|translation|purport
    front_mode: str | None = None  # preface|introduction|table_of_contents|None

    for page_rec in cleaned_pages:
        page_num = page_rec["pdf_page"]
        printed_page = page_rec.get("printed_page")
        text = (page_rec.get("cleaned_text") or "").strip()
        page_images = images_by_page.get(page_num, [])
        page_warnings = list(page_rec.get("ocr_warnings") or [])

        # Handle blank/failed page explicitly (never silently drop!)
        if not text:
            rec = new_rec(
                chapter=current_chapter,
                content_type="page_content",
                section_title=current_chapter_title,
                raw_text="",
                pdf_page=page_num,
                printed_page=printed_page,
                image_files=page_images,
                ocr_warnings=page_warnings or ["empty_page_text"],
            )
            records.append(rec)
            continue

        # Handle standalone illustration plate pages anywhere in the book WITHOUT breaking active_verse!
        if is_plate_page(text):
            plate_captions[page_num] = text
            rec = new_rec(
                chapter=current_chapter,
                content_type="illustration",
                section_title="Illustration Plate",
                raw_text=text,
                pdf_page=page_num,
                printed_page=printed_page,
                image_files=page_images,
                ocr_warnings=page_warnings,
            )
            records.append(rec)
            continue

        # Detect start of a real chapter (ignore CHAPTER lines inside Table of Contents pages!)
        has_chapter_hdr = any(CHAPTER_HDR_RE.match(ln.strip()) for ln in text.splitlines())
        has_text_hdr = any(TEXT_HDR_RE.match(ln.strip()) for ln in text.splitlines())
        has_section_hdr = any(SECTION_HDR_RE.match(ln.strip()) for ln in text.splitlines())
        is_toc_page_now = "table of contents" in text.lower()
        is_toc_chapter_list = (
            current_chapter is None
            and (front_mode == "table_of_contents" or is_toc_page_now)
            and not has_text_hdr
            and not has_section_hdr
        )
        # Transition out of TOC once Preface or Introduction heading appears
        if front_mode == "table_of_contents" and (
            re.search(r"^\s*preface\s*$", text, re.IGNORECASE | re.MULTILINE)
            or re.search(r"^\s*introduction\s*$", text, re.IGNORECASE | re.MULTILINE)
        ):
            is_toc_chapter_list = False

        # Front matter / TOC / Preface / Introduction before Chapter 1 begins
        if current_chapter is None and (not has_chapter_hdr or is_toc_chapter_list):
            ctype = classify_front_matter_page(text, page_num)
            if ctype in ("cover", "portrait", "illustration"):
                plate_captions[page_num] = text
            if ctype == "table_of_contents":
                front_mode = "table_of_contents"
            elif ctype == "preface":
                front_mode = "preface"
            elif ctype == "introduction":
                front_mode = "introduction"
            elif ctype == "front_matter" and front_mode:
                ctype = front_mode

            rec = new_rec(
                content_type=ctype,
                section_title=ctype.replace("_", " ").title(),
                sanskrit=text if ctype == "invocation" and has_devanagari(text) else None,
                raw_text=text,
                pdf_page=page_num,
                printed_page=printed_page,
                image_files=page_images,
                ocr_warnings=page_warnings,
            )
            records.append(rec)
            continue

        # Chapter/verse body parsing (line by line so multiple TEXT blocks on one page split cleanly!)
        lines = text.splitlines()
        buffer: list[str] = []

        def flush_buffer() -> None:
            nonlocal buffer
            chunk = "\n".join(buffer).strip()
            buffer = []
            if not chunk:
                return
            if active_verse is not None:
                merge_page_meta(active_verse, page_num, page_images, page_warnings)
                append_field(active_verse, "raw_text", chunk)
                if active_section in ("sanskrit", "transliteration", "synonyms", "translation", "purport"):
                    append_field(active_verse, active_section, chunk)
                else:
                    assign_unlabeled_verse_block(active_verse, chunk)
            else:
                records.append(
                    new_rec(
                        chapter=current_chapter,
                        content_type="page_content",
                        section_title=current_chapter_title,
                        raw_text=chunk,
                        pdf_page=page_num,
                        printed_page=printed_page,
                        image_files=page_images,
                        ocr_warnings=page_warnings,
                    )
                )

        # Track whether page opened inside a continuing verse (no heading before body text)
        i = 0
        while i < len(lines):
            ln = lines[i].strip()
            m_ch = CHAPTER_HDR_RE.match(ln)
            if m_ch:
                flush_buffer()
                ch_num = parse_chapter_num(m_ch.group(1))
                current_chapter = ch_num
                active_verse = None
                active_section = None
                front_mode = None

                # Peek next non-empty line for chapter title (if not TEXT N)
                title = None
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and not TEXT_HDR_RE.match(lines[j].strip()):
                    title = lines[j].strip().strip("*_").strip()
                    i = j
                    # Handle two-line chapter titles (e.g. "*Prayers by Queen Kuntī*" / "*and Parīkṣit Saved*")
                    k = i + 1
                    while k < len(lines) and not lines[k].strip():
                        k += 1
                    if (
                        k < len(lines)
                        and not TEXT_HDR_RE.match(lines[k].strip())
                        and not SECTION_HDR_RE.match(lines[k].strip())
                        and not has_devanagari(lines[k])
                        and len(lines[k].strip()) <= 50
                    ):
                        title = f"{title} {lines[k].strip().strip('*_').strip()}"
                        i = k
                current_chapter_title = title
                records.append(
                    new_rec(
                        chapter=current_chapter,
                        content_type="chapter_heading",
                        section_title=title or f"Chapter {current_chapter}",
                        raw_text=f"CHAPTER {m_ch.group(1)}" + (f"\n{title}" if title else ""),
                        pdf_page=page_num,
                        printed_page=printed_page,
                        image_files=page_images,
                        ocr_warnings=page_warnings,
                    )
                )
                i += 1
                continue

            m_tx = TEXT_HDR_RE.match(ln)
            if m_tx:
                flush_buffer()
                verse_num = re.sub(r"\s+", "", m_tx.group(1)).replace("–", "-")
                active_verse = new_rec(
                    chapter=current_chapter,
                    verse=verse_num,
                    content_type="verse",
                    section_title=current_chapter_title,
                    raw_text=None,
                    pdf_page=page_num,
                    printed_page=printed_page,
                    image_files=list(page_images),
                    ocr_warnings=[f"p.{page_num}: {w}" for w in page_warnings],
                )
                records.append(active_verse)
                active_section = None
                i += 1
                continue

            m_sec = SECTION_HDR_RE.match(ln)
            if m_sec and active_verse is not None:
                flush_buffer()
                sec_name = m_sec.group(1).lower()
                active_section = "sanskrit" if sec_name == "devanagari" else sec_name
                i += 1
                continue

            buffer.append(lines[i])
            i += 1

        flush_buffer()

        # If a page had no headers and active_verse exists, ensure metadata reflects this page even if empty flush
        if not has_chapter_hdr and not has_text_hdr and not has_section_hdr and active_verse is not None:
            merge_page_meta(active_verse, page_num, page_images, page_warnings)

    return records, plate_captions


def validate_and_report(
    *,
    records: list[dict],
    cleaned_pages: list[dict],
    total_pdf_pages: int,
    image_meta: dict,
    plate_captions: dict[int, str],
    canto: int = CANTO,
    volume: int = VOLUME,
    source_pdf_name: str = DEFAULT_PDF.name,
) -> dict:
    """Run Phase 5 quality checks and build extraction_report.json."""
    processed_pages = sorted({r["pdf_page"] for r in cleaned_pages if r.get("status") == "ok" and (r.get("cleaned_text") or "").strip()})
    failed_pages = sorted({r["pdf_page"] for r in cleaned_pages if r.get("status") != "ok" or not (r.get("cleaned_text") or "").strip()})
    missing_pages = sorted(set(range(1, total_pdf_pages + 1)) - set(processed_pages))

    type_counts = Counter(r["content_type"] for r in records)
    verse_records = [r for r in records if r["content_type"] == "verse"]

    # Duplicate verse detection
    verse_keys = Counter((r["chapter"], r["verse"]) for r in verse_records)
    duplicate_verses = [
        {"chapter": ch, "verse": v, "count": c}
        for (ch, v), c in verse_keys.items()
        if c > 1
    ]

    # Incomplete verse check
    incomplete_verses = []
    for r in verse_records:
        missing_fields = [
            f for f in ("sanskrit", "transliteration", "translation")
            if not r.get(f)
        ]
        if missing_fields:
            incomplete_verses.append(
                {
                    "chapter": r["chapter"],
                    "verse": r["verse"],
                    "pdf_page": r["pdf_page"],
                    "missing_fields": missing_fields,
                }
            )

    # Check Sanskrit Unicode & IAST preservation
    total_deva = sum(r.get("devanagari_count", 0) for r in cleaned_pages)
    total_iast = sum(r.get("iast_count", 0) for r in cleaned_pages)
    pages_with_warnings = [
        {"pdf_page": r["pdf_page"], "warnings": r["ocr_warnings"]}
        for r in cleaned_pages
        if r.get("ocr_warnings")
    ]

    # Verify chapter & verse continuity
    chapters_found = sorted({r["chapter"] for r in records if r["chapter"] is not None})
    records_needing_review = [
        r for r in records
        if r.get("ocr_warnings") or r["content_type"] == "page_content"
    ]

    # Count introductory records
    intro_types = {"cover", "portrait", "title_page", "invocation", "table_of_contents", "preface", "introduction", "front_matter"}
    intro_count = sum(type_counts[t] for t in intro_types)

    # Image cross-check
    img_summary = image_meta.get("summary", {})
    valid_img_pages = [
        im["pdf_page"] for im in image_meta.get("images", [])
        if not (1 <= im["pdf_page"] <= total_pdf_pages)
    ]

    report = {
        "canto": canto,
        "volume": volume,
        "source_pdf": source_pdf_name,
        "total_pdf_pages": total_pdf_pages,
        "successfully_processed_pages": len(processed_pages),
        "pages_requiring_ocr": total_pdf_pages,
        "pages_with_extraction_failures": len(failed_pages),
        "failed_page_numbers": failed_pages,
        "missing_page_numbers": missing_pages,
        "all_pages_accounted_for": len(missing_pages) == 0,
        "total_records": len(records),
        "record_counts_by_type": dict(type_counts),
        "introductory_records": intro_count,
        "chapter_records": type_counts.get("chapter_heading", 0),
        "chapters_detected": chapters_found,
        "verse_records": len(verse_records),
        "illustration_records": type_counts.get("illustration", 0),
        "images_extracted_unique": img_summary.get("unique_saved", 0),
        "image_placements_total": img_summary.get("total_placements", 0),
        "image_duplicates_skipped": img_summary.get("duplicates_skipped", 0),
        "image_fragments_skipped": img_summary.get("fragments_skipped", 0),
        "invalid_image_page_refs": valid_img_pages,
        "plate_captions_linked": len(plate_captions),
        "sanskrit_devanagari_chars": total_deva,
        "iast_diacritic_chars": total_iast,
        "duplicate_verses": duplicate_verses,
        "incomplete_verses_count": len(incomplete_verses),
        "incomplete_verses": incomplete_verses[:100],
        "pages_with_ocr_warnings_count": len(pages_with_warnings),
        "pages_with_ocr_warnings": pages_with_warnings,
        "records_requiring_manual_verification": len(records_needing_review),
        "total_tokens_logged": {
            "input": sum(r.get("in_tokens", 0) for r in cleaned_pages),
            "output": sum(r.get("out_tokens", 0) for r in cleaned_pages),
        },
    }
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Build volume_01.json, enriched image_metadata.json, and extraction_report.json.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Source PDF path (read-only page count).")
    parser.add_argument("--canto", type=int, default=CANTO, help="Canto number for metadata (default: 1).")
    parser.add_argument("--volume", type=int, default=VOLUME, help="Volume number for metadata (default: 1).")
    parser.add_argument("--cleaned", type=Path, default=DEFAULT_CLEANED_JSONL, help="Cleaned page JSONL.")
    parser.add_argument("--image-meta", type=Path, default=DEFAULT_IMAGE_META, help="image_metadata.json path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_OUT, help="Final dataset JSON path.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_OUT, help="Final extraction_report.json path.")
    args = parser.parse_args()

    doc = pymupdf.open(args.pdf)
    try:
        total_pdf_pages = len(doc)
    finally:
        doc.close()

    if not args.cleaned.exists():
        raise SystemExit(f"ERROR: Cleaned JSONL not found: {args.cleaned}")

    cleaned_pages = [
        json.loads(ln)
        for ln in args.cleaned.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cleaned_pages.sort(key=lambda r: r["pdf_page"])

    image_meta: dict = {"summary": {}, "images": []}
    if args.image_meta.exists():
        image_meta = json.loads(args.image_meta.read_text(encoding="utf-8"))

    images_by_page: dict[int, list[str]] = {}
    for im in image_meta.get("images", []):
        if im.get("saved_file") and not im.get("is_duplicate"):
            images_by_page.setdefault(im["pdf_page"], []).append(im["saved_file"])

    records, plate_captions = build_records(
        cleaned_pages,
        images_by_page,
        args.pdf.name,
        canto=args.canto,
        volume=args.volume,
    )

    # Enrich image_metadata.json with verified OCR captions (never invent!)
    for im in image_meta.get("images", []):
        cap = plate_captions.get(im["pdf_page"])
        if cap:
            im["caption"] = cap
            im["caption_source"] = "gemini_vision_ocr"

    if args.image_meta.exists() or image_meta.get("images"):
        args.image_meta.write_text(json.dumps(image_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    report = validate_and_report(
        records=records,
        cleaned_pages=cleaned_pages,
        total_pdf_pages=total_pdf_pages,
        image_meta=image_meta,
        plate_captions=plate_captions,
        canto=args.canto,
        volume=args.volume,
        source_pdf_name=args.pdf.name,
    )
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 65)
    print("DATASET BUILD & PHASE 5 VALIDATION REPORT")
    print("=" * 65)
    print(f"Total PDF pages         : {report['total_pdf_pages']}")
    print(f"Successfully processed  : {report['successfully_processed_pages']}")
    print(f"Extraction failures     : {report['pages_with_extraction_failures']}")
    print(f"Missing pages           : {len(report['missing_page_numbers'])}")
    print(f"Total records           : {report['total_records']}")
    print(f"  Introductory records  : {report['introductory_records']}")
    print(f"  Chapter records       : {report['chapter_records']} (chapters: {report['chapters_detected']})")
    print(f"  Verse records         : {report['verse_records']}")
    print(f"  Illustration records  : {report['illustration_records']}")
    print(f"Images saved (unique)   : {report['images_extracted_unique']}")
    print(f"Duplicate verses        : {len(report['duplicate_verses'])}")
    print(f"Incomplete verses       : {report['incomplete_verses_count']}")
    print(f"Pages w/ OCR warnings   : {report['pages_with_ocr_warnings_count']}")
    print(f"Records needing review  : {report['records_requiring_manual_verification']}")
    print(f"Dataset saved           : {args.output.as_posix()}")
    print(f"Image metadata saved    : {args.image_meta.as_posix()}")
    print(f"Report saved            : {args.report.as_posix()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
