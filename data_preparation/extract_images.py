"""Render PDF pages to PNG images and extract embedded images for Vision-Language OCR (Option A).

Uses PyMuPDF (pymupdf) to convert selected pages of a scanned PDF into
crisp PNG images and/or extract deduplicated embedded images with metadata,
without modifying the original PDF.

Examples:
    python data_preparation/extract_images.py --pages 64,65
    python data_preparation/extract_images.py --all --dpi 200
    python data_preparation/extract_images.py --all --extract-embedded
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf

DEFAULT_PDF = Path("data/raw/canto_01/volume_01.pdf")
DEFAULT_OUT_DIR = Path("data/images/canto_01/volume_01")
DEFAULT_EMBEDDED_DIR = Path("data/images/canto_01/volume_01/embedded")
DEFAULT_METADATA_OUT = Path("data/processed/canto_01/volume_01/image_metadata.json")
DEFAULT_DPI = 200
DEFAULT_MIN_DIM = 100


def parse_page_list(spec: str, total_pages: int) -> list[int]:
    """Parse a comma-separated list of 1-based page numbers/ranges (e.g. '64,65,68-70')."""
    pages: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", maxsplit=1)
            start, end = int(start_str.strip()), int(end_str.strip())
            if start > end:
                start, end = end, start
            for p in range(start, end + 1):
                if 1 <= p <= total_pages:
                    pages.add(p)
        else:
            p = int(token)
            if 1 <= p <= total_pages:
                pages.add(p)
    return sorted(pages)


def resolve_pages(args: argparse.Namespace, total_pages: int) -> list[int]:
    """Determine which 1-based page numbers to render."""
    if args.all:
        return list(range(1, total_pages + 1))
    if args.pages:
        return parse_page_list(args.pages, total_pages)
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else 1
        end = args.end if args.end is not None else total_pages
        start = max(1, start)
        end = min(total_pages, end)
        return list(range(start, end + 1))
    raise ValueError("Specify --pages, --start/--end, or --all.")


def render_pages(
    pdf_path: Path,
    out_dir: Path,
    page_numbers: list[int],
    dpi: int = DEFAULT_DPI,
    overwrite: bool = False,
) -> list[Path]:
    """Render specified 1-based PDF pages to PNG images."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    skipped = 0

    doc = pymupdf.open(pdf_path)
    try:
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)

        for page_num in page_numbers:
            out_path = out_dir / f"page_{page_num:04d}.png"
            if out_path.exists() and not overwrite:
                skipped += 1
                rendered.append(out_path)
                continue

            page = doc[page_num - 1]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pix.save(out_path)
            rendered.append(out_path)
            print(
                f"Rendered page {page_num:4d}/{len(doc)} -> {out_path.as_posix()} "
                f"({pix.width}x{pix.height} px, {out_path.stat().st_size / 1024:.1f} KB)"
            )
    finally:
        doc.close()

    if skipped:
        print(f"Skipped {skipped} existing image(s) (use --overwrite to re-render).")
    print(f"Done. {len(rendered)} page image(s) ready in {out_dir.as_posix()}.")
    return rendered


def extract_embedded_images(
    pdf_path: Path,
    rendered_dir: Path,
    embedded_dir: Path,
    metadata_out: Path,
    page_numbers: list[int],
    canto: int = 1,
    volume: int = 1,
    min_dim: int = DEFAULT_MIN_DIM,
    overwrite: bool = False,
) -> dict:
    """Extract unique embedded xref images from selected PDF pages and write metadata JSON."""
    embedded_dir.mkdir(parents=True, exist_ok=True)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    seen_hashes: dict[str, str] = {}
    records: list[dict] = []
    stats = {
        "source_pdf": pdf_path.name,
        "total_pdf_pages": len(doc),
        "pages_scanned": len(page_numbers),
        "total_placements": 0,
        "unique_saved": 0,
        "duplicates_skipped": 0,
        "fragments_skipped": 0,
        "extract_errors": 0,
        "min_dim_threshold_px": min_dim,
    }

    try:
        for page_num in page_numbers:
            page = doc[page_num - 1]
            page_area = max(page.rect.width * page.rect.height, 1.0)
            rendered_png = rendered_dir / f"page_{page_num:04d}.png"
            rendered_rel = rendered_png.as_posix() if rendered_png.exists() else None

            images = page.get_images(full=True)
            for idx, img in enumerate(images, start=1):
                stats["total_placements"] += 1
                xref = img[0]
                width = img[2]
                height = img[3]
                bpc = img[4]
                colorspace = img[5]

                coverage = 0.0
                for rect in page.get_image_rects(xref):
                    clipped = rect & page.rect
                    if not clipped.is_empty:
                        coverage = max(coverage, (clipped.width * clipped.height) / page_area)
                coverage_pct = round(coverage * 100.0, 2)

                is_fragment = width < min_dim and height < min_dim
                if coverage_pct >= 70.0:
                    image_type = "full_page_scan"
                elif is_fragment:
                    image_type = "fragment"
                else:
                    image_type = "illustration_or_crop"

                entry: dict = {
                    "canto": canto,
                    "volume": volume,
                    "source_pdf": pdf_path.name,
                    "pdf_page": page_num,
                    "image_index_on_page": idx,
                    "xref": xref,
                    "width": width,
                    "height": height,
                    "bpc": bpc,
                    "colorspace": colorspace,
                    "coverage_pct": coverage_pct,
                    "image_type": image_type,
                    "rendered_page_file": rendered_rel,
                    "saved_file": None,
                    "sha256": None,
                    "is_duplicate": False,
                    "duplicate_of": None,
                    "skipped_reason": None,
                    "caption": None,
                    "caption_source": None,
                }

                if is_fragment:
                    stats["fragments_skipped"] += 1
                    entry["skipped_reason"] = f"fragment_below_{min_dim}px"
                    records.append(entry)
                    continue

                try:
                    extracted = doc.extract_image(xref)
                    img_bytes = extracted["image"]
                    ext = extracted.get("ext", "png").lower()
                    if ext == "jpeg":
                        ext = "jpg"
                    sha256 = hashlib.sha256(img_bytes).hexdigest()
                    entry["sha256"] = sha256

                    if sha256 in seen_hashes:
                        stats["duplicates_skipped"] += 1
                        entry["is_duplicate"] = True
                        entry["duplicate_of"] = seen_hashes[sha256]
                        entry["saved_file"] = seen_hashes[sha256]
                        entry["skipped_reason"] = "duplicate_sha256"
                    else:
                        filename = f"page_{page_num:04d}_img_{idx:02d}_xref{xref}.{ext}"
                        out_path = embedded_dir / filename
                        if overwrite or not out_path.exists():
                            out_path.write_bytes(img_bytes)
                        rel_path = out_path.as_posix()
                        seen_hashes[sha256] = rel_path
                        entry["saved_file"] = rel_path
                        stats["unique_saved"] += 1
                except Exception as exc:  # noqa: BLE001
                    stats["extract_errors"] += 1
                    entry["skipped_reason"] = f"extract_error: {exc}"

                records.append(entry)
    finally:
        doc.close()

    payload = {"summary": stats, "images": records}
    metadata_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nEmbedded image extraction summary:")
    print(f"  Total placements   : {stats['total_placements']}")
    print(f"  Unique saved       : {stats['unique_saved']} -> {embedded_dir.as_posix()}")
    print(f"  Duplicates skipped : {stats['duplicates_skipped']}")
    print(f"  Fragments skipped  : {stats['fragments_skipped']} (both dims < {min_dim} px)")
    print(f"  Extract errors     : {stats['extract_errors']}")
    print(f"  Metadata saved     : {metadata_out.as_posix()}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render PDF pages to PNG images and/or extract embedded images.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to source PDF.")
    parser.add_argument("--canto", type=int, default=1, help="Canto number for metadata (default: 1).")
    parser.add_argument("--volume", type=int, default=1, help="Volume number for metadata (default: 1).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for rendered page PNGs.")
    parser.add_argument("--embedded-dir", type=Path, default=DEFAULT_EMBEDDED_DIR, help="Output directory for embedded images.")
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_OUT, help="Path for image_metadata.json.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Render resolution in DPI (default: 200).")
    parser.add_argument("--min-dim", type=int, default=DEFAULT_MIN_DIM, help="Skip saving fragments smaller than this on both sides.")
    parser.add_argument("--pages", type=str, default=None, help="1-based page list/ranges, e.g. '64,65' or '64-66'.")
    parser.add_argument("--start", type=int, default=None, help="1-based start page (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="1-based end page (inclusive).")
    parser.add_argument("--all", action="store_true", help="Process all pages in the PDF.")
    parser.add_argument("--skip-render", action="store_true", help="Skip rendering page PNGs (use with --extract-embedded).")
    parser.add_argument("--extract-embedded", action="store_true", help="Extract unique embedded images and write image_metadata.json.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing image files.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"ERROR: PDF not found at {args.pdf}")

    doc = pymupdf.open(args.pdf)
    try:
        total_pages = len(doc)
    finally:
        doc.close()

    page_numbers = resolve_pages(args, total_pages)
    if not page_numbers:
        raise SystemExit("ERROR: No valid pages selected.")

    if not args.skip_render:
        render_pages(
            pdf_path=args.pdf,
            out_dir=args.out_dir,
            page_numbers=page_numbers,
            dpi=args.dpi,
            overwrite=args.overwrite,
        )

    if args.extract_embedded:
        extract_embedded_images(
            pdf_path=args.pdf,
            rendered_dir=args.out_dir,
            embedded_dir=args.embedded_dir,
            metadata_out=args.metadata_out,
            page_numbers=page_numbers,
            canto=args.canto,
            volume=args.volume,
            min_dim=args.min_dim,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
