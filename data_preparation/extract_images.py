"""Render PDF pages to PNG images for Vision-Language OCR (Option A).

Uses PyMuPDF (pymupdf) to convert selected pages of a scanned PDF into
crisp PNG images without modifying the original PDF.

Examples:
    python data_preparation/extract_images.py --pages 64,65
    python data_preparation/extract_images.py --start 64 --end 65 --dpi 200
    python data_preparation/extract_images.py --all --dpi 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf

DEFAULT_PDF = Path("data/raw/canto_01/volume_01.pdf")
DEFAULT_OUT_DIR = Path("data/images/canto_01/volume_01")
DEFAULT_DPI = 200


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render PDF pages to PNG images for VLM OCR.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to source PDF.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNGs.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Render resolution in DPI (default: 200).")
    parser.add_argument("--pages", type=str, default=None, help="1-based page list/ranges, e.g. '64,65' or '64-66'.")
    parser.add_argument("--start", type=int, default=None, help="1-based start page (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="1-based end page (inclusive).")
    parser.add_argument("--all", action="store_true", help="Render all pages in the PDF.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG files.")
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

    render_pages(
        pdf_path=args.pdf,
        out_dir=args.out_dir,
        page_numbers=page_numbers,
        dpi=args.dpi,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
