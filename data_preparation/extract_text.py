"""Extract high-fidelity Sanskrit + English text from rendered PDF page PNGs using Gemini Vision.

Designed for scanned Srimad-Bhagavatam volumes where embedded OCR corrupts
Devanagari and IAST diacritics. Saves one checkpoint file per page under
data/processed/canto_01/volume_01/pages/ so runs are resumable and cost-safe.

Examples:
    # Preview pages and verify images without calling the API
    python data_preparation/extract_text.py --start 64 --end 103 --dry-run

    # Test on 2 pages first (Chapter 1, Text 1)
    python data_preparation/extract_text.py --pages 64,65

    # Extract all of Chapter 1 (PDF pp. 64-103)
    python data_preparation/extract_text.py --start 64 --end 103
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

DEFAULT_IMAGE_DIR = Path("data/images/canto_01/volume_01")
DEFAULT_OUT_DIR = Path("data/processed/canto_01/volume_01/pages")
DEFAULT_MODEL = "gemini-3.5-flash-lite"

OCR_PROMPT = """Transcribe the text on this scanned page of Śrīmad-Bhāgavatam exactly and verbatim.

Rules:
- Preserve all Devanagari script exactly (conjuncts, halant, visarga ः, anusvāra ं, avagraha ऽ, daṇḍas । / ॥, and Devanagari digits).
- Preserve all IAST diacritics exactly (ā, ī, ū, ṛ, ṝ, ḷ, ḹ, ṃ, ṁ, ḥ, ś, ṣ, ṇ, ṭ, ḍ, ñ, ṅ and uppercase). Carefully distinguish ś vs s, ṣ vs s, ṇ vs n, ṭ vs t, ḍ vs d, and macrons ā/ī/ū.
- Preserve section labels verbatim (e.g., CHAPTER ONE, TEXT 1, TRANSLATION, PURPORT) and italics with *...*.
- Omit running page headers/footers (page numbers, "Śrīmad-Bhāgavatam", "[Canto 1, Ch. 1", "Text 1]").
- Keep compound hyphens (e.g., sva-rāṭ, Bhagavad-gītā), and rejoin words broken across lines with hyphens.
- Output ONLY the transcribed text — no preamble, no explanations, no code fences.
- If the page has no text, output [BLANK PAGE].
"""


def load_dotenv_file(env_path: Path) -> None:
    """Minimal .env loader (no external dependency required)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def parse_page_list(spec: str) -> list[int]:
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
            pages.update(range(start, end + 1))
        else:
            pages.add(int(token))
    return sorted(pages)


def resolve_pages(args: argparse.Namespace) -> list[int]:
    """Determine which 1-based PDF page numbers to transcribe."""
    if args.pages:
        return parse_page_list(args.pages)
    if args.start is not None and args.end is not None:
        if args.start > args.end:
            raise ValueError("--start must be <= --end")
        return list(range(args.start, args.end + 1))
    raise ValueError("Specify --pages (e.g. '64,65') or both --start and --end.")


def strip_code_fences(text: str) -> str:
    """Remove accidental outer markdown code fences if a model adds them."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def extract_page_with_retry(
    client,
    types_module,
    image_path: Path,
    model: str,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> tuple[str, int, int]:
    """Call Gemini Vision on one PNG image with exponential backoff."""
    image_bytes = image_path.read_bytes()
    contents = [
        types_module.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        OCR_PROMPT,
    ]
    config = types_module.GenerateContentConfig(temperature=0.0)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            text = strip_code_fences(response.text or "")
            if not text.strip():
                reasons = [str(getattr(c, "finish_reason", None)) for c in (getattr(response, "candidates", None) or [])]
                raise ValueError(f"Empty response from model (finish_reason={reasons})")
            usage = getattr(response, "usage_metadata", None)
            in_tokens = getattr(usage, "prompt_token_count", 0) or 0
            out_tokens = getattr(usage, "candidates_token_count", 0) or 0
            return text, in_tokens, out_tokens
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            msg = str(exc)
            if any(code in msg for code in ("404 NOT_FOUND", "401 UNAUTHENTICATED", "403 PERMISSION_DENIED", "INVALID_ARGUMENT")):
                break
            if attempt == max_retries:
                break
            wait_s = base_delay * (2 ** (attempt - 1))
            print(f"  Attempt {attempt} failed ({exc}); retrying in {wait_s:.1f}s...")
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to extract {image_path.name} after {max_retries} attempts: {last_error}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe rendered PDF page PNGs with Gemini Vision.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Directory with page_XXXX.png files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for per-page .txt files.")
    parser.add_argument("--model", type=str, default=None, help=f"Gemini model name (default: env GEMINI_MODEL or {DEFAULT_MODEL}).")
    parser.add_argument("--pages", type=str, default=None, help="1-based page list/ranges, e.g. '64,65'.")
    parser.add_argument("--start", type=int, default=None, help="1-based start page (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="1-based end page (inclusive).")
    parser.add_argument("--sleep", type=float, default=0.5, help="Delay between API calls in seconds (default: 0.5).")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries per page on transient errors.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract pages even if output files exist.")
    parser.add_argument("--dry-run", action="store_true", help="Validate images and print plan without calling API.")
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv_file(Path(".env"))
    parser = build_parser()
    args = parser.parse_args()

    model = args.model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    page_numbers = resolve_pages(args)

    missing_images = [
        p for p in page_numbers if not (args.image_dir / f"page_{p:04d}.png").exists()
    ]
    if missing_images:
        print(f"ERROR: Missing rendered PNG(s) in {args.image_dir.as_posix()}: {missing_images}")
        print("Run data_preparation/extract_images.py for those pages first.")
        sys.exit(1)

    pending_pages = [
        p for p in page_numbers
        if args.overwrite or not (args.out_dir / f"page_{p:04d}.txt").exists()
    ]
    skipped = len(page_numbers) - len(pending_pages)

    print(f"Model           : {model}")
    print(f"Image directory : {args.image_dir.as_posix()}")
    print(f"Output directory: {args.out_dir.as_posix()}")
    print(f"Selected pages  : {len(page_numbers)} ({page_numbers[0]}..{page_numbers[-1]})")
    print(f"Already done    : {skipped}")
    print(f"To extract      : {len(pending_pages)}")

    if args.dry_run:
        print("\nDRY RUN complete — no API calls were made.")
        return

    if not pending_pages:
        print("\nNothing to extract (all selected pages already exist). Use --overwrite to re-run.")
        return

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("\nERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
        print("Copy .env.example to .env, add your Gemini API key, and re-run.")
        sys.exit(1)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("\nERROR: google-genai package is not installed.")
        print("Install it with: pip install google-genai")
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)

    total_in_tokens = 0
    total_out_tokens = 0
    start_time = time.time()

    for idx, page_num in enumerate(pending_pages, start=1):
        img_path = args.image_dir / f"page_{page_num:04d}.png"
        out_path = args.out_dir / f"page_{page_num:04d}.txt"
        print(f"[{idx}/{len(pending_pages)}] Extracting PDF page {page_num} ({img_path.name})...")

        text, in_tok, out_tok = extract_page_with_retry(
            client=client,
            types_module=types,
            image_path=img_path,
            model=model,
            max_retries=args.max_retries,
        )
        out_path.write_text(text + "\n", encoding="utf-8")
        total_in_tokens += in_tok
        total_out_tokens += out_tok
        print(
            f"  -> Saved {out_path.as_posix()} "
            f"({len(text)} chars, tokens in={in_tok:,}, out={out_tok:,})"
        )

        if idx < len(pending_pages) and args.sleep > 0:
            time.sleep(args.sleep)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Extraction complete in {elapsed:.1f}s")
    print(f"Pages extracted : {len(pending_pages)}")
    print(f"Total tokens    : in={total_in_tokens:,}, out={total_out_tokens:,}")
    print(f"Output folder   : {args.out_dir.as_posix()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
