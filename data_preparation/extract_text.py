"""Extract high-fidelity Sanskrit + English text from rendered PDF page PNGs using Gemini Vision.

Designed for scanned Srimad-Bhagavatam volumes where embedded OCR corrupts
Devanagari and IAST diacritics. Saves one checkpoint file per page under
data/processed/canto_01/volume_01/pages/ so runs are resumable and cost-safe.

Examples:
    # Preview full PDF plan without calling the API
    python data_preparation/extract_text.py --all --dry-run

    # Test on 2 pages first (Chapter 1, Text 1)
    python data_preparation/extract_text.py --pages 64,65

    # Extract all pages in resumable batches of 20
    python data_preparation/extract_text.py --all --batch-size 20 --sleep 1.0 --batch-pause 10
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PDF = Path("data/raw/canto_01/volume_01.pdf")
DEFAULT_IMAGE_DIR = Path("data/images/canto_01/volume_01")
DEFAULT_OUT_DIR = Path("data/processed/canto_01/volume_01/pages")
DEFAULT_JSONL = Path("data/processed/canto_01/volume_01/pages.jsonl")
DEFAULT_MODEL = "gemini-3.5-flash-lite"

OCR_PROMPT = """Transcribe the text on this scanned page of Śrīmad-Bhāgavatam exactly and verbatim.

Rules:
- Preserve all Devanagari script strictly using Unicode Devanagari (U+0900–U+097F): conjuncts, halant, visarga ः, anusvāra ं, avagraha ऽ, daṇḍas । / ॥, and Devanagari digits. Never substitute Arabic, Urdu, or other non-Devanagari characters inside Devanagari lines.
- Preserve all IAST diacritics exactly (ā, ī, ū, ṛ, ṝ, ḷ, ḹ, ṃ, ṁ, ḥ, ś, ṣ, ṇ, ṭ, ḍ, ñ, ṅ and uppercase). Carefully distinguish ś vs s, ṣ vs s, ṇ vs n, ṭ vs t, ḍ vs d, and macrons ā/ī/ū.
- Preserve section labels verbatim (e.g., TABLE OF CONTENTS, PREFACE, INTRODUCTION, CHAPTER ONE, TEXT 1, TRANSLATION, PURPORT, Plate 1) and italics with *...*.
- Omit running page headers/footers (page numbers, "Śrīmad-Bhāgavatam", "[Canto 1, Ch. 1", "Text 1]").
- Keep compound hyphens (e.g., sva-rāṭ, Bhagavad-gītā), and rejoin ordinary words broken across lines with hyphens.
- Do NOT invent descriptions for illustrations or portraits — transcribe only text/captions visibly printed on the page.
- Output ONLY the transcribed text — no preamble, no explanations, no code fences.
- If the page has no visible text, output [BLANK PAGE].
"""


def load_dotenv_file(env_path: Path) -> None:
    """Minimal .env loader (no external dependency required)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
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


def get_pdf_page_count(pdf_path: Path) -> int:
    """Detect total page count directly from the source PDF using PyMuPDF."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    try:
        return len(doc)
    finally:
        doc.close()


def resolve_pages(args: argparse.Namespace) -> list[int]:
    """Determine which 1-based PDF page numbers to transcribe."""
    if args.all:
        if not args.pdf.exists():
            raise FileNotFoundError(f"PDF not found: {args.pdf}")
        return list(range(1, get_pdf_page_count(args.pdf) + 1))
    if args.pages:
        return parse_page_list(args.pages)
    if args.start is not None and args.end is not None:
        if args.start > args.end:
            raise ValueError("--start must be <= --end")
        return list(range(args.start, args.end + 1))
    raise ValueError("Specify --all, --pages (e.g. '64,65'), or both --start and --end.")


def load_jsonl_records(jsonl_path: Path) -> dict[int, dict]:
    """Load existing JSONL page records keyed by pdf_page (latest entry wins)."""
    records: dict[int, dict] = {}
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        page = rec.get("pdf_page")
        if isinstance(page, int):
            records[page] = rec
    return records


def write_jsonl_records(jsonl_path: Path, records: dict[int, dict]) -> None:
    """Write JSONL records sorted by pdf_page atomically."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    lines = [json.dumps(records[p], ensure_ascii=False) for p in sorted(records)]
    tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp_path.replace(jsonl_path)


def sync_existing_txt_checkpoints(
    page_numbers: list[int],
    out_dir: Path,
    image_dir: Path,
    records: dict[int, dict],
    source_pdf_name: str,
    default_model: str,
    canto: int = 1,
    volume: int = 1,
) -> int:
    """Ingest pre-existing page_XXXX.txt checkpoints into JSONL without re-calling the API."""
    added = 0
    for p in page_numbers:
        txt_path = out_dir / f"page_{p:04d}.txt"
        if not txt_path.exists():
            continue
        if p in records and records[p].get("status") == "ok":
            continue
        raw_text = txt_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            continue
        records[p] = {
            "canto": canto,
            "volume": volume,
            "source_pdf": source_pdf_name,
            "pdf_page": p,
            "source_image": (image_dir / f"page_{p:04d}.png").as_posix(),
            "model": default_model,
            "raw_text": raw_text,
            "in_tokens": 0,
            "out_tokens": 0,
            "status": "ok",
            "extraction_source": "existing_checkpoint",
            "error": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        added += 1
    return added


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
    """Call Gemini Vision on one PNG image with exponential backoff.

    On RECITATION empty responses, escalates temperature slightly on retries so
    deterministic recitation loops resolve cleanly while staying verbatim.
    """
    image_bytes = image_path.read_bytes()
    last_error: Exception | None = None
    hit_recitation = False

    for attempt in range(1, max_retries + 1):
        try:
            temp = min(0.5, 0.15 * (attempt - 1)) if hit_recitation else 0.0
            prompt = OCR_PROMPT if not hit_recitation else (OCR_PROMPT + "\nProvide an exact line-by-line OCR transcript of this scanned page image.")
            contents = [
                types_module.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                prompt,
            ]
            config = types_module.GenerateContentConfig(temperature=temp)
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            text = strip_code_fences(response.text or "")
            if not text.strip():
                reasons = [str(getattr(c, "finish_reason", None)) for c in (getattr(response, "candidates", None) or [])]
                if any("RECITATION" in r for r in reasons):
                    hit_recitation = True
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
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()
            wait_s = min(120.0, (15.0 if is_rate_limit else base_delay) * (2 ** (attempt - 1)))
            print(f"  [{image_path.name}] Attempt {attempt} failed ({exc}); retrying in {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to extract {image_path.name} after {max_retries} attempts: {last_error}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe rendered PDF page PNGs with Gemini Vision.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Source PDF (used with --all to detect page count).")
    parser.add_argument("--canto", type=int, default=1, help="Canto number for metadata (default: 1).")
    parser.add_argument("--volume", type=int, default=1, help="Volume number for metadata (default: 1).")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Directory with page_XXXX.png files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for per-page .txt files.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL, help="Intermediate JSONL checkpoint path.")
    parser.add_argument("--model", type=str, default=None, help=f"Gemini model name (default: env GEMINI_MODEL or {DEFAULT_MODEL}).")
    parser.add_argument("--pages", type=str, default=None, help="1-based page list/ranges, e.g. '64,65'.")
    parser.add_argument("--start", type=int, default=None, help="1-based start page (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="1-based end page (inclusive).")
    parser.add_argument("--all", action="store_true", help="Process every page in the source PDF.")
    parser.add_argument("--batch-size", type=int, default=20, help="Pages per batch before cooldown (default: 20).")
    parser.add_argument("--batch-pause", type=float, default=10.0, help="Cooldown seconds between batches (default: 10).")
    parser.add_argument("--sleep", type=float, default=1.0, help="Delay between API calls in seconds (default: 1.0).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads per batch (default: 1).")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries per page on transient/429 errors.")
    parser.add_argument("--continue-on-error", action="store_true", help="Record failed pages and continue extracting.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional cap on how many pending pages to process this run.")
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
        sample = missing_images[:20]
        print(f"ERROR: Missing {len(missing_images)} rendered PNG(s) in {args.image_dir.as_posix()} (first: {sample})")
        print("Run data_preparation/extract_images.py --all first.")
        sys.exit(1)

    records = load_jsonl_records(args.jsonl)
    synced = sync_existing_txt_checkpoints(
        page_numbers=page_numbers,
        out_dir=args.out_dir,
        image_dir=args.image_dir,
        records=records,
        source_pdf_name=args.pdf.name,
        default_model=model,
        canto=args.canto,
        volume=args.volume,
    )
    if synced and not args.dry_run:
        write_jsonl_records(args.jsonl, records)

    pending_pages = [
        p for p in page_numbers
        if args.overwrite
        or not (
            (p in records and records[p].get("status") == "ok" and bool((records[p].get("raw_text") or "").strip()))
            or (
                (args.out_dir / f"page_{p:04d}.txt").exists()
                and bool((args.out_dir / f"page_{p:04d}.txt").read_text(encoding="utf-8").strip())
            )
        )
    ]
    if args.max_pages is not None and args.max_pages > 0:
        pending_pages = pending_pages[: args.max_pages]

    skipped = len(page_numbers) - len(pending_pages)

    print(f"Model           : {model}")
    print(f"Image directory : {args.image_dir.as_posix()}")
    print(f"Output directory: {args.out_dir.as_posix()}")
    print(f"JSONL checkpoint: {args.jsonl.as_posix()}")
    print(f"Selected pages  : {len(page_numbers)} ({page_numbers[0]}..{page_numbers[-1]})")
    print(f"Synced from txt : {synced}")
    print(f"Already done    : {skipped}")
    print(f"To extract      : {len(pending_pages)}")
    if args.batch_size > 0 and pending_pages:
        total_batches = (len(pending_pages) + args.batch_size - 1) // args.batch_size
        print(f"Batch plan      : {total_batches} batch(es) of up to {args.batch_size} pages")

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
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000),
    )

    total_in_tokens = 0
    total_out_tokens = 0
    succeeded = 0
    failed_pages: list[int] = []
    start_time = time.time()

    lock = threading.Lock()
    batch_size = max(1, args.batch_size)
    workers = max(1, args.workers)
    total_batches = (len(pending_pages) + batch_size - 1) // batch_size

    def process_one(page_num: int, global_idx: int) -> tuple[bool, int, int]:
        img_path = args.image_dir / f"page_{page_num:04d}.png"
        out_path = args.out_dir / f"page_{page_num:04d}.txt"
        with lock:
            print(f"[{global_idx}/{len(pending_pages)}] Extracting PDF page {page_num} ({img_path.name})...", flush=True)
        try:
            text, in_tok, out_tok = extract_page_with_retry(
                client=client,
                types_module=types,
                image_path=img_path,
                model=model,
                max_retries=args.max_retries,
            )
            out_path.write_text(text + "\n", encoding="utf-8")
            with lock:
                records[page_num] = {
                    "canto": args.canto,
                    "volume": args.volume,
                    "source_pdf": args.pdf.name,
                    "pdf_page": page_num,
                    "source_image": img_path.as_posix(),
                    "model": model,
                    "raw_text": text + "\n",
                    "in_tokens": in_tok,
                    "out_tokens": out_tok,
                    "status": "ok",
                    "extraction_source": "gemini_vision",
                    "error": None,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                write_jsonl_records(args.jsonl, records)
                print(f"  -> Saved {out_path.name} ({len(text)} chars, in={in_tok:,}, out={out_tok:,})", flush=True)
            if args.sleep > 0:
                time.sleep(args.sleep)
            return True, in_tok, out_tok
        except Exception as exc:  # noqa: BLE001
            with lock:
                records[page_num] = {
                    "canto": args.canto,
                    "volume": args.volume,
                    "source_pdf": args.pdf.name,
                    "pdf_page": page_num,
                    "source_image": img_path.as_posix(),
                    "model": model,
                    "raw_text": "",
                    "in_tokens": 0,
                    "out_tokens": 0,
                    "status": "failed",
                    "extraction_source": "gemini_vision",
                    "error": str(exc),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                write_jsonl_records(args.jsonl, records)
                print(f"  !! FAILED PDF page {page_num}: {exc}", flush=True)
            return False, 0, 0

    for b_idx in range(total_batches):
        batch = pending_pages[b_idx * batch_size : (b_idx + 1) * batch_size]
        print(f"\n--- Batch {b_idx + 1}/{total_batches} (pages {batch[0]}..{batch[-1]}, count={len(batch)}, workers={workers}) ---", flush=True)
        batch_in = 0
        batch_out = 0

        if workers == 1:
            for i, page_num in enumerate(batch, start=1):
                ok, in_tok, out_tok = process_one(page_num, b_idx * batch_size + i)
                if ok:
                    succeeded += 1
                    batch_in += in_tok
                    batch_out += out_tok
                    total_in_tokens += in_tok
                    total_out_tokens += out_tok
                else:
                    failed_pages.append(page_num)
                    if not args.continue_on_error:
                        print("Stopping early (progress saved). Re-run to resume, or use --continue-on-error.")
                        sys.exit(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(process_one, page_num, b_idx * batch_size + i): page_num
                    for i, page_num in enumerate(batch, start=1)
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    page_num = fut_map[fut]
                    ok, in_tok, out_tok = fut.result()
                    if ok:
                        succeeded += 1
                        batch_in += in_tok
                        batch_out += out_tok
                        total_in_tokens += in_tok
                        total_out_tokens += out_tok
                    else:
                        failed_pages.append(page_num)
                        if not args.continue_on_error:
                            print("Stopping early (progress saved). Re-run to resume, or use --continue-on-error.")
                            sys.exit(1)

        print(f"Batch {b_idx + 1} complete: tokens in={batch_in:,}, out={batch_out:,}, total_saved={succeeded}, failed={len(failed_pages)}", flush=True)
        if b_idx + 1 < total_batches and args.batch_pause > 0:
            print(f"Cooling down {args.batch_pause:.1f}s before next batch...", flush=True)
            time.sleep(args.batch_pause)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Extraction finished in {elapsed:.1f}s")
    print(f"Succeeded       : {succeeded}")
    print(f"Failed          : {len(failed_pages)} {failed_pages if failed_pages else ''}")
    print(f"Total tokens    : in={total_in_tokens:,}, out={total_out_tokens:,}")
    print(f"JSONL saved     : {args.jsonl.as_posix()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
