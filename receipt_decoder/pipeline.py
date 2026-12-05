"""
pipeline.py - ONE call: receipt file in, answer out.

    file -> prepare_input   what is it really? (photo, PDF, HTML, text, Word)
         -> check_photo     photos only: is the picture good enough?  (no -> stop, ask for a retake)
         -> read            photos: OCR (reader.py)   digital receipts: parse the text directly (exact)
         -> evaluate        the rules (rules.py)
         -> answer          {"accepted", "user_message", "photo_check", "fields", "decision"}
"""
from __future__ import annotations

import html as html_lib
import os
import re
import tempfile
import zipfile
from collections.abc import Iterable

from PIL import Image, ImageOps

from .config import DecoderConfig
from .parser import key_fields, parse_receipt_text
from .photo_check import check_after_reading, check_photo, problem
from .reader import read_key_fields
from .rules import evaluate_receipt

MAX_TEXT_BYTES = 5_000_000      # text-like uploads larger than this are not read


def _html_to_text(html: str) -> str:
    """Strip tags from HTML / XML, keeping line breaks at block boundaries."""
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h[1-6]|w:p)>", "\n", html)
    text = html_lib.unescape(re.sub(r"<[^>]+>", " ", html)).replace("\xa0", " ")    # &amp; &#36; &nbsp; ...
    return "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines() if ln.strip())


def _has_receipt_text(text: str) -> bool:
    """True if the text contains a total or a transaction number (so a PDF's text layer is usable)."""
    parsed = parse_receipt_text(text)
    return parsed["totals"]["total_cents"] is not None or parsed["transaction"]["tran_no"] is not None


def prepare_input(path: str, workdir: str) -> dict:
    """
    Identify a file by its CONTENT (not its extension) and return one of:
      {"kind": "image", "path": ..., "input_type": ...}     a picture (converted to PNG if needed)
      {"kind": "text",  "text": ...,  "input_type": ...}    a digital receipt, parsed without OCR
      {"kind": "unreadable", "input_type": ..., "reason": ...}
    Converted pictures are written inside `workdir`, which the caller deletes.
    Optional extras: pymupdf (PDF), pillow-heif (HEIC/HEIF/AVIF).
    """
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError as exc:
        return {"kind": "unreadable", "input_type": "missing", "reason": f"cannot open file ({exc.strerror})"}
    if not head:
        return {"kind": "unreadable", "input_type": "empty", "reason": "the file is empty"}

    # ---- PDF: use the text layer if it has one, otherwise draw page 1 as a picture ----
    if head.lstrip()[:5] == b"%PDF-":
        try:
            import pymupdf
        except ImportError:
            return {"kind": "unreadable", "input_type": "pdf",
                    "reason": "PDF support not installed (pip install pymupdf)"}
        # only the PDF library calls are guarded: pymupdf raises its own error types for damaged files
        try:
            with pymupdf.open(path) as doc:
                pages = doc.page_count
                text = "\n".join(page.get_text() for page in doc)
        except Exception as exc:
            return {"kind": "unreadable", "input_type": "pdf", "reason": f"the PDF could not be opened ({exc})"}
        if pages == 0:
            return {"kind": "unreadable", "input_type": "pdf", "reason": "the PDF has no pages"}
        if _has_receipt_text(text):                          # digital receipt: exact text, no OCR needed
            return {"kind": "text", "text": text, "input_type": "pdf-text"}
        out = os.path.join(workdir, "pdf_page1.png")         # scanned receipt: draw page 1 as a picture
        try:
            with pymupdf.open(path) as doc:
                doc[0].get_pixmap(matrix=pymupdf.Matrix(4, 4), alpha=False).save(out)
        except Exception as exc:
            return {"kind": "unreadable", "input_type": "pdf", "reason": f"page 1 could not be drawn ({exc})"}
        return {"kind": "image", "path": out, "input_type": "pdf-scan"}

    # ---- Word .docx: a zip containing word/document.xml ----
    if head[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(path) as z:
                if "word/document.xml" in z.namelist():
                    xml = z.read("word/document.xml").decode("utf-8", "replace")
                    return {"kind": "text", "text": _html_to_text(xml), "input_type": "docx"}
        except zipfile.BadZipFile:
            pass
        return {"kind": "unreadable", "input_type": "zip", "reason": "an archive that is not a Word document"}

    # ---- pictures (Pillow handles most formats; HEIC/HEIF/AVIF need pillow-heif) ----
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").upper()
            if fmt in ("JPEG", "PNG"):
                return {"kind": "image", "path": path, "input_type": fmt.lower()}
            out = os.path.join(workdir, "converted.png")
            ImageOps.exif_transpose(im).convert("RGB").save(out)      # first frame only for GIF / TIFF
            return {"kind": "image", "path": out, "input_type": fmt.lower() or "image"}
    except (OSError, ValueError, Image.DecompressionBombError):
        pass

    # ---- text-like files: HTML, plain text, e-mail text ----
    with open(path, "rb") as f:
        raw = f.read(MAX_TEXT_BYTES)
    if b"\x00" not in raw[:4096]:
        text = raw.decode("utf-8", "replace")
        sample = text[:4000]
        if sum(c.isprintable() or c in "\n\r\t" for c in sample) / max(1, len(sample)) > 0.95:
            is_html = bool(re.search(r"(?i)<(html|body|table|div|p)\b", sample))
            return {"kind": "text", "text": _html_to_text(text) if is_html else text,
                    "input_type": "html" if is_html else "text"}
    return {"kind": "unreadable", "input_type": "unknown", "reason": "not a picture, PDF or text file"}


def decode_receipt(path: str, config: DecoderConfig | None = None,
                   previous_transaction_numbers: Iterable[str] | None = None,
                   customer: dict | None = None, debug_dir: str | None = None) -> dict:
    """
    File in, answer out. Returns {"accepted", "user_message", "photo_check", "fields", "decision"}.
      accepted       True ONLY for an eligible decision on a usable file
      user_message   the plain text to show the customer, every time
      fields/decision are None when the photo must be retaken or the file cannot be opened
    """
    cfg = config or DecoderConfig()

    def answer(photo_check: dict, fields: dict | None, decision: dict | None) -> dict:
        message = decision["user_message"] if decision else " ".join(p["message"] for p in photo_check["problems"])
        accepted = bool(decision) and decision["decision"] == "eligible" and photo_check["ok"]
        return {"accepted": accepted, "user_message": message,
                "photo_check": photo_check, "fields": fields, "decision": decision}

    with tempfile.TemporaryDirectory() as workdir:          # holds any converted picture; deleted afterwards
        prepared = prepare_input(path, workdir)
        if prepared["kind"] == "unreadable":
            return answer({"ok": False, "retake": True, "problems": [problem("UNREADABLE_FILE")],
                           "metrics": {"input_type": prepared["input_type"], "reason": prepared["reason"]}},
                          None, None)
        if prepared["kind"] == "text":                       # digital receipt: no picture to judge
            photo_check = {"ok": True, "retake": False, "problems": [],
                           "metrics": {"input_type": prepared["input_type"], "photo_checks": "not applicable"}}
            fields = key_fields(parse_receipt_text(prepared["text"], cfg.stores))
        else:
            photo_check = check_photo(prepared["path"])
            photo_check["metrics"]["input_type"] = prepared["input_type"]
            if photo_check["retake"]:
                return answer(photo_check, None, None)
            fields = read_key_fields(prepared["path"], cfg.stores, debug_dir)

    decision = evaluate_receipt(fields, cfg, previous_transaction_numbers, customer)
    if prepared["kind"] == "image":                          # a retake request makes no sense for pasted text
        check_after_reading(photo_check, decision)
    return answer(photo_check, fields, decision)
