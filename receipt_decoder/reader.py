"""
reader.py - receipt PHOTO -> key fields (OCR with Tesseract, barcode with zxing-cpp).

Pipeline
  1. load_photo           read the photo, fix phone rotation (EXIF), normalise its size
  2. find_text_column     find the receipt by its TEXT lines (paper and desk are often the same colour,
                          so edge detection fails), measure the tilt and locate the receipt column
  3. straighten_and_crop  rotate, crop and flatten the lighting so the text is near-black on white
  4. segment_fragments    split the receipt into small text fragments (a label like "Subtotal:" and its
                          right-aligned value are separate fragments)
  5. ocr_fragment         straighten EACH fragment on its own (paper curls, so one rotation is not enough)
                          and read it with Tesseract; number-like fragments are read several ways
  6. rebuild_text         stitch fragments back into receipt lines, once per reading variant
  7. choose_result        parse every variant (parser.py), keep the one whose arithmetic checks out and
                          take a majority vote on fields that have no arithmetic check
  8. barcode              the Code39 barcode encodes the transaction number exactly; it beats OCR

No business rules live here (see rules.py).
"""
from __future__ import annotations

import copy
import itertools
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytesseract
import zxingcpp
from PIL import Image, ImageOps

from .parser import compute_integrity, key_fields, parse_receipt_text, parse_transaction, store_evidence, store_warnings

# ----------------------------------------------------------------------------------------------------
# Tunable constants (tuned on ~2600px-tall phone photos; every photo is normalised to that size first)
# ----------------------------------------------------------------------------------------------------
NORMALISED_LONG_SIDE = 2600   # px: the photo is resized so its long side is this
OUTPUT_WIDTH = 1800           # px: width of the cropped, straightened receipt
MIN_TEXT_LINES = 5            # fewer text lines than this = no receipt found
MAX_FRAGMENT_HEIGHT = 110     # px: taller blobs are barcodes / QR codes / big promo text
MIN_FRAGMENT_WIDTH = 14       # px: ignore specks
READ_VARIANTS = [(1.0, False), (0.85, False), (1.2, False), (1.0, True)]   # (scale, sharpen) per reading

# The digits-only pass is trusted only when its result matches one of these strict shapes.
_ID_PATTERNS = [
    re.compile(r"^-?\$?[\d,]+\.\d{2}$"),     # money            $10.71
    re.compile(r"^\d{6,}[-.]\d{4,}$"),        # transaction no.  50000001-00000042 (hyphen may read as '.')
    re.compile(r"^\d{4,}$"),                  # long digits      SKU, card last 4
    re.compile(r"^\d{1,2}$"),                 # quantity
]
_DATE_PATTERN = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*[AP]M$")
_DATE_HINT = re.compile(r"\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{2,4}")
# Separate whitelists on purpose: '/' is needed for dates but must NOT be allowed in money,
# or a slashed 7 in the receipt font reads as '/'.
_MONEY_WHITELIST = "0123456789$.,-"
_DATE_WHITELIST = "0123456789/: APM"
_TRAN_NO = re.compile(r"^\d{6,}-\d{4,}$")


class TesseractMissingError(RuntimeError):
    """The Tesseract OCR program is not installed (it is a system program, not a pip package)."""


def require_tesseract() -> None:
    """Fail early with install instructions instead of an obscure error deep inside the reader."""
    if shutil.which("tesseract") is None:
        raise TesseractMissingError(
            "Tesseract OCR is not installed. Debian/Ubuntu: apt-get install tesseract-ocr | "
            "macOS: brew install tesseract | Windows: the UB-Mannheim installer.")


@dataclass
class Fragment:
    """One small piece of text on the receipt and where it sits."""
    x: int
    y: int
    w: int
    h: int
    label: int = 0                                  # id of this fragment's blob in the label image
    readings: list[str] = field(default_factory=list)   # one OCR reading per READ_VARIANTS entry

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


# ====================================================================================================
# 1-3. LOAD, FIND, STRAIGHTEN (shared with photo_check.py)
# ====================================================================================================

def load_photo(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(BGR photo at the normalised size, grey photo at the ORIGINAL size), honouring EXIF rotation."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    original_gray = np.array(img.convert("L"))
    bgr = np.array(img)[:, :, ::-1].copy()
    scale = NORMALISED_LONG_SIDE / max(bgr.shape[:2])
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=interp), original_gray


def _ink_mask(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Black-hat transform: keeps thin dark strokes (printed text), drops large dark areas."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    return cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _text_lines(gray: np.ndarray):
    """Merge ink into wide horizontal blobs (one per text line). Returns ([(id, x, y, w, h)], label image)."""
    merged = cv2.dilate(_ink_mask(gray, 25), cv2.getStructuringElement(cv2.MORPH_RECT, (45, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    lines = [(i, *stats[i][:4]) for i in range(1, n)
             if stats[i][2] > 120 and 8 < stats[i][3] < 120 and stats[i][2] / stats[i][3] > 3]
    return lines, labels


def _angle_of(points: np.ndarray) -> tuple[float, float]:
    """(tilt in degrees, length/width ratio) of a cloud of ink pixels."""
    _, (rw, rh), angle = cv2.minAreaRect(points)
    if rw < rh:
        angle -= 90
    while angle > 45:
        angle -= 90
    while angle <= -45:
        angle += 90
    return float(angle), max(rw, rh) / max(1.0, min(rw, rh))


def _rotate(img: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=border)


def find_text_column(bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """
    Straighten the photo by the median text-line tilt, then return (grey straightened photo,
    (x0, y0, x1, y1) of the column holding the most text lines), or None if no receipt text is found.
    The densest column is the receipt; card terminals, notepads etc. in the shot have only a few lines.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lines, labels = _text_lines(gray)
    if len(lines) < MIN_TEXT_LINES:
        return None
    skew = float(np.median([_angle_of(np.column_stack(np.where(labels == ln[0])[::-1]).astype(np.float32))[0]
                            for ln in lines]))
    gray = cv2.cvtColor(_rotate(bgr, skew, (255, 255, 255)), cv2.COLOR_BGR2GRAY)
    lines, _ = _text_lines(gray)
    if len(lines) < MIN_TEXT_LINES:
        return None
    width = gray.shape[1]
    best: list = []
    for _, bx, _by, bw, _bh in lines:
        centre = bx + bw / 2
        group = [ln for ln in lines if abs((ln[1] + ln[3] / 2) - centre) < 0.22 * width]
        if len(group) > len(best):
            best = group
    box = (min(ln[1] for ln in best), min(ln[2] for ln in best),
           max(ln[1] + ln[3] for ln in best), max(ln[2] + ln[4] for ln in best))
    return gray, box


def straighten_and_crop(bgr: np.ndarray) -> np.ndarray | None:
    """Upright, cropped, upscaled, evenly lit grey image of just the receipt (None if none found)."""
    found = find_text_column(bgr)
    if found is None:
        return None
    gray, (x0, y0, x1, y1) = found
    pad = 40
    crop = gray[max(0, y0 - pad): min(gray.shape[0], y1 + pad), max(0, x0 - pad): min(gray.shape[1], x1 + pad)]
    crop = cv2.resize(crop, None, fx=OUTPUT_WIDTH / crop.shape[1], fy=OUTPUT_WIDTH / crop.shape[1],
                      interpolation=cv2.INTER_CUBIC)
    # flatten shadows / glare gradients, then stretch contrast: paper -> white, text -> black
    flat = cv2.divide(crop, cv2.GaussianBlur(crop, (0, 0), 40), scale=255)
    lo, hi = np.percentile(flat, (1, 99))
    return np.clip((flat.astype(np.float32) - lo) * 255.0 / max(1.0, hi - lo), 0, 255).astype(np.uint8)


# ====================================================================================================
# 4-5. FRAGMENTS AND OCR
# ====================================================================================================

def segment_fragments(clean: np.ndarray) -> tuple[list[Fragment], np.ndarray, np.ndarray]:
    """Split the receipt into fragments. 70px horizontal dilation joins a phrase but not a label to its value."""
    mask = _ink_mask(clean, 31)
    merged = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (70, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    frags = [Fragment(int(x), int(y), int(w), int(h), label=i)
             for i, (x, y, w, h, _a) in enumerate(stats) if i
             and w >= MIN_FRAGMENT_WIDTH and 12 <= h <= MAX_FRAGMENT_HEIGHT]
    return frags, mask, labels


def _tesseract(img: np.ndarray, whitelist: str | None = None) -> str:
    cfg = "--psm 7" + (f" -c tessedit_char_whitelist={whitelist}" if whitelist else "")
    return re.sub(r"\s+", " ", pytesseract.image_to_string(img, config=cfg)).strip()


def _variant(img: np.ndarray, scale: float, sharpen: bool) -> np.ndarray:
    """One re-rendering of a fragment: resized and optionally unsharp-masked."""
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 3), -0.8, 0) if sharpen else img


def _looks_numeric(text: str) -> bool:
    """Mostly digits / currency punctuation, so a digits-only re-read is safe."""
    chars = re.sub(r"\s", "", text)
    return bool(chars) and sum(c.isdigit() or c in "$.,-:/" for c in chars) / len(chars) >= 0.6


def _read_numeric(img: np.ndarray, general: str) -> str:
    """Digits-only re-read of a numeric fragment; keeps `general` unless the strict read has a valid shape."""
    if _DATE_HINT.search(general):
        candidate, patterns = _tesseract(img, _DATE_WHITELIST), [_DATE_PATTERN]
    else:
        candidate, patterns = _tesseract(img, _MONEY_WHITELIST), _ID_PATTERNS
    long_enough = len(candidate.replace(" ", "")) >= 0.7 * len(general.replace(" ", ""))
    return candidate if long_enough and any(p.match(candidate) for p in patterns) else general


# ---- AM / PM --------------------------------------------------------------------------------------
# Tesseract often turns the small letters "PM" into "VM", "TM" or "1M". So the two letters are read
# SEPARATELY by two independent methods that must agree:
#   1. OCR with an A/P/M-only whitelist at several sizes;
#   2. a SHAPE test on the first letter: "A" is narrow at the top and wide at the bottom, "P" the reverse.
# If they disagree, nothing is guessed: the time stays unread and the customer is asked to rescan.
MERIDIEM_SCALES = (1.0, 2.0, 3.0)
MERIDIEM_MIN_GAP = 0.3       # word gap before the letters, as a fraction of the text height
SHAPE_P_MAX = -0.35          # shape score at or below this = "P"
SHAPE_A_MIN = 0.08           # shape score at or above this = "A"
SHAPE_STRONG = 0.45          # |score| needed to trust the shape alone when OCR read nothing


def _meridiem_shape_score(letters_ink: np.ndarray) -> float | None:
    """Bottom width minus top width of the FIRST letter (positive = 'A', negative = 'P'); None if unusable."""
    xs = np.where((letters_ink > 0).any(axis=0))[0]
    ys = np.where((letters_ink > 0).any(axis=1))[0]
    if len(xs) < 6 or len(ys) < 6:
        return None
    box = letters_ink[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1]
    glyph = box[:, : int(round(box.shape[1] * 0.47))]        # fixed-width font: first letter = left half
    band = max(1, int(glyph.shape[0] * 0.25))

    def spread(rows: np.ndarray) -> float:
        cols = np.where((rows > 0).any(axis=0))[0]
        return 0.0 if len(cols) == 0 else (cols[-1] - cols[0] + 1) / glyph.shape[1]

    return spread(glyph[-band:]) - spread(glyph[:band])


def _read_meridiem(crop: np.ndarray) -> str | None:
    """'AM' / 'PM' read from the end of a date-time fragment, or None if it cannot be read reliably."""
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    xs = np.where((ink > 0).any(axis=0))[0]
    ys = np.where((ink > 0).any(axis=1))[0]
    if len(xs) < 10 or len(ys) < 5:
        return None
    gaps = [(int(xs[i + 1] - xs[i]), int(xs[i + 1])) for i in range(len(xs) - 1) if xs[i] > crop.shape[1] * 0.5]
    if not gaps:
        return None
    gap, start = max(gaps)                                   # the word gap before the AM/PM letters
    if gap < MERIDIEM_MIN_GAP * (ys[-1] - ys[0] + 1):
        return None

    score = _meridiem_shape_score(ink[:, start: int(xs[-1]) + 1])
    shape = None if score is None else ("PM" if score <= SHAPE_P_MAX else "AM" if score >= SHAPE_A_MIN else None)

    letters = crop[:, max(0, start - 8): min(crop.shape[1], int(xs[-1]) + 9)]
    votes: Counter = Counter()
    for scale in MERIDIEM_SCALES:
        img = cv2.copyMakeBorder(cv2.resize(letters, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                                 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)
        for v in (img, _variant(img, 1.0, True)):
            answer = _tesseract(v, "APM").replace(" ", "")
            if answer in ("AM", "PM"):
                votes[answer] += 1
    ranked = votes.most_common()
    ocr = ranked[0][0] if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]) else None   # tie = no answer

    if shape and ocr:
        return shape if shape == ocr else None               # both methods read: they must agree
    if shape and not votes and abs(score) >= SHAPE_STRONG:
        return shape                                         # OCR read nothing; the shape is unmistakable
    return None


def _force_meridiem(reading: str, meridiem: str) -> str:
    """'10/21/26 2:30 VM' -> '10/21/26 2:30 PM' using the separately read AM/PM."""
    return re.sub(r"(\d{1,2}\s*:\s*\d{2})\s*\S*\s*$", rf"\1 {meridiem}", reading)


# ---- date-time consensus --------------------------------------------------------------------------
# The date/time has no arithmetic check, so one misread digit ("2:34" -> "2:54") would go unnoticed.
# The date line is re-read at several sizes and used only if a clear majority agree.
DATE_REREADS = [(s, sh) for sh in (False, True) for s in (0.85, 1.0, 1.2, 1.5)]
DATE_CONSENSUS = 0.6


def _date_consensus(readings: list[str]) -> str | None:
    """The date-time text most readings agree on, or None if there is no clear majority."""
    seen: Counter = Counter()
    text_for: dict = {}
    for r in readings:
        txn = parse_transaction(r, [])
        if txn["local_datetime"]:
            seen[txn["local_datetime"]] += 1
            text_for.setdefault(txn["local_datetime"], txn["datetime_raw"])
    if not seen:
        return None
    iso, n = seen.most_common(1)[0]
    return text_for[iso] if n >= DATE_CONSENSUS * len(readings) else None


def ocr_fragment(clean: np.ndarray, mask: np.ndarray, labels: np.ndarray, f: Fragment) -> list[str]:
    """
    OCR one fragment; returns one reading per READ_VARIANTS entry.
      text fragments (names, labels): read once, same reading for every variant
      number-like fragments: every variant is re-rendered and read twice (general + digits-only),
      so the voting step in choose_result has real alternatives
    """
    pad = 18
    y0, y1 = max(0, f.y - pad), min(clean.shape[0], f.y + f.h + pad)
    x0, x1 = max(0, f.x - pad), min(clean.shape[1], f.x + f.w + pad)

    # A tilted line's box overlaps its neighbours: keep only THIS fragment's pixels (plus a small margin)
    # and paint everything else white, so neighbouring text confuses neither the tilt nor the OCR.
    lab, ink = labels[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    own = (lab == f.label).astype(np.uint8)
    keep = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))) > 0
    other_ink = ((ink > 0) & (lab != f.label)).astype(np.uint8)
    keep &= cv2.dilate(other_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) == 0
    crop = np.where(keep, clean[y0:y1, x0:x1], 255).astype(np.uint8)

    pts = cv2.findNonZero(np.where(own > 0, ink, 0).astype(np.uint8))
    if pts is not None and len(pts) >= 30:                   # straighten by this fragment's own tilt
        angle, ratio = _angle_of(pts)
        if ratio >= 4 and abs(angle) >= 0.3:
            crop = _rotate(crop, angle, 255)
    crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    general = _tesseract(crop)
    if not _looks_numeric(general):
        return [general] * len(READ_VARIANTS)

    readings = []
    for scale, sharpen in READ_VARIANTS:
        v = _variant(crop, scale, sharpen)
        readings.append(_read_numeric(v, general if (scale == 1.0 and not sharpen) else _tesseract(v)))

    if _DATE_HINT.search(general):                           # date line: AM/PM on its own + many re-reads
        meridiem = _read_meridiem(crop)
        if meridiem:
            readings = [_force_meridiem(r, meridiem) for r in readings]
        extra = []
        for scale, sharpen in DATE_REREADS:
            v = _variant(crop, scale, sharpen)
            r = _read_numeric(v, _tesseract(v))
            extra.append(_force_meridiem(r, meridiem) if meridiem else r)
        if agreed := _date_consensus(readings + extra):
            readings = [agreed] * len(READ_VARIANTS)
    return readings


def rebuild_text(frags: list[Fragment], variant: int = 0) -> str:
    """Group fragments into rows by vertical position (with tilt tolerance), left to right, one variant."""
    items = [(f, f.readings[variant]) for f in frags if f.readings and f.readings[variant].strip()]
    if not items:
        return ""
    tolerance = 0.6 * sorted(f.h for f, _ in items)[len(items) // 2]
    rows: list[list[tuple[Fragment, str]]] = []
    for f, t in sorted(items, key=lambda it: it[0].cy):
        for row in rows:
            if abs(f.cy - float(np.mean([r[0].cy for r in row]))) <= tolerance:
                row.append((f, t))
                break
        else:
            rows.append([(f, t)])
    rows.sort(key=lambda r: float(np.mean([f.cy for f, _ in r])))
    return "\n".join("    ".join(t for _, t in sorted(r, key=lambda it: it[0].x)) for r in rows)


# ====================================================================================================
# 7. CHOOSE / VOTE BETWEEN READING VARIANTS
# ====================================================================================================

def _quality(result: dict) -> tuple:
    """Rank a parse: passed arithmetic checks first, then key fields found, then fewer warnings."""
    checks = result["integrity"].values()
    found = sum([result["transaction"]["tran_no"] is not None,
                 result["transaction"]["local_datetime"] is not None,
                 result["store"]["store_number"] is not None,
                 bool(result["line_items"]), bool(result["tenders"])])
    return (sum(v is True for v in checks) - 2 * sum(v is False for v in checks), found, -len(result["warnings"]))


def _majority(values: list) -> tuple[object | None, int, int]:
    """(winner, votes for the winner, total non-None votes)."""
    votes = Counter(v for v in values if v is not None)
    if not votes:
        return None, 0, 0
    winner, n = votes.most_common(1)[0]
    return winner, n, sum(votes.values())


def choose_result(parses: list[dict], stores: dict[str, str]) -> dict:
    """
    Start from the best parse, then replace fields with NO arithmetic check (transaction number,
    register, store number, store, date/time, first SKU) by the majority across all variants, and
    reconcile money so the receipt's arithmetic holds. Disagreements are reported in `warnings`.
    """
    result = copy.deepcopy(max(parses, key=_quality))
    warnings = result["warnings"]

    def vote(label: str, section: str, key: str, clear_warning: str | None = None) -> None:
        winner, n, total = _majority([p[section][key] for p in parses])
        if winner is None:
            return
        result[section][key] = winner
        if clear_warning in warnings:
            warnings.remove(clear_warning)
        if n < total:
            warnings.append(f"{label}: readings disagreed ({n} of {total} agree)")

    vote("tran_no", "transaction", "tran_no", "tran_no not found")
    vote("reg_no", "transaction", "reg_no")
    vote("store_number", "store", "store_number", "store_number not found")

    # store: each reading decides from BOTH clues; the store with the most total strength wins,
    # so one blurry reading cannot outvote two good ones
    weight: Counter = Counter()
    best_for: dict = {}
    for p in parses:
        decision, strength = store_evidence(p["store"]["store_number"], p["store"]["name_match_number"], stores)
        if decision["store_name"]:
            weight[decision["store_name"]] += strength
            if strength > best_for.get(decision["store_name"], (None, -1))[1]:
                best_for[decision["store_name"]] = (decision, strength)
    result["store"].update(best_for[weight.most_common(1)[0][0]][0] if weight
                           else store_evidence(None, None, stores)[0])
    result["store"]["name_match_number"] = _majority([p["store"]["name_match_number"] for p in parses])[0]
    warnings[:] = [w for w in warnings if not w.startswith("store:")] + store_warnings(result["store"], stores)

    # date/time: accepted only when at least 75% of the readings agree; otherwise left unread, not guessed
    winner, n, _ = _majority([p["transaction"]["local_datetime"] for p in parses])
    txn = result["transaction"]
    if winner is not None and n >= -(-3 * len(parses) // 4):
        txn["local_datetime"] = winner
        txn["datetime_raw"] = next(p["transaction"]["datetime_raw"] for p in parses
                                   if p["transaction"]["local_datetime"] == winner)
        if "date/time not found" in warnings:
            warnings.remove("date/time not found")
        if n < len(parses):
            warnings.append(f"date/time: readings disagreed ({n} of {len(parses)} agree)")
    else:
        txn["local_datetime"] = txn["datetime_raw"] = None
        if "date/time not found" not in warnings:
            warnings.append("date/time not found")
        if winner is not None:
            warnings.append(f"date/time: readings disagreed ({n} of {len(parses)} agree), so it was not used")

    if result["line_items"]:
        winner, n, total = _majority([p["line_items"][0]["sku"] for p in parses if p["line_items"]])
        if winner is not None:
            result["line_items"][0]["sku"] = winner
            if n < total:
                warnings.append(f"sku: readings disagreed ({n} of {total} agree)")

    _reconcile_money(parses, result)
    _refresh_integrity(result)
    return result


def _reconcile_money(parses: list[dict], result: dict) -> None:
    """
    Digit misreads (7 read as 1, etc.) usually hit different fragments in different variants. From ALL
    readings, pick the subtotal / discount / tax / total / payment amounts that satisfy the receipt's
    own arithmetic (subtotal - discounts + tax = total, payments = total), preferring the values most
    readings agree on. Edits `result` in place.
    """
    def counts(get) -> Counter:
        return Counter(v for v in (get(p) for p in parses) if v is not None)

    sub_c = counts(lambda p: p["totals"]["subtotal_cents"])
    disc_c = counts(lambda p: p["totals"]["discount_cents"])
    tax_c = counts(lambda p: p["totals"]["tax_cents"])
    tot_c = counts(lambda p: p["totals"]["total_cents"])
    pay_c = counts(lambda p: sum(t["amount_cents"] for t in p["tenders"]) if p["tenders"] else None)

    best = None
    for sub, disc in itertools.product(sub_c, disc_c or [None]):          # None = no Discounts line
        net = sub - (disc or 0)
        # candidate taxes also come from (total - net), so one consistently misread tax line cannot hide the answer
        for tax in set(tax_c) | {t - net for t in (*tot_c, *pay_c) if t >= net}:
            tot = net + tax
            rank = (int(tot in pay_c), sub_c[sub] + disc_c.get(disc, 0) + tax_c.get(tax, 0)
                    + tot_c.get(tot, 0) + pay_c.get(tot, 0))
            if best is None or rank > best[0]:
                best = (rank, sub, disc, tax, tot)
    if best:
        result["totals"] = dict(zip(("subtotal_cents", "discount_cents", "tax_cents", "total_cents"),
                                    best[1:], strict=True))

    # payment amounts: the most-agreed combination that adds up to the total
    total = result["totals"]["total_cents"]
    sizes = Counter(len(p["tenders"]) for p in parses if p["tenders"])
    if sizes and total is not None:
        n = sizes.most_common(1)[0][0]
        same = [p["tenders"] for p in parses if len(p["tenders"]) == n]
        amounts = [Counter(t[i]["amount_cents"] for t in same) for i in range(n)]
        best_combo = max(((sum(amounts[i][a] for i, a in enumerate(c)), c)
                          for c in itertools.product(*amounts) if sum(c) == total), default=None)
        if best_combo:
            result["tenders"] = [{"label": _majority([t[i]["label"] for t in same])[0],
                                  "last4": _majority([t[i]["last4"] for t in same])[0],
                                  "amount_cents": amt} for i, amt in enumerate(best_combo[1])]

    # a single line item must equal the subtotal (only when no discount has to be accounted for)
    sub = result["totals"]["subtotal_cents"]
    if len(result["line_items"]) == 1 and sub is not None and not result["totals"]["discount_cents"]:
        if any(p["line_items"] and p["line_items"][0]["amount_cents"] == sub for p in parses):
            result["line_items"][0]["amount_cents"] = sub


def _refresh_integrity(result: dict) -> None:
    """Recompute the arithmetic checks and drop warnings that are no longer true."""
    result["integrity"] = compute_integrity(result["totals"], result["line_items"], result["tenders"])
    resolved = {"subtotal not found": "subtotal_cents", "sales tax not found": "tax_cents",
                "total not found": "total_cents"}
    result["warnings"] = [w for w in result["warnings"]
                          if not w.startswith("integrity check failed")
                          and not (w in resolved and result["totals"][resolved[w]] is not None)
                          and not (w == "no payment lines found" and result["tenders"])]
    result["warnings"] += [f"integrity check failed: {k}" for k, ok in result["integrity"].items() if ok is False]


# ====================================================================================================
# 8. BARCODE + PUBLIC API
# ====================================================================================================

def decode_transaction_barcode(sources: list[np.ndarray]) -> str | None:
    """
    The transaction number from the receipt's Code39 barcode (exact), trying several renderings.
    Only values shaped like a transaction number are accepted, so a stray decode is never returned.
    """
    for img in sources:
        for hit in zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.Code39):
            if _TRAN_NO.match(hit.text):
                return hit.text
    return None


def read_receipt_photo(path: str, stores: dict[str, str] | None = None,
                       debug_dir: str | None = None) -> dict:
    """Photo -> full extraction dict (same shape as parser.parse_receipt_text). Needs Tesseract."""
    require_tesseract()
    stores = stores or {}
    bgr, original_gray = load_photo(path)
    clean = straighten_and_crop(bgr)

    if clean is None:
        result = parse_receipt_text("", stores)
        result["warnings"].insert(0, "no receipt text detected in image")
    else:
        frags, mask, labels = segment_fragments(clean)
        for f in frags:
            f.readings = ocr_fragment(clean, mask, labels, f)
        texts = [rebuild_text(frags, k) for k in range(len(READ_VARIANTS))]
        result = choose_result([parse_receipt_text(t, stores) for t in texts], stores)
        if debug_dir:                                        # optional: cleaned image + fragment boxes
            out = Path(debug_dir)
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{Path(path).stem}_clean.png"), clean)
            overlay = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            for f in frags:
                cv2.rectangle(overlay, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 0, 255), 2)
            cv2.imwrite(str(out / f"{Path(path).stem}_fragments.png"), overlay)

    # the barcode is an exact read of the transaction number: prefer it over OCR
    sources = ([clean] if clean is not None else []) + [original_gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)]
    txn = result["transaction"]
    if barcode := decode_transaction_barcode(sources):
        txn["tran_no"], txn["tran_no_source"] = barcode, "barcode"
        result["warnings"] = [w for w in result["warnings"] if not w.startswith("tran_no")]
    elif txn["tran_no"] is not None:
        result["warnings"].append("tran_no taken from OCR only (barcode could not be decoded)")
    return result


def read_key_fields(path: str, stores: dict[str, str] | None = None, debug_dir: str | None = None) -> dict:
    """Photo -> the slim key-fields dict that rules.evaluate_receipt takes."""
    return key_fields(read_receipt_photo(path, stores, debug_dir))
