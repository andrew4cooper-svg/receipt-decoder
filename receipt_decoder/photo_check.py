"""
photo_check.py - is the picture good enough to read? Runs FIRST, before any OCR.

It looks at the picture only and, when it is not good enough, says what is wrong in plain words so
the customer can retake it ("too blurry", "too far away", "sideways", ...).

    check = check_photo("photo.jpg")
    check["ok"]          True  -> good enough to read
    check["retake"]      True  -> ask the customer for a new photo
    check["problems"]    [{"code": "TOO_BLURRY", "message": "The photo is blurry. ..."}, ...]
    check["metrics"]     the measurements behind the verdict (for tuning)

Rotation is judged from the direction the receipt's barcode reads (0 upright, +/-90 sideways,
180 upside down). Without a readable barcode no rotation claim is made; a sideways photo then usually
ends as NO_RECEIPT_FOUND, whose message also asks for the receipt to be upright.

THRESHOLDS are starting values measured on a small set of real phone photos plus deliberately blurred,
darkened, rotated and cropped copies of them. Re-tune them on real customer uploads before relying on them.
"""
from __future__ import annotations

import cv2
import numpy as np
import zxingcpp

from .reader import find_text_column, load_photo

MIN_LONG_SIDE_PX = 1500             # original photo smaller than this is too low resolution
MIN_SHORT_SIDE_PX = 1000
MIN_RECEIPT_WIDTH_FRACTION = 0.20   # receipt text narrower than this share of the picture = too far away
EDGE_MARGIN_FRACTION = 0.015        # text closer than this to the left/right/top edge = cut off (bottom ignored)
MIN_PAPER_BRIGHTNESS = 130          # 90th-percentile grey level of the receipt
MIN_TEXT_CONTRAST = 100             # paper brightness minus ink darkness
MIN_SHARPNESS = 60.0                # Laplacian variance of the receipt text, measured at a fixed width
UPRIGHT_TOLERANCE_DEG = 45          # barcode within +/-45 deg of 0 = upright, within 45 of 180 = upside down

# Customer-facing message for every problem code.
MESSAGES = {
    "UNREADABLE_FILE": "We couldn't open that file. Please upload a photo or screenshot of the receipt, "
                       "or a PDF, HTML, text or Word copy of it.",
    "TOO_SMALL": "The photo is too low resolution. Please retake it with your camera's normal photo mode.",
    "SIDEWAYS": "The receipt looks sideways. Please turn your phone or the receipt so the text reads left to right.",
    "UPSIDE_DOWN": "The receipt looks upside down. Please turn it so the store name is at the top.",
    "NO_RECEIPT_FOUND": "We couldn't find a receipt in the photo. Lay it flat and upright, fill the frame, "
                        "and keep the text in focus.",
    "TOO_FAR": "The receipt is too far away. Move closer so it fills most of the screen.",
    "CUT_OFF": "Part of the receipt is cut off. Keep the whole receipt in the frame, including the top.",
    "TOO_DARK": "The photo is too dark. Move to a brighter spot or turn on a light.",
    "LOW_CONTRAST": "Glare, shadow or faded print is hiding the text. Avoid direct light and shadows, "
                    "and keep the receipt flat.",
    "TOO_BLURRY": "The photo is blurry. Hold your phone steady and tap the receipt to focus.",
    "READ_FAILED": "We couldn't read the total or payment on this photo. Please retake it closer, flat and well lit.",
}


def problem(code: str, message: str | None = None) -> dict:
    """One problem entry: its code and the customer-facing message."""
    return {"code": code, "message": message or MESSAGES[code]}


def _barcode_direction(bgr: np.ndarray, original_gray: np.ndarray) -> int | None:
    """Direction the Code39 barcode reads, in degrees, or None if no barcode could be read."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for source in (gray, original_gray):
        for img in (source, cv2.divide(source, cv2.GaussianBlur(source, (0, 0), 40), scale=255)):  # + flattened
            hits = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.Code39)
            if hits:
                return int(hits[0].rotation)
    return None


def check_photo(path: str) -> dict:
    """
    Check one photo. Returns {"ok", "retake", "problems", "metrics"}.
    Never raises for a bad photo: a file that cannot be opened is reported as UNREADABLE_FILE.
    Each stage stops early when later measurements would be meaningless (e.g. on a sideways photo).
    """
    problems: list[dict] = []
    metrics: dict = {}

    def result() -> dict:
        return {"ok": not problems, "retake": bool(problems), "problems": problems, "metrics": metrics}

    # ---- 1. can it be opened, and is it big enough? ----
    try:
        bgr, original_gray = load_photo(path)
    except (OSError, ValueError):
        problems.append(problem("UNREADABLE_FILE"))
        return result()
    h, w = original_gray.shape
    metrics["original_size"] = [int(w), int(h)]
    if max(w, h) < MIN_LONG_SIDE_PX or min(w, h) < MIN_SHORT_SIDE_PX:
        problems.append(problem("TOO_SMALL"))
        return result()

    # ---- 2. the right way round? ----
    direction = _barcode_direction(bgr, original_gray)
    metrics["barcode_direction_deg"] = direction
    if direction is not None and abs(direction) > 180 - UPRIGHT_TOLERANCE_DEG:
        problems.append(problem("UPSIDE_DOWN"))
        return result()
    if direction is not None and abs(direction) > UPRIGHT_TOLERANCE_DEG:
        problems.append(problem("SIDEWAYS"))
        return result()

    # ---- 3. is there a receipt, and is it close enough? ----
    found = find_text_column(bgr)
    if found is None:
        # text too small to detect usually means the camera was too far away: look again enlarged
        enlarged = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        problems.append(problem("TOO_FAR" if find_text_column(enlarged) is not None else "NO_RECEIPT_FOUND"))
        return result()
    gray, (x0, y0, x1, y1) = found
    height, width = gray.shape
    metrics["receipt_width_fraction"] = round((x1 - x0) / width, 3)
    if (x1 - x0) / width < MIN_RECEIPT_WIDTH_FRACTION:
        problems.append(problem("TOO_FAR"))

    # ---- 4. the whole receipt in the frame? ----
    margins = {"left": x0 / width, "right": (width - x1) / width, "top": y0 / height}
    metrics["edge_margins"] = {k: round(v, 3) for k, v in margins.items()}
    if min(margins.values()) < EDGE_MARGIN_FRACTION:
        problems.append(problem("CUT_OFF"))

    # ---- 5. light and focus, measured on the receipt itself ----
    crop = gray[y0:y1, x0:x1]
    brightness = float(np.percentile(crop, 90))
    contrast = brightness - float(np.percentile(crop, 1))
    ratio = 1200 / crop.shape[1]                      # fixed width so sharpness compares fairly across photos
    sharpness = float(cv2.Laplacian(cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA),
                                    cv2.CV_64F).var())
    metrics.update(paper_brightness=round(brightness, 1), text_contrast=round(contrast, 1),
                   sharpness=round(sharpness, 1))
    if brightness < MIN_PAPER_BRIGHTNESS:
        problems.append(problem("TOO_DARK"))           # a dark photo also measures as blurry: report the light
    else:
        if contrast < MIN_TEXT_CONTRAST:
            problems.append(problem("LOW_CONTRAST"))
        if sharpness < MIN_SHARPNESS:
            problems.append(problem("TOO_BLURRY"))
    return result()


def check_after_reading(photo_check: dict, decision: dict) -> dict:
    """
    The photo passed, but the receipt still could not be read (missing / inconsistent values):
    add a READ_FAILED problem whose message names exactly what is missing. Not added for a known
    duplicate (a new photo would not help). Updates and returns `photo_check`.
    """
    codes = {r["code"] for r in decision["reasons"]}
    already = any(p["code"] == "READ_FAILED" for p in photo_check["problems"])
    if codes & {"READ_QUALITY", "NO_PAYMENT_FOUND", "STORE_NOT_READ"} and "DUPLICATE_TRANSACTION" not in codes \
            and not already:
        photo_check["problems"].append(problem("READ_FAILED", decision.get("rescan_message")))
        photo_check["ok"], photo_check["retake"] = False, True
    return photo_check
