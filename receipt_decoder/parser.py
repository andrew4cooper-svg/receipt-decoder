"""
parser.py - receipt TEXT -> structured fields (extraction only, no business rules).

Input is the raw text of one receipt, from OCR (reader.py) or from a digital receipt (PDF, HTML, text).
Output is a dict of everything printed: store, transaction ids, date/time, line items, totals and every
payment line exactly as printed. Money is kept as integer cents, so there are no float rounding errors.

The parser also runs the receipt's own arithmetic as self-checks (subtotal - discounts + tax = total,
payments = total), so a misread number is visible to the next layer instead of silently passing through.

It deliberately does NOT decide anything: which payments count, whether the store is approved and
whether the receipt is a duplicate are all decided in rules.py.

Expected layout (a common retail POS format; labels are OCR-tolerant):

    <store name lines>
    Store: 100001
    <street> / <City, ST 12345>
    Tel: (555) 010-0199
    Tran. No. 50000001-00000042
    Reg. No. 3
    10/21/26 2:30 PM
    Cashier   NAME
    1   ITEM DESCRIPTION      $24.99
        100000123             <- optional SKU line
    Subtotal: / Discounts: / Sales Tax: / Total:
    <Payment label>:  $42.37
        4242                  <- optional card last 4 digits
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from decimal import Decimal
from difflib import SequenceMatcher

SCHEMA_VERSION = "2.0"

# ----------------------------------------------------------------------------------------------------
# OCR-tolerant building blocks for the label patterns
# ----------------------------------------------------------------------------------------------------
_MONEY = r"-?\$?\s*-?[\d,]+\.\d{2}"          # $9.99, 10.71, $1,234.50, -$5.00
_T = r"[TtIl1|]"                              # OCR often reads the T in "Total"/"Tax"/"Tel" as l, I, 1 or |
_COLON = r"\s*[:;?]?"                         # optional colon, sometimes read as ';' or '?'
_OCR_LOOKALIKES = str.maketrans({"0": "o", "1": "l", "5": "s", "|": "l", "$": "s"})

STORE_NAME_MIN_MATCH = 0.75    # 0..1: how closely the printed header must match a configured store name
STORE_NAME_TIE_MARGIN = 0.05   # if two store names score this close, the printed name is ambiguous


def money_to_cents(raw: str) -> int:
    """'$10.71' -> 1071, '$1,234.50' -> 123450. Decimal avoids float rounding errors."""
    cleaned = raw.replace("$", "").replace(",", "").replace(" ", "")
    return int((Decimal(cleaned) * 100).to_integral_value())


def _squash(text: str) -> str:
    """Lower-case letters only, with common OCR look-alikes mapped back ('0'->'o', '1'->'l', ...)."""
    return re.sub(r"[^a-z]", "", text.lower().translate(_OCR_LOOKALIKES))


def word_match_score(word: str, squashed: str) -> float:
    """Best 0..1 similarity between `word` and any slice of `squashed` of about the same length."""
    best = 0.0
    for size in (len(word) - 1, len(word), len(word) + 1):
        if size < 3:
            continue
        for i in range(len(squashed) - size + 1):
            best = max(best, SequenceMatcher(None, word, squashed[i:i + size]).ratio())
    return best


def within_one_edit(a: str, b: str) -> bool:
    """True if two strings differ by at most ONE inserted, missing or changed character (blur tolerance)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1:]


# ====================================================================================================
# STORE: which approved store printed this receipt?
# ====================================================================================================
# Two clues: the STORE NUMBER (decides) and the printed STORE NAME (validates it).
#   - an exact store number decides the store; the name only confirms it
#   - a number ONE character off an approved number counts only if the name agrees or is unreadable
#   - with no usable number, a clearly readable name decides
# This is reporting only: rules.py still requires an EXACT approved store number to award anything.

def read_store_by_name(header_lines: list[str], stores: dict[str, str]) -> str | None:
    """The store NUMBER whose configured name best matches the printed header, or None if unclear."""
    if not stores:
        return None
    header = _squash(" ".join(header_lines))
    scores = sorted(((word_match_score(_squash(name), header), number) for number, name in stores.items()),
                    reverse=True)
    top, top_number = scores[0]
    second = scores[1][0] if len(scores) > 1 else 0.0
    if top < STORE_NAME_MIN_MATCH or top - second < STORE_NAME_TIE_MARGIN:
        return None
    return top_number


def store_evidence(store_number: str | None, name_match: str | None,
                   stores: dict[str, str]) -> tuple[dict, int]:
    """
    Combine both clues. Returns (decision, strength 0-3); strength lets reader.py weigh OCR variants.
      decision = {"store_name", "store_source", "store_name_match"}
      store_name_match: True = printed name agrees, False = disagrees, None = name unreadable.
    """
    number = re.sub(r"\s+", "", str(store_number)) if store_number else ""
    exact = number if number in stores else None
    near = None
    if number and not exact:
        hits = {k for k in stores if within_one_edit(number, k)}
        near = hits.pop() if len(hits) == 1 else None
    by_number = exact or near

    if by_number:
        agree = None if name_match is None else (name_match == by_number)
        if near and agree is False:            # blurry number AND a name pointing elsewhere: do not guess
            return {"store_name": None, "store_source": None, "store_name_match": False}, 0
        source = "store_number+name" if agree else "store_number"
        strength = 3 if agree else (2 if exact else 1)
        return {"store_name": stores[by_number], "store_source": source, "store_name_match": agree}, strength
    if name_match:
        return {"store_name": stores[name_match], "store_source": "name", "store_name_match": None}, 1
    return {"store_name": None, "store_source": None, "store_name_match": None}, 0


def store_warnings(store: dict, stores: dict[str, str]) -> list[str]:
    """Plain-language warnings when the two store clues disagree or the number was only a near match."""
    number = store.get("store_number")
    if store.get("store_name_match") is False and store.get("store_name"):
        return [f"store: number {number} says {store['store_name']}, but the printed name says another store"]
    if store.get("store_name_match") is False:
        return [f"store: number {number} is not an exact match and the printed name points elsewhere"]
    if (store.get("store_source") or "").startswith("store_number") and number and number not in stores:
        return [f"store: number read as {number} (not exact); matched to {store['store_name']} "
                "because it is one character off"]
    return []


def _parse_store(lines: list[str], full_text: str, stores: dict[str, str], warnings: list[str]) -> dict:
    """Header block: printed name, 'Store: N', street, 'City, ST ZIP', 'Tel: ...'."""
    store = {"header": None, "name_match_number": None, "store_number": None, "store_name": None,
             "store_source": None, "store_name_match": None, "street": None, "city": None,
             "state": None, "zip": None, "phone": None}

    non_empty = [ln.strip() for ln in lines if ln.strip()]
    store_idx = next((i for i, ln in enumerate(non_empty) if re.search(r"Store:", ln)), None)
    tel_idx = next((i for i, ln in enumerate(non_empty) if re.search(rf"{_T}el{_COLON}", ln)), None)
    if non_empty:
        store["header"] = non_empty[0]
        # header = lines above 'Store:' / 'Tel:' (or the first 6 lines if OCR missed both)
        stop = min((i for i in (store_idx, tel_idx) if i is not None), default=6) or 6
        store["name_match_number"] = read_store_by_name(non_empty[:stop], stores)

    m = re.search(r"Store:\s*(\d+)", full_text)
    if m:
        store["store_number"] = m.group(1)
    else:
        # blurry read: tolerate a missing colon and look-alike letters (O->0, l/I->1, B->8, S->5)
        m = re.search(r"Store\s*[:;.#]?\s*([0-9OoIl|BS]{5,8})\b", full_text)
        if m:
            digits = m.group(1).translate(str.maketrans("OoIl|BS", "0011185"))
            if digits.isdigit():
                store["store_number"] = digits

    m = re.search(rf"{_T}el{_COLON}\s*(\(?\d{{3}}\)?[ -]?\d{{3}}[- ]?\d{{4}})", full_text)
    if m:
        store["phone"] = m.group(1)

    # address lines sit between 'Store:' and 'Tel:'
    if store_idx is not None and tel_idx is not None and tel_idx > store_idx:
        street = []
        for ln in non_empty[store_idx + 1: tel_idx]:
            cz = re.match(r"^(?P<city>.+?),\s*(?P<state>[A-Z]{2})\s+(?P<zip>\d{5})(?:-\d{4})?$", ln)
            if cz:
                store["city"], store["state"], store["zip"] = cz["city"], cz["state"], cz["zip"]
            else:
                street.append(ln)
        store["street"] = " ".join(street) or None

    if store["store_number"] is None:
        warnings.append("store_number not found")
    store.update(store_evidence(store["store_number"], store["name_match_number"], stores)[0])
    warnings.extend(store_warnings(store, stores))
    return store


# ====================================================================================================
# TRANSACTION: number, register, date/time, cashier
# ====================================================================================================

def parse_transaction(full_text: str, warnings: list[str], now: datetime | None = None) -> dict:
    """Tran. No., Reg. No., date/time, cashier. `now` bounds the plausible date (default: current time)."""
    txn = {"tran_no": None, "tran_no_source": None, "reg_no": None,
           "local_datetime": None, "datetime_raw": None, "cashier": None}

    # Transaction numbers print as two digit groups joined by a hyphen (e.g. 50000001-00000042).
    # OCR may read the thin hyphen as '.', '_', a dash or a space, or drop it. The 16-digit no-separator
    # case is tried first so the two-group pattern cannot split it in the wrong place.
    # [ \t]+ (not \s+) so a label can never swallow the value from the NEXT line.
    label = r"Tran[.,]?[ \t]*No[.,]?[ \t]+"
    if m := re.search(label + r"(\d{16})\b", full_text):
        txn["tran_no"] = f"{m.group(1)[:8]}-{m.group(1)[8:]}"
    elif m := re.search(label + r"(\d{6,})(?:[ \t]*[-.–—_][ \t]*|[ \t]+)(\d{4,})", full_text):
        txn["tran_no"] = f"{m.group(1)}-{m.group(2)}"
    elif m := re.search(label + r"([0-9][0-9-]*)", full_text):
        txn["tran_no"] = m.group(1)
    else:
        warnings.append("tran_no not found")
    if txn["tran_no"] is not None:
        txn["tran_no_source"] = "text"          # reader.py overwrites this with "barcode" when it decodes one

    if m := re.search(r"Reg\.?[ \t]*No[.,]?[ \t]+(\d+)", full_text):
        txn["reg_no"] = m.group(1)

    # e.g. '10/21/26 2:30 PM' (2- or 4-digit year)
    m = re.search(r"(\d{1,2}/\d{1,2}/\d{2,4})[.,]?[ \t]+(\d{1,2}:\d{2})[ \t]*([AaPp][Mm])", full_text)
    if m:
        raw = f"{m.group(1)} {m.group(2)} {m.group(3).upper()}"
        txn["datetime_raw"] = raw
        year_fmt = "%Y" if len(m.group(1).split("/")[2]) == 4 else "%y"
        try:
            parsed = datetime.strptime(raw, f"%m/%d/{year_fmt} %I:%M %p")
            # a misread digit often gives a real-looking but impossible date (year 2070, a future day)
            if parsed.year < 2000 or parsed > (now or datetime.now()) + timedelta(days=1):
                raise ValueError("date outside the plausible range")
            txn["local_datetime"] = parsed.isoformat()
        except ValueError:
            warnings.append(f"date/time looked wrong: {raw!r}")
    else:
        warnings.append("date/time not found")

    if m := re.search(r"Cash\w{2,4}[ \t]+(\S.*?)[ \t]*$", full_text, re.MULTILINE):
        txn["cashier"] = m.group(1)
    return txn


# ====================================================================================================
# TOTALS, LINE ITEMS, PAYMENTS
# ====================================================================================================

def _parse_totals(lines: list[str], warnings: list[str]) -> tuple[dict, int | None]:
    """
    Subtotal / Discounts (printed only when a discount was given) / Sales Tax / Total.
    Returns (totals, index of the 'Total' line) so the payment scan knows where to start.
    """
    totals = {"subtotal_cents": None, "discount_cents": None, "tax_cents": None, "total_cents": None}
    total_idx: int | None = None
    patterns = (
        ("subtotal_cents", rf"^\s*Sub{_T}otal{_COLON}\s*({_MONEY})\s*$"),
        ("discount_cents", rf"^\s*D[il1|]scounts?{_COLON}\s*({_MONEY})\s*$"),
        ("tax_cents",      rf"^\s*Sales\s*{_T}ax{_COLON}\s*({_MONEY})\s*$"),
        ("total_cents",    rf"^\s*{_T}otal{_COLON}\s*({_MONEY})\s*$"),   # cannot match 'Subtotal'
    )
    for i, ln in enumerate(lines):
        for key, pat in patterns:
            m = re.match(pat, ln, re.IGNORECASE)
            if m and totals[key] is None:
                totals[key] = money_to_cents(m.group(1))
                if key == "discount_cents":
                    totals[key] = abs(totals[key])      # stored as the positive amount taken OFF
                if key == "total_cents":
                    total_idx = i
    for key, name in (("subtotal_cents", "subtotal"), ("tax_cents", "sales tax"), ("total_cents", "total")):
        if totals[key] is None:
            warnings.append(f"{name} not found")
    return totals, total_idx


def _parse_line_items(lines: list[str]) -> list[dict]:
    """Item rows ('1   LOGO TEE BLACK M   $24.99') between the Cashier line and Subtotal, with optional SKU lines."""
    sub_idx = next((i for i, ln in enumerate(lines) if re.match(rf"^\s*Sub{_T}otal", ln, re.IGNORECASE)),
                   len(lines))
    i = next((i + 1 for i, ln in enumerate(lines) if re.match(r"^\s*Cash\w{2,4}\b", ln, re.IGNORECASE)), 0)
    items: list[dict] = []
    while i < sub_idx:
        m = re.match(rf"^\s*(-?\d+)\s+(.+?)\s+({_MONEY})\s*$", lines[i])
        if m:
            sku = None
            j = i + 1
            while j < sub_idx and not lines[j].strip():          # next non-empty line may be a bare SKU
                j += 1
            if j < sub_idx and (sm := re.match(r"^\s*(\d{6,14})\s*$", lines[j])):
                sku, i = sm.group(1), j
            items.append({"quantity": int(m.group(1)), "description": m.group(2).strip(),
                          "sku": sku, "amount_cents": money_to_cents(m.group(3))})
        i += 1
    return items


def _parse_tenders(lines: list[str], total_idx: int | None) -> list[dict]:
    """Payment lines after 'Total' ('Visa:  $42.37', optional last-4 on the next line). Labels kept as printed."""
    if total_idx is None:
        return []
    tenders: list[dict] = []
    for ln in lines[total_idx + 1:]:
        stripped = ln.strip()
        if not stripped:
            continue
        if m := re.match(rf"^([A-Za-z][A-Za-z .&'/-]*?)\s*[:;?]\s*({_MONEY})\s*$", stripped):
            tenders.append({"label": m.group(1).strip(), "last4": None,
                            "amount_cents": money_to_cents(m.group(2))})
        elif re.match(r"^\d{4}$", stripped) and tenders and tenders[-1]["last4"] is None:
            tenders[-1]["last4"] = stripped                      # card last 4 digits under its payment line
        elif tenders:
            break                                                # barcode text / promo block ends the section
    return tenders


def compute_integrity(totals: dict, items: list[dict], tenders: list[dict]) -> dict:
    """The receipt's own arithmetic, as read-quality signals (None = could not be checked)."""
    sub, tax, tot = totals["subtotal_cents"], totals["tax_cents"], totals["total_cents"]
    disc = totals.get("discount_cents") or 0
    return {
        "subtotal_minus_discounts_plus_tax_equals_total":
            None if None in (sub, tax, tot) else (sub - disc + tax == tot),
        "payments_equal_total":
            None if tot is None or not tenders else sum(t["amount_cents"] for t in tenders) == tot,
        # item rows may print the price before or after the discount
        "line_items_equal_subtotal":
            None if sub is None or not items else sum(it["amount_cents"] for it in items) in (sub, sub - disc),
    }


# ====================================================================================================
# PUBLIC API
# ====================================================================================================

def parse_receipt_text(text: str, stores: dict[str, str] | None = None,
                       now: datetime | None = None) -> dict:
    """
    Parse the raw text of ONE receipt into the full extraction dict.
    Never raises on bad input: missing fields come back as None plus a warning.
    """
    stores = stores or {}
    lines = text.splitlines()
    warnings: list[str] = []
    totals, total_idx = _parse_totals(lines, warnings)
    result = {
        "schema_version": SCHEMA_VERSION,
        "store": _parse_store(lines, text, stores, warnings),
        "transaction": parse_transaction(text, warnings, now),
        "line_items": _parse_line_items(lines),
        "totals": totals,
        "tenders": _parse_tenders(lines, total_idx),
        "warnings": warnings,
    }
    if not result["line_items"]:
        warnings.append("no line items found")
    if not result["tenders"]:
        warnings.append("no payment lines found")
    result["integrity"] = compute_integrity(totals, result["line_items"], result["tenders"])
    warnings.extend(f"integrity check failed: {name}" for name, ok in result["integrity"].items() if ok is False)
    return result


def key_fields(extraction: dict) -> dict:
    """
    Slim the full extraction to ONLY what the rules need (the input contract of rules.evaluate_receipt).
    Dropped on purpose: line items, SKUs, cashier, register, address, tax, subtotal.
    """
    totals, integrity, store = extraction["totals"], extraction["integrity"], extraction["store"]
    return {
        "store_number": store["store_number"],
        "store_name": store.get("store_name"),
        "store_source": store.get("store_source"),
        "store_name_match": store.get("store_name_match"),
        "tran_no": extraction["transaction"]["tran_no"],
        "local_datetime": extraction["transaction"]["local_datetime"],
        "total_cents": totals["total_cents"],
        # a refund is a NEGATIVE TOTAL; a returned item on a receipt that still totals positive is fine
        "is_refund": totals["total_cents"] is not None and totals["total_cents"] < 0,
        "tenders": [{"label": t["label"], "last4": t["last4"], "amount_cents": t["amount_cents"]}
                    for t in extraction["tenders"]],
        "checks_pass": integrity["subtotal_minus_discounts_plus_tax_equals_total"] is not False
                       and integrity["payments_equal_total"] is not False,
        "warnings": extraction["warnings"],
    }
