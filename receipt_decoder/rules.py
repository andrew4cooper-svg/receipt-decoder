"""
rules.py - key fields -> eligibility decision + loyalty record. No OCR, no files.

INPUT  the key-fields dict from parser.key_fields / reader.read_key_fields
OUTPUT a decision dict:
    decision            "eligible" | "rejected" | "needs_review"
    reasons             every failed rule (code + plain-English detail)
    missing_fields      every required value that could not be read
    user_message        ONE plain sentence for the customer, every time
    rescan_message      what to rescan and why (None when nothing is missing)
    eligible_amount     card-paid amount, tax included ("$0.00" unless eligible)
    excluded_amount     total of excluded-tender payments
    loyalty_record      transaction number, balance, date/time, card last 4 + open slots (tier, earn_rate, email)
    fraud_check         duplicate-transaction result
    tenders             each payment line: printed amount, classification and the value it is given
    rules               pass / fail / skipped for every rule

THE RULES (all are checked every time; every failure is reported)
    read_quality  total, transaction number, date/time and card last 4 were read, payments add up to the
                  total, and the receipt's own arithmetic passed when it was read
    store         (only when stores are configured) the EXACT store number is an approved store
    refund        refunds / returns earn nothing
    tender        only credit/debit cards and mobile wallets earn; gift cards are allowed but earn nothing;
                  anything unrecognised is flagged instead of guessed
    excluded      (only when excluded_tenders is configured) an excluded payment of any size voids the
                  whole receipt, or just its own line if excluded_voids_receipt is False
    duplicate     the FULL transaction number must not already have been awarded. The caller passes the
                  list of awarded numbers in; this module stores nothing. No list = rule skipped.

Money in the output is text in dollars ("$1,234.56"), as the downstream loyalty system expects.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from .config import DecoderConfig, normalise_label
from .parser import within_one_edit, word_match_score

DECISION_SCHEMA_VERSION = "2.0"

# HARD codes: the receipt definitely earns nothing -> always "rejected".
HARD_CODES = {"REFUND", "NO_PAYMENT_FOUND", "NO_CARD_PAYMENT", "EXCLUDED_TENDER",
              "DUPLICATE_TRANSACTION", "STORE_NOT_APPROVED"}
# SOFT codes: the read is uncertain -> "rejected", or "needs_review" if configured.
SOFT_CODES = {"READ_QUALITY", "UNKNOWN_TENDER", "STORE_NOT_READ"}

CUSTOMER_SLOTS = ("tier", "earn_rate", "email")       # open slots a later layer may fill in
REQUIRED_FIELDS = ("store_number", "tran_no", "local_datetime", "total_cents", "is_refund", "tenders", "checks_pass")
REQUIRED_TENDER_FIELDS = ("label", "last4", "amount_cents")
WALLET_FUZZY_MIN = 0.85                               # typo tolerance for long wallet names ("Apple Pav")

# One sentence per rejection reason, in the order they are shown to the customer.
REJECTION_MESSAGES = {
    "STORE_NOT_APPROVED": "This receipt can't be accepted because it is not from an approved store.",
    "EXCLUDED_TENDER": "This receipt can't be accepted because it was paid with a payment type that doesn't "
                       "earn rewards.",
    "NO_CARD_PAYMENT": "This receipt can't be accepted because it was not paid with a credit card, debit card "
                       "or mobile wallet.",
    "UNKNOWN_TENDER": "This receipt can't be accepted because it includes a payment type we don't accept. "
                      "Only credit cards, debit cards and mobile wallets count.",
    "REFUND": "This receipt can't be accepted because it is a refund or return.",
    "DUPLICATE_TRANSACTION": "This receipt has already been submitted, so it can't be accepted again.",
}


class InputError(ValueError):
    """The key-fields dict is missing something or has the wrong shape."""


# ====================================================================================================
# HELPERS
# ====================================================================================================

def _has_word(label: str, words: frozenset) -> bool:
    """Whole-word / phrase match: 'card' matches 'Debit Card' but not 'Cardigan'."""
    return any(re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", label) for w in words)


def is_mobile_wallet(label: str, cfg: DecoderConfig) -> bool:
    """Apple Pay, Google Pay, PayPal, Cash App, ... (exact words, or a close OCR misspelling of a long name)."""
    label = normalise_label(label)
    if _has_word(label, cfg.wallet_words):
        return True
    squashed = re.sub(r"[^a-z]", "", label)
    # fuzzy only for long names; short ones ("gpay") must match exactly or unrelated labels slip in
    return any(word_match_score(w, squashed) >= WALLET_FUZZY_MIN
               for w in (re.sub(r"[^a-z]", "", x) for x in cfg.wallet_words) if len(w) >= 8)


def classify_tender(tender: dict, cfg: DecoderConfig) -> str:
    """
    Sort one payment line into:
      "excluded"   a configured excluded tender (never counts)
      "gift_card"  allowed on a split payment, but worth nothing
      "card"       credit / debit card or mobile wallet (counts)
      "unknown"    cash, store credit, unrecognised (flagged, never guessed)
    Order matters: excluded first, then gift cards ("PayPal Gift Card" is a gift card), then non-card words
    ("Store Credit" says "credit" but is not a card; "Cash App" says "cash" but is a wallet), then cards.
    """
    label = normalise_label(tender["label"])
    if label.replace(" ", "") in cfg.excluded_tenders:
        return "excluded"
    if _has_word(label, cfg.gift_words):
        return "gift_card"
    wallet = is_mobile_wallet(label, cfg)
    if _has_word(label, cfg.not_card_words) and not (wallet and not _has_word(label, frozenset({"voucher", "coupon"}))):
        return "unknown"
    if tender["last4"] or wallet or _has_word(label, cfg.card_words):
        return "card"
    return "unknown"


def store_status(store_number: str | None, cfg: DecoderConfig) -> str:
    """
    "not_configured"  no stores configured: any store is accepted
    "approved"        exact match with an approved store number (the only way to earn)
    "unreadable"      missing, or ONE character off an approved number (most likely a misread: rescan)
    "other"           a different store
    """
    if not cfg.stores:
        return "not_configured"
    number = re.sub(r"\s+", "", str(store_number)) if store_number else ""
    if number in cfg.stores:
        return "approved"
    if not number or any(within_one_edit(number, k) for k in cfg.stores):
        return "unreadable"
    return "other"


def _money(cents: int | None) -> str:
    """Money as text: 1071 -> '$10.71', -50 -> '-$0.50', 100000 -> '$1,000.00', None -> 'unknown'."""
    if cents is None:
        return "unknown"
    return f"{'-' if cents < 0 else ''}${abs(cents) // 100:,}.{abs(cents) % 100:02d}"


def _validate_input(fields: dict, customer: dict) -> None:
    """Fail early with a clear message instead of a vague KeyError deep inside the rules."""
    if not isinstance(fields, dict):
        raise InputError("input must be a key-fields dict (see parser.key_fields)")
    if missing := [k for k in REQUIRED_FIELDS if k not in fields]:
        hint = " (this looks like the FULL extraction; pass key_fields(...) instead)" if "totals" in fields else ""
        raise InputError("input is missing required field(s): " + ", ".join(missing) + hint)
    if not isinstance(fields["tenders"], list):
        raise InputError("'tenders' must be a list")
    for i, t in enumerate(fields["tenders"]):
        if not isinstance(t, dict) or any(k not in t for k in REQUIRED_TENDER_FIELDS):
            raise InputError(f"tenders[{i}] must have: " + ", ".join(REQUIRED_TENDER_FIELDS))
        if not isinstance(t["amount_cents"], int) or isinstance(t["amount_cents"], bool):
            raise InputError(f"tenders[{i}].amount_cents must be a whole number of cents")
    total = fields["total_cents"]
    if total is not None and (not isinstance(total, int) or isinstance(total, bool)):
        raise InputError("total_cents must be a whole number of cents, or None if it was not read")
    if unknown := [k for k in customer if k not in CUSTOMER_SLOTS]:
        raise InputError(f"unknown customer field(s): {', '.join(unknown)} (allowed: {', '.join(CUSTOMER_SLOTS)})")


def rescan_message(missing_fields: list[str], cfg: DecoderConfig) -> str | None:
    """Plain sentence naming everything that could not be read (None when nothing is missing)."""
    if not missing_fields:
        return None
    note = cfg.approved_stores_note() if "store number" in missing_fields else ""
    return (f"We couldn't read {', '.join('the ' + m for m in missing_fields)} on your receipt. Please rescan it "
            f"closer, flat and well lit, with the whole receipt in the photo.{note}")


def _user_message(codes: set, rescan: str | None, gift_card_cents: int, cfg: DecoderConfig) -> str:
    """ONE plain-text message for the customer covering every reason (never empty)."""
    if not codes:
        if gift_card_cents:
            return (f"Your receipt was accepted. The {_money(gift_card_cents)} paid with a gift card does not "
                    "earn rewards; only the card payment counts.")
        return "Your receipt was accepted."
    if "EXCLUDED_TENDER" in codes:
        codes = codes - {"NO_CARD_PAYMENT"}           # the excluded tender already explains it
    parts = [REJECTION_MESSAGES[c] for c in REJECTION_MESSAGES if c in codes]
    if "STORE_NOT_APPROVED" in codes:
        parts[0] += cfg.approved_stores_note()
    if rescan:
        parts.append(rescan)
    return " ".join(parts)


# ====================================================================================================
# THE DECISION
# ====================================================================================================

def evaluate_receipt(fields: dict, config: DecoderConfig | None = None,
                     previous_transaction_numbers: Iterable[str] | None = None,
                     customer: dict | None = None) -> dict:
    """
    Apply every rule to one receipt's key fields and return the decision dict.

      previous_transaction_numbers   FULL transaction numbers already awarded (the caller keeps this list);
                                     None skips the duplicate check
      customer                       optional open slots {"tier", "earn_rate", "email"}, passed through
    """
    cfg = config or DecoderConfig()
    customer = customer or {}
    _validate_input(fields, customer)
    reasons: list[dict] = []
    rules: list[dict] = []

    def add_rule(name: str, passed: bool, detail: str, code: str = "") -> None:
        rules.append({"rule": name, "status": "passed" if passed else "failed", "detail": detail})
        if not passed:
            reasons.append({"code": code, "message": detail})

    def skip_rule(name: str, detail: str) -> None:
        rules.append({"rule": name, "status": "skipped", "detail": detail})

    total, tenders, tran_no = fields["total_cents"], fields["tenders"], fields["tran_no"]

    # ---- classify every payment line; value = what the line is worth for rewards ----
    breakdown = []
    for t in tenders:
        kind = classify_tender(t, cfg)
        breakdown.append({**t, "classification": kind, "value_cents": t["amount_cents"] if kind == "card" else 0})
    excluded_cents = sum(t["amount_cents"] for t in breakdown if t["classification"] == "excluded")
    gift_card_cents = sum(t["amount_cents"] for t in breakdown if t["classification"] == "gift_card")
    card_cents_printed = sum(t["value_cents"] for t in breakdown)
    excluded_used = any(t["classification"] == "excluded" and t["amount_cents"] for t in breakdown)
    if excluded_used and cfg.excluded_voids_receipt:
        for t in breakdown:
            t["value_cents"] = 0
    card_cents = sum(t["value_cents"] for t in breakdown)
    counted_cards = [t for t in breakdown if t["classification"] == "card"]
    unknown_labels = [t["label"] for t in breakdown if t["classification"] == "unknown"]

    # card "token": split payments are allowed; card_last4 = the card that paid the most
    with_digits = [t for t in counted_cards if t["last4"]]
    card_last4s = list(dict.fromkeys(t["last4"] for t in with_digits))
    card_last4 = max(with_digits, key=lambda t: t["amount_cents"])["last4"] if with_digits else None

    # ---- rule: read quality ----
    payments_sum = sum(t["amount_cents"] for t in tenders)
    payments_mismatch = bool(tenders) and total is not None and payments_sum != total
    # mobile wallets often print no card digits, so they are allowed without them
    last4_missing = any(not t["last4"] and not is_mobile_wallet(t["label"], cfg) for t in counted_cards)
    problems = [text for text, bad in (
        ("total was not read", total is None),
        ("transaction number was not read", tran_no is None),
        ("date and time were not read", fields["local_datetime"] is None),
        ("card last 4 digits were not read", last4_missing),
        (f"payments add up to {_money(payments_sum)} but the total is {_money(total)}", payments_mismatch),
        ("the receipt's own arithmetic did not add up when it was read", fields["checks_pass"] is not True),
    ) if bad]
    add_rule("read_quality", not problems, "; ".join(problems) or "all required values read and consistent",
             "READ_QUALITY")

    # ---- rule: approved store (by EXACT store number; the printed name is never enough) ----
    status = store_status(fields["store_number"], cfg)
    if status == "not_configured":
        skip_rule("store", "no approved stores configured: every store is accepted")
    elif status == "unreadable":
        add_rule("store", False, f"store number not read clearly (read as {fields['store_number']!r}), so the "
                 "receipt cannot be confirmed as an approved store", "STORE_NOT_READ")
    elif status == "other":
        add_rule("store", False, f"store number {fields['store_number']} is not an approved store",
                 "STORE_NOT_APPROVED")
    else:
        add_rule("store", True, f"store number {fields['store_number']} is approved")

    # every unread value in plain words, so the customer's rescan message names each one
    missing_fields = [name for name, missing in (
        ("store number", status == "unreadable"),
        ("date and time", fields["local_datetime"] is None),
        ("transaction number", tran_no is None),
        ("total", total is None),
        ("payment method", not tenders),
        ("card last 4 digits", last4_missing),
        ("dollar amounts clearly (they did not add up)",
         total is not None and (payments_mismatch or fields["checks_pass"] is not True)),
    ) if missing]

    # ---- rule: refunds earn nothing ----
    not_refund = fields["is_refund"] is not True
    add_rule("refund", not_refund,
             "not a refund or return" if not_refund else "refund / return receipt (negative total)", "REFUND")

    # ---- rule: tender - cards and wallets only ----
    if not tenders:
        add_rule("tender", False, "no payment lines were read", "NO_PAYMENT_FOUND")
    elif unknown_labels:
        add_rule("tender", False, "payment type not recognised: " + ", ".join(map(repr, unknown_labels)),
                 "UNKNOWN_TENDER")
    elif card_cents_printed <= 0:
        add_rule("tender", False, "no card payment on this receipt, so it earns nothing", "NO_CARD_PAYMENT")
    else:
        add_rule("tender", True, f"card paid {_money(card_cents_printed)}"
                 + (f"; gift card paid {_money(gift_card_cents)}, which earns nothing" if gift_card_cents else ""))

    # ---- rule: excluded tenders ----
    if not cfg.excluded_tenders:
        skip_rule("excluded", "no excluded payment types configured")
    elif excluded_used and cfg.excluded_voids_receipt:
        add_rule("excluded", False, f"an excluded payment type paid {_money(excluded_cents)}, so the whole "
                 "receipt earns nothing", "EXCLUDED_TENDER")
    else:
        add_rule("excluded", True, f"excluded payments ({_money(excluded_cents)}) were given no value"
                 if excluded_used else "no excluded payment types used")

    # ---- rule: duplicate transaction number ----
    duplicate = False
    if previous_transaction_numbers is None:
        skip_rule("duplicate", "no list of already-awarded transaction numbers was supplied")
    elif tran_no is None:
        skip_rule("duplicate", "transaction number not read (see read_quality)")
    else:
        def norm(n: str) -> str:
            return re.sub(r"\s+", "", str(n))
        duplicate = norm(tran_no) in {norm(n) for n in previous_transaction_numbers}
        add_rule("duplicate", not duplicate,
                 f"transaction number {tran_no} was already awarded" if duplicate
                 else f"transaction number {tran_no} has not been awarded before", "DUPLICATE_TRANSACTION")

    # ---- final decision ----
    codes = {r["code"] for r in reasons}
    if codes & HARD_CODES:
        decision = "rejected"
    elif codes & SOFT_CODES:
        decision = "needs_review" if cfg.on_read_problem == "review" else "rejected"
    else:
        decision = "eligible"
    balance = _money(card_cents if decision == "eligible" else 0)
    rescan = rescan_message(missing_fields, cfg)

    return {
        "schema_version": DECISION_SCHEMA_VERSION,
        "decision": decision,
        "reasons": reasons,
        "missing_fields": missing_fields,
        "user_message": _user_message(codes, rescan, gift_card_cents, cfg),
        "rescan_message": rescan,
        "eligible_amount": balance,
        "excluded_amount": _money(excluded_cents),
        "loyalty_record": {
            "transaction_number": tran_no,
            "balance": balance,
            "date_time": fields["local_datetime"],
            "card_last4": card_last4,
            "card_last4s": card_last4s,
            **{slot: customer.get(slot) for slot in CUSTOMER_SLOTS},
        },
        "fraud_check": {"passed": not duplicate, "implemented": previous_transaction_numbers is not None,
                        "reason": "DUPLICATE_TRANSACTION" if duplicate else None},
        "tenders": [{"label": t["label"], "last4": t["last4"], "classification": t["classification"],
                     "amount": _money(t["amount_cents"]), "value": _money(t["value_cents"])} for t in breakdown],
        "rules": rules,
        "receipt": {key: fields.get(key) for key in ("tran_no", "store_number", "store_name", "store_source",
                                                      "store_name_match", "local_datetime")},
    }
