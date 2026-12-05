"""rules.py: key fields -> eligibility decision (no OCR, no files)."""
import pytest

from receipt_decoder import DecoderConfig, InputError, evaluate_receipt
from receipt_decoder.rules import _money, classify_tender

TRAN = "50000001-00000042"


def fields(**overrides) -> dict:
    """Key fields for a clean, eligible receipt; override anything to build a scenario."""
    base = {"store_number": "100001", "store_name": "Downtown Flagship", "tran_no": TRAN,
            "local_datetime": "2026-10-21T14:30:00", "total_cents": 4237, "is_refund": False,
            "tenders": [{"label": "Visa", "last4": "4242", "amount_cents": 4237}],
            "checks_pass": True, "warnings": []}
    return {**base, **overrides}


def tenders(*lines) -> list[dict]:
    return [{"label": label, "last4": last4, "amount_cents": cents} for label, last4, cents in lines]


def codes(decision: dict) -> set:
    return {r["code"] for r in decision["reasons"]}


# ---- eligible ------------------------------------------------------------------------------------

def test_card_receipt_is_eligible_with_a_full_loyalty_record(config):
    d = evaluate_receipt(fields(), config, previous_transaction_numbers=[],
                         customer={"tier": "gold", "earn_rate": 2})
    assert d["decision"] == "eligible"
    assert d["user_message"] == "Your receipt was accepted."
    assert d["loyalty_record"] == {"transaction_number": TRAN, "balance": "$42.37", "date_time": "2026-10-21T14:30:00",
                                   "card_last4": "4242", "card_last4s": ["4242"], "tier": "gold", "earn_rate": 2,
                                   "email": None}
    assert d["fraud_check"] == {"passed": True, "implemented": True, "reason": None}


def test_split_card_payment_awards_both_cards(config):
    d = evaluate_receipt(fields(tenders=tenders(("Visa", "4242", 1237), ("Mastercard", "5555", 3000))), config)
    assert d["eligible_amount"] == "$42.37"
    assert d["loyalty_record"]["card_last4"] == "5555"            # the card that paid the most
    assert d["loyalty_record"]["card_last4s"] == ["4242", "5555"]


@pytest.mark.parametrize("label", ["Apple Pay", "Google Pay", "PayPal", "Cash App", "Apple Pav"])
def test_mobile_wallets_count_as_cards_without_digits(config, label):
    d = evaluate_receipt(fields(tenders=tenders((label, None, 4237))), config)
    assert d["decision"] == "eligible", d["reasons"]


def test_gift_card_split_earns_only_the_card_part(config):
    d = evaluate_receipt(fields(tenders=tenders(("Gift Card", None, 1000), ("Visa", "4242", 3237))), config)
    assert (d["decision"], d["eligible_amount"]) == ("eligible", "$32.37")
    assert "$10.00 paid with a gift card does not earn" in d["user_message"]


# ---- payment rules -------------------------------------------------------------------------------

def test_excluded_tender_voids_the_whole_receipt(config):
    d = evaluate_receipt(fields(tenders=tenders(("House Account", None, 37), ("Visa", "4242", 4200))), config)
    assert d["decision"] == "rejected" and codes(d) == {"EXCLUDED_TENDER"}
    assert d["eligible_amount"] == "$0.00" and d["excluded_amount"] == "$0.37"
    assert all(t["value"] == "$0.00" for t in d["tenders"])


def test_excluded_tender_can_be_line_only(config):
    config.excluded_voids_receipt = False
    d = evaluate_receipt(fields(tenders=tenders(("House Account", None, 37), ("Visa", "4242", 4200))), config)
    assert (d["decision"], d["eligible_amount"]) == ("eligible", "$42.00")


@pytest.mark.parametrize("label", ["Cash", "Store Credit", "Loyalty Points", "Mystery Tender"])
def test_non_card_payments_are_flagged_not_guessed(config, label):
    d = evaluate_receipt(fields(tenders=tenders((label, None, 4237))), config)
    assert "UNKNOWN_TENDER" in codes(d) and d["decision"] == "rejected"


def test_classification_order():
    cfg = DecoderConfig()
    assert classify_tender({"label": "PayPal Gift Card", "last4": None}, cfg) == "gift_card"
    assert classify_tender({"label": "Cash App", "last4": None}, cfg) == "card"
    assert classify_tender({"label": "Store Credit", "last4": "1234"}, cfg) == "unknown"
    assert classify_tender({"label": "Cardigan Fund", "last4": None}, cfg) == "unknown"     # whole words only


# ---- store rule ----------------------------------------------------------------------------------

def test_store_not_approved(config):
    d = evaluate_receipt(fields(store_number="999999"), config)
    assert codes(d) == {"STORE_NOT_APPROVED"}
    assert "Downtown Flagship and Airport Kiosk" in d["user_message"]


def test_store_one_digit_off_asks_for_a_rescan(config):
    d = evaluate_receipt(fields(store_number="100007"), config)
    assert codes(d) == {"STORE_NOT_READ"}
    assert "store number" in d["missing_fields"]


def test_store_rule_skipped_when_no_stores_configured():
    d = evaluate_receipt(fields(store_number="999999"), DecoderConfig())
    assert d["decision"] == "eligible"
    assert {r["rule"]: r["status"] for r in d["rules"]}["store"] == "skipped"


# ---- read quality --------------------------------------------------------------------------------

def test_every_read_problem_is_reported_together(config):
    """Regression: a missing card number used to hide a payments/total mismatch."""
    d = evaluate_receipt(fields(tenders=tenders(("Visa", None, 4000))), config)
    detail = next(r["detail"] for r in d["rules"] if r["rule"] == "read_quality")
    assert "card last 4 digits were not read" in detail
    assert "payments add up to $40.00 but the total is $42.37" in detail


def test_missing_fields_are_named_in_the_rescan_message(config):
    d = evaluate_receipt(fields(local_datetime=None, tran_no=None), config)
    assert d["missing_fields"] == ["date and time", "transaction number"]
    assert "We couldn't read the date and time, the transaction number" in d["user_message"]


def test_review_mode_sends_unclear_reads_to_a_person():
    d = evaluate_receipt(fields(checks_pass=False), DecoderConfig(on_read_problem="review"))
    assert d["decision"] == "needs_review"


# ---- refunds and duplicates ----------------------------------------------------------------------

def test_refund_is_rejected(config):
    assert "REFUND" in codes(evaluate_receipt(fields(is_refund=True), config))


def test_duplicate_transaction_matches_the_full_number_ignoring_spaces(config):
    d = evaluate_receipt(fields(), config, previous_transaction_numbers=["50000001- 00000042"])
    assert codes(d) == {"DUPLICATE_TRANSACTION"} and d["fraud_check"]["passed"] is False
    # same register prefix, different receipt: not a duplicate
    assert evaluate_receipt(fields(), config, ["50000001-00000041"])["decision"] == "eligible"


def test_duplicate_check_skipped_without_a_list(config):
    assert evaluate_receipt(fields(), config)["fraud_check"]["implemented"] is False


# ---- input contract ------------------------------------------------------------------------------

def test_full_extraction_passed_by_mistake_gets_a_helpful_error():
    with pytest.raises(InputError, match="pass key_fields"):
        evaluate_receipt({"totals": {}})


@pytest.mark.parametrize("bad", [{"total_cents": 42.37}, {"tenders": [{"label": "Visa"}]},
                                 {"tenders": [{"label": "Visa", "last4": None, "amount_cents": True}]}])
def test_bad_shapes_are_rejected(bad):
    with pytest.raises(InputError):
        evaluate_receipt(fields(**bad))


def test_unknown_customer_slot_is_an_error():
    with pytest.raises(InputError, match="unknown customer field"):
        evaluate_receipt(fields(), customer={"phone": "555"})


def test_money_formatting():
    assert [_money(c) for c in (0, 1071, -50, 99900, 100000, 123456789)] == [
        "$0.00", "$10.71", "-$0.50", "$999.00", "$1,000.00", "$1,234,567.89"]
