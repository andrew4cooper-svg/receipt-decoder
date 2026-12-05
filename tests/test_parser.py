"""parser.py: receipt text -> structured fields (no OCR needed)."""
from datetime import datetime

from conftest import STORES, TRAN_NO, receipt_text

from receipt_decoder.parser import key_fields, money_to_cents, parse_receipt_text, within_one_edit


def parse(text: str, **kw) -> dict:
    return parse_receipt_text(text, STORES, **kw)


# ---- the happy path ------------------------------------------------------------------------------

def test_reads_every_printed_field():
    r = parse(receipt_text())
    assert r["store"]["store_number"] == "100001"
    assert r["store"]["store_name"] == "Downtown Flagship"
    assert r["store"]["store_source"] == "store_number+name"
    assert (r["store"]["city"], r["store"]["state"], r["store"]["zip"]) == ("Springfield", "IL", "62701")
    assert r["transaction"]["tran_no"] == TRAN_NO
    assert r["transaction"]["local_datetime"] == "2026-10-21T14:30:00"
    assert [i["sku"] for i in r["line_items"]] == ["100000123", "100000456"]
    assert r["totals"] == {"subtotal_cents": 3949, "discount_cents": None, "tax_cents": 288, "total_cents": 4237}
    assert r["tenders"] == [{"label": "Visa", "last4": "4242", "amount_cents": 4237}]
    assert all(r["integrity"].values())
    assert r["warnings"] == []


def test_money_to_cents_has_no_float_rounding():
    assert money_to_cents("$1,234.56") == 123456
    assert money_to_cents("0.29") == 29                 # float(0.29) * 100 == 28.999...
    assert money_to_cents("-$5.00") == -500


# ---- OCR tolerance -------------------------------------------------------------------------------

def test_label_misreads_still_parse():
    text = receipt_text(totals="        Sub1otal:    $39.49\n        Sales lax;    $2.88\n        |otal:       $42.37")
    assert parse(text)["totals"]["total_cents"] == 4237


def test_transaction_number_separator_variants():
    for printed in ("50000001.00000042", "50000001 00000042", "5000000100000042"):
        assert parse(receipt_text(tran_no=printed))["transaction"]["tran_no"] == TRAN_NO


def test_blurry_store_number_with_lookalike_letters():
    assert parse(receipt_text(store_line="Store 1OOOO1"))["store"]["store_number"] == "100001"


def test_within_one_edit():
    assert within_one_edit("100001", "100007")
    assert within_one_edit("100001", "10001")
    assert not within_one_edit("100001", "100077")


# ---- store decision ------------------------------------------------------------------------------

def test_store_number_one_digit_off_is_matched_but_flagged():
    r = parse(receipt_text(store_line="Store: 190001"))
    assert r["store"]["store_name"] == "Downtown Flagship"
    assert any("one character off" in w for w in r["warnings"])


def test_near_miss_number_with_contradicting_name_is_not_guessed():
    r = parse(receipt_text(store_line="Store: 190001", name="AIRPORT KIOSK"))
    assert r["store"]["store_name"] is None


def test_number_near_two_stores_falls_back_to_the_printed_name():
    r = parse(receipt_text(store_line="Store: 100007", name="AIRPORT KIOSK"))   # one digit off BOTH stores
    assert (r["store"]["store_name"], r["store"]["store_source"]) == ("Airport Kiosk", "name")
    assert not any("one character off" in w for w in r["warnings"])


def test_name_alone_decides_when_number_is_unreadable():
    r = parse(receipt_text(store_line="", name="AIRPORT KIOSK"))
    assert (r["store"]["store_name"], r["store"]["store_source"]) == ("Airport Kiosk", "name")


def test_no_stores_configured_reports_no_store_name():
    assert parse_receipt_text(receipt_text())["store"]["store_name"] is None


# ---- dates ---------------------------------------------------------------------------------------

def test_impossible_future_date_is_rejected():
    r = parse(receipt_text(when="10/21/26 2:30 PM"), now=datetime(2026, 1, 1))
    assert r["transaction"]["local_datetime"] is None
    assert any("date/time looked wrong" in w for w in r["warnings"])


def test_four_digit_year():
    assert parse(receipt_text(when="10/21/2026 9:05 AM"))["transaction"]["local_datetime"] == "2026-10-21T09:05:00"


# ---- arithmetic self-checks ----------------------------------------------------------------------

def test_discount_line_is_part_of_the_arithmetic():
    totals = ("        Subtotal:    $60.00\n        Discounts:   $12.00\n        Sales Tax:    $3.50\n"
              "        Total:       $51.50")
    r = parse(receipt_text(totals=totals, payments="        Visa:        $51.50\n                 4242"))
    assert r["totals"]["discount_cents"] == 1200
    assert r["integrity"]["subtotal_minus_discounts_plus_tax_equals_total"] is True


def test_misread_total_fails_the_self_check():
    totals = "        Subtotal:    $39.49\n        Sales Tax:    $2.88\n        Total:       $42.31"    # 4231 != 4237
    r = parse(receipt_text(totals=totals))
    assert r["integrity"]["subtotal_minus_discounts_plus_tax_equals_total"] is False
    assert key_fields(r)["checks_pass"] is False


def test_split_payment_with_each_cards_digits():
    payments = "        Visa:        $30.00\n                 4242\n        Mastercard:  $12.37\n                 5555"
    tenders = parse(receipt_text(payments=payments))["tenders"]
    assert [(t["label"], t["last4"], t["amount_cents"]) for t in tenders] == [
        ("Visa", "4242", 3000), ("Mastercard", "5555", 1237)]


def test_negative_total_is_a_refund():
    totals = "        Subtotal:   -$39.49\n        Sales Tax:   -$2.88\n        Total:      -$42.37"
    assert key_fields(parse(receipt_text(totals=totals)))["is_refund"] is True


def test_empty_text_never_raises():
    r = parse("")
    assert r["totals"]["total_cents"] is None
    assert "total not found" in r["warnings"]
