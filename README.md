# Receipt Decoder

Turn a customer's receipt into a loyalty-reward decision. A customer uploads a phone photo (or a PDF,
HTML, text or Word copy). The decoder checks that the picture is usable and reads it with OCR. It then
checks the receipt's own arithmetic, applies the reward rules and returns one JSON answer. The answer
says whether the receipt earns rewards, how much, and what to tell the customer.

```
photo / PDF / HTML / text / Word
        │
        ▼
 prepare_input ─── digital receipt? ──► parse text directly (exact, no OCR)
        │ picture
        ▼
 check_photo ───── blurry / sideways / too far / cut off? ──► "please retake" + reason
        │ ok
        ▼
 reader (OCR) ──── 4 reading variants per number, barcode for the transaction number,
        │          majority vote + arithmetic reconciliation
        ▼
 rules ─────────── read quality · approved store · refund · card-only · excluded tenders · duplicate
        │
        ▼
 { accepted, user_message, decision: { eligible_amount, loyalty_record, reasons, rules, ... } }
```

## Why it is built this way

- **Never trusts a single OCR read.** Every number-like fragment is read several ways (different
  scales, sharpening, and a digits-only pass). The values are then picked so that
  `subtotal − discounts + tax = total` and `payments = total` both hold. If they can't be reconciled,
  the receipt is flagged instead of guessed.
- **Exact where possible.** The transaction number comes from the receipt's Code39 barcode when it can
  be decoded. Digital receipts (text PDFs, HTML, Word) skip OCR entirely.
- **Fields without a checksum get extra care.** The date and time can't be checked by arithmetic, so the
  date line is re-read at 12 renderings and used only on a clear majority. AM/PM is read separately by
  two independent methods (OCR and a letter-shape test) that must agree.
- **Fails toward the customer.** Every rejection comes with a plain sentence, and every unread value is
  named ("We couldn't read the date and time and the transaction number…"), so the customer knows what
  to rescan.
- **Layers stay separate.** Parsing, OCR, photo checks and rules are separate modules with dict
  contracts between them. Each can be tested on its own, and the rules never touch an image.
- **No retailer is hard-coded.** Approved stores, payment types that never earn, and how strict to be
  are all set in `DecoderConfig`.

## Quick start

```bash
# 1. Tesseract OCR is a system program, not a pip package
sudo apt-get install tesseract-ocr        # macOS: brew install tesseract

# 2. Install the package (add [pdf,heic] for PDF and iPhone HEIC support)
pip install -e ".[dev]"

# 3. Run it
python -m receipt_decoder examples/sample_receipt.txt --config examples/config.example.json
python -m receipt_decoder photo.jpg --config my_config.json --seen awarded.json --out result.json
```

From Python:

```python
from receipt_decoder import DecoderConfig, decode_receipt

config = DecoderConfig(
    stores={"100001": "Downtown Flagship", "100002": "Airport Kiosk"},   # number -> name as printed
    excluded_tenders=frozenset({"House Account"}),                      # never earns rewards
)
out = decode_receipt("photo.jpg", config,
                     previous_transaction_numbers=awarded_numbers,       # enables the duplicate check
                     customer={"tier": "gold", "earn_rate": 2})          # passed through to the record

out["accepted"]        # True only for an eligible receipt on a usable photo
out["user_message"]    # the sentence to show the customer, every time
out["decision"]        # full decision (see below), or None if the photo must be retaken
```

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| `stores` | `{}` | Approved store number → store name **as printed** on the receipt. Empty = any store is accepted. |
| `excluded_tenders` | none | Payment labels that never earn (case and spaces ignored). |
| `excluded_voids_receipt` | `true` | `true`: an excluded payment of any size voids the whole receipt. `false`: only that line is worth $0. |
| `on_read_problem` | `"reject"` | `"review"` sends uncertain reads to a person (`needs_review`) instead of rejecting them. |
| `card_words`, `wallet_words`, `gift_words`, `not_card_words` | see `config.py` | How payment lines are classified. |

Unknown keys in a JSON config are an error, so a typo can't be silently ignored. See
[`examples/config.example.json`](examples/config.example.json).

## The rules

| Rule | Passes when | Fails with |
|---|---|---|
| `read_quality` | Total, transaction number, date/time and card last 4 were read, and the arithmetic holds | `READ_QUALITY` (soft) |
| `store` | The **exact** store number is approved. The printed name alone is never enough. | `STORE_NOT_APPROVED`, or `STORE_NOT_READ` (soft) when it is one digit off |
| `refund` | The total isn't negative | `REFUND` |
| `tender` | A credit/debit card or mobile wallet paid. Gift cards are allowed but earn $0, and anything unrecognised is flagged. | `NO_PAYMENT_FOUND`, `NO_CARD_PAYMENT`, `UNKNOWN_TENDER` (soft) |
| `excluded` | No excluded payment type was used | `EXCLUDED_TENDER` |
| `duplicate` | The **full** transaction number hasn't been awarded before | `DUPLICATE_TRANSACTION` |

Every rule runs every time and every failure is reported, so one problem never hides another. Hard codes
always reject. Soft codes reject, or go to review when `on_read_problem="review"`. The caller stores the
list of awarded transaction numbers; the decoder itself keeps no state.

## Output

Full example: [`examples/sample_output.json`](examples/sample_output.json).

```json
{
  "accepted": true,
  "user_message": "Your receipt was accepted.",
  "decision": {
    "decision": "eligible",
    "eligible_amount": "$42.37",
    "loyalty_record": {
      "transaction_number": "50000001-00000042",
      "balance": "$42.37",
      "date_time": "2026-10-21T14:30:00",
      "card_last4": "4242",
      "card_last4s": ["4242"],
      "tier": null, "earn_rate": null, "email": null
    },
    "reasons": [],
    "missing_fields": [],
    "rules": [{"rule": "read_quality", "status": "passed", "detail": "..."}]
  }
}
```

Money in the output is text in dollars (`"$1,234.56"`), the format the downstream loyalty system expects.
Internally every amount is an integer number of cents.

Photo problems the customer may be asked to fix: `TOO_SMALL`, `SIDEWAYS`, `UPSIDE_DOWN`,
`NO_RECEIPT_FOUND`, `TOO_FAR`, `CUT_OFF`, `TOO_DARK`, `LOW_CONTRAST`, `TOO_BLURRY`, `READ_FAILED`.

## Project layout

```
receipt_decoder/
  config.py       DecoderConfig: every business setting
  parser.py       receipt text -> structured fields + arithmetic self-checks
  reader.py       receipt photo -> fields (OpenCV, Tesseract, zxing-cpp barcode, voting)
  photo_check.py  is the picture good enough? (resolution, rotation, distance, framing, light, focus)
  rules.py        key fields -> decision (no OCR, no files)
  pipeline.py     any file -> answer
  __main__.py     command line
tests/            69 tests on synthetic receipts (images rendered on the fly)
examples/         config, sample receipt, sample output
```

## Testing

```bash
pytest              # everything (~45 s; the OCR tests need Tesseract)
pytest -m "not ocr" # fast tests only (~2 s)
ruff check .
```

Every test receipt is **synthetic**: invented stores, items, transaction numbers and card digits. Photos
are drawn at test time with a receipt-style monospace font and a real Code39 barcode, then tilted and
placed on a darker background so the full OCR pipeline runs the way it would on a phone photo.

## Known limits

- The parser targets one common retail POS receipt layout (`Store:`, `Tran. No.`, `Subtotal:`, …).
  Other layouts need their own label patterns in `parser.py`.
- The photo-quality thresholds were set from a small set of real photos. Re-tune them on real
  uploads before relying on them.
- An OCR read takes about 15 s per photo on one CPU core. The work runs fragment by fragment, so it can
  be parallelised if needed.
- Credit and debit cards aren't told apart; both earn.

## Docker

```bash
docker build -t receipt-decoder .
docker run --rm -v "$PWD:/data" receipt-decoder /data/photo.jpg --config /data/config.json --out /data/result.json
```

---

Built by Andrew Cooper.
