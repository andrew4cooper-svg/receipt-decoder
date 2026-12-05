"""
receipt_decoder - turn a customer's receipt (photo, PDF, HTML, text or Word file) into a loyalty-reward decision.

    from receipt_decoder import DecoderConfig, decode_receipt

    config = DecoderConfig(stores={"100001": "Downtown Flagship"})
    out = decode_receipt("receipt.jpg", config, previous_transaction_numbers=[])
    out["accepted"], out["user_message"], out["decision"]["loyalty_record"]

Layers (each usable on its own):
    parser.py       receipt text  -> structured fields      (no OCR, no rules)
    reader.py       receipt photo -> structured fields      (Tesseract OCR + barcode)
    photo_check.py  is the picture good enough to read?
    rules.py        key fields    -> eligibility decision   (no OCR, no files)
    pipeline.py     any file      -> answer                 (ties the layers together)
"""
from .config import ConfigurationError, DecoderConfig
from .parser import key_fields, parse_receipt_text
from .pipeline import decode_receipt
from .rules import InputError, evaluate_receipt

__all__ = ["ConfigurationError", "DecoderConfig", "InputError", "decode_receipt",
           "evaluate_receipt", "key_fields", "parse_receipt_text"]
__version__ = "1.0.0"
