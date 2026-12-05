"""
Command line:  python -m receipt_decoder RECEIPT [--config config.json] [--seen seen.json] [--out result.json]

    --config   approved stores and payment rules (see examples/config.example.json)
    --seen     JSON list of FULL transaction numbers already awarded (turns on the duplicate check)
    --out      output file (default: <receipt name>_decision.json)

Exit codes: 0 accepted | 1 not accepted (rejected / review / retake) | 2 bad input file or config | 3 Tesseract missing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DecoderConfig
from .pipeline import decode_receipt
from .reader import TesseractMissingError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="receipt_decoder",
                                 description="Receipt file (photo, PDF, HTML, text, Word) -> JSON decision.")
    ap.add_argument("receipt", help="path to the receipt file")
    ap.add_argument("--config", help="JSON config: approved stores, excluded tenders, ...")
    ap.add_argument("--seen", help="JSON list of full transaction numbers already awarded")
    ap.add_argument("--out", help="JSON file to write (default: <receipt name>_decision.json)")
    ap.add_argument("--debug-dir", help="save the cleaned image and fragment overlay here")
    args = ap.parse_args(argv)

    try:
        config = DecoderConfig.from_json(args.config) if args.config else DecoderConfig()
        seen = None
        if args.seen:
            seen = json.loads(Path(args.seen).read_text(encoding="utf-8"))
            if not isinstance(seen, list):
                raise ValueError("--seen file must contain a JSON list of transaction numbers")
        out = decode_receipt(args.receipt, config, previous_transaction_numbers=seen, debug_dir=args.debug_dir)
    except TesseractMissingError as err:
        print(f"error: {err}", file=sys.stderr)
        return 3
    except (OSError, ValueError) as err:          # missing/bad --config or --seen (ConfigurationError is a ValueError)
        print(f"error: {err}", file=sys.stderr)
        return 2

    out_path = Path(args.out or f"{Path(args.receipt).stem}_decision.json")
    out_path.write_text(json.dumps({k: out[k] for k in ("accepted", "user_message", "photo_check", "decision")},
                                   indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"  {'ACCEPTED' if out['accepted'] else 'NOT ACCEPTED'}: {out['user_message']}")
    return 0 if out["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
