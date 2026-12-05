"""
config.py - every business setting in one place.

Nothing about a specific retailer is hard-coded in the code. Which stores are approved, which payment
types never earn rewards, and how strict to be about unclear reads all come from a DecoderConfig,
which can be built in Python or loaded from a JSON file (see examples/config.example.json).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


class ConfigurationError(ValueError):
    """A DecoderConfig setting is invalid."""


def normalise_label(label: str) -> str:
    """Lower-case and collapse whitespace so labels compare reliably: '  American   Express ' -> 'american express'."""
    return re.sub(r"\s+", " ", str(label).strip().lower())


# Default word lists for classifying payment lines (see rules.classify_tender).
DEFAULT_CARD_WORDS = frozenset({"visa", "mastercard", "master card", "amex", "american express",
                                "discover", "debit", "credit", "card"})
# Mobile wallets and payment apps wrap a credit/debit card, so they count as card payments.
DEFAULT_WALLET_WORDS = frozenset({"apple pay", "google pay", "android pay", "gpay", "g pay",
                                  "samsung pay", "paypal", "pay pal", "venmo", "cash app", "cashapp"})
# Gift cards are allowed on a split payment but earn nothing.
DEFAULT_GIFT_WORDS = frozenset({"gift"})
# Labels containing these words are NOT cards even if they say "card"/"credit" ("Store Credit").
DEFAULT_NOT_CARD_WORDS = frozenset({"store credit", "loyalty", "reward", "rewards", "points",
                                    "voucher", "coupon", "cash", "check", "cheque"})


@dataclass
class DecoderConfig:
    """
    Settings for one deployment of the decoder.

    stores                  Approved store number -> store name as PRINTED on the receipt header.
                            Only receipts from these stores can be accepted. Leave empty to accept
                            any store (the store rule is then skipped).
    excluded_tenders        Payment labels that NEVER earn rewards (e.g. a third-party ordering app or
                            a house account). Matching ignores case and spaces.
    excluded_voids_receipt  True: an excluded payment of ANY size voids the WHOLE receipt.
                            False: only that payment line is worth nothing.
    on_read_problem         "reject" or "review": what happens when the read cannot be trusted.
    card_words / wallet_words / gift_words / not_card_words
                            Word lists used to classify payment lines (defaults above).
    """

    stores: dict[str, str] = field(default_factory=dict)
    excluded_tenders: frozenset = frozenset()
    excluded_voids_receipt: bool = True
    on_read_problem: str = "reject"
    card_words: frozenset = DEFAULT_CARD_WORDS
    wallet_words: frozenset = DEFAULT_WALLET_WORDS
    gift_words: frozenset = DEFAULT_GIFT_WORDS
    not_card_words: frozenset = DEFAULT_NOT_CARD_WORDS

    def __post_init__(self) -> None:
        # ---- validate ----
        if self.on_read_problem not in ("reject", "review"):
            raise ConfigurationError("on_read_problem must be 'reject' or 'review'")
        if not isinstance(self.stores, dict):
            raise ConfigurationError("stores must be a mapping of store number -> store name")
        for number, name in self.stores.items():
            if not re.fullmatch(r"\d+", str(number)) or not str(name).strip():
                raise ConfigurationError(f"invalid store entry {number!r}: {name!r} (number must be digits)")
        # ---- normalise so every comparison is case- and space-insensitive ----
        self.stores = {str(k): str(v).strip() for k, v in self.stores.items()}
        self.excluded_tenders = frozenset(normalise_label(x).replace(" ", "") for x in self.excluded_tenders)
        self.card_words = frozenset(normalise_label(x) for x in self.card_words)
        self.wallet_words = frozenset(normalise_label(x) for x in self.wallet_words)
        self.gift_words = frozenset(normalise_label(x) for x in self.gift_words)
        self.not_card_words = frozenset(normalise_label(x) for x in self.not_card_words)

    @classmethod
    def from_json(cls, path: str | Path) -> DecoderConfig:
        """Load settings from a JSON file. Unknown keys are an error, so a typo cannot be silently ignored."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigurationError("config file must contain a JSON object")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ConfigurationError(f"unknown config key(s): {', '.join(sorted(unknown))}")
        for key in ("excluded_tenders", "card_words", "wallet_words", "gift_words", "not_card_words"):
            if key in data:
                data[key] = frozenset(data[key])
        return cls(**data)

    def approved_stores_note(self) -> str:
        """Customer-facing sentence listing the approved stores ('' when every store is accepted)."""
        if not self.stores:
            return ""
        names = list(self.stores.values())
        listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return f" Only receipts from {listed} can be accepted."
