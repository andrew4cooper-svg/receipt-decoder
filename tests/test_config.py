"""config.py: settings validation and JSON loading."""
import json

import pytest

from receipt_decoder import ConfigurationError, DecoderConfig


def test_loads_the_example_config(tmp_path):
    cfg = DecoderConfig.from_json("examples/config.example.json")
    assert cfg.stores and cfg.excluded_tenders


def test_labels_are_normalised():
    cfg = DecoderConfig(excluded_tenders=frozenset({"  House   Account "}))
    assert cfg.excluded_tenders == {"houseaccount"}


def test_unknown_key_is_an_error_not_silently_ignored(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"store": {"1": "Typo"}}))
    with pytest.raises(ConfigurationError, match="unknown config key"):
        DecoderConfig.from_json(path)


@pytest.mark.parametrize("kwargs", [{"on_read_problem": "maybe"}, {"stores": {"ABC": "Letters"}},
                                    {"stores": {"1": "  "}}])
def test_invalid_settings(kwargs):
    with pytest.raises(ConfigurationError):
        DecoderConfig(**kwargs)


def test_approved_stores_note():
    assert DecoderConfig().approved_stores_note() == ""
    assert DecoderConfig(stores={"1": "A"}).approved_stores_note() == " Only receipts from A can be accepted."
    note = DecoderConfig(stores={"1": "A", "2": "B", "3": "C"}).approved_stores_note()
    assert note == " Only receipts from A, B and C can be accepted."
