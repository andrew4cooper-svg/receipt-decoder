"""pipeline.py + CLI: any file in, answer out. Photo tests run the real Tesseract OCR (marked `ocr`)."""
import json
import zipfile

import pytest
from conftest import TRAN_NO, receipt_text, render_receipt_photo, requires_tesseract
from PIL import Image

from receipt_decoder import decode_receipt
from receipt_decoder.__main__ import main

# ---- digital receipts (no OCR) -------------------------------------------------------------------


def test_plain_text_receipt(tmp_path, config):
    path = tmp_path / "receipt.txt"
    path.write_text(receipt_text())
    out = decode_receipt(str(path), config, previous_transaction_numbers=[])
    assert out["accepted"] is True
    assert out["photo_check"]["metrics"]["input_type"] == "text"
    assert out["decision"]["loyalty_record"]["transaction_number"] == TRAN_NO


def test_html_e_receipt(tmp_path, config):
    lines = "".join(f"<div>{line.replace('$', '&#36;')}</div>" for line in receipt_text().splitlines())
    path = tmp_path / "receipt.html"
    path.write_text(f"<html><body>{lines}</body></html>")
    out = decode_receipt(str(path), config)
    assert out["accepted"] is True and out["photo_check"]["metrics"]["input_type"] == "html"


def test_word_document(tmp_path, config):
    body = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in receipt_text().splitlines())
    path = tmp_path / "receipt.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document><w:body>{body}</w:body></w:document>")
    assert decode_receipt(str(path), config)["accepted"] is True


def test_text_pdf(tmp_path, config):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "receipt.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((40, 40), receipt_text(), fontname="cour", fontsize=9)
    doc.save(path)
    out = decode_receipt(str(path), config)
    assert out["accepted"] is True and out["photo_check"]["metrics"]["input_type"] == "pdf-text"


@pytest.mark.parametrize("content", [b"", b"\x00\x01\x02binary\xff" * 50])
def test_unreadable_files_get_a_clear_message(tmp_path, content):
    path = tmp_path / "upload.bin"
    path.write_bytes(content)
    out = decode_receipt(str(path))
    assert out["accepted"] is False and out["decision"] is None
    assert out["photo_check"]["problems"][0]["code"] == "UNREADABLE_FILE"


# ---- photo checks (fast: no OCR) -----------------------------------------------------------------

def test_tiny_photo_is_too_small(tmp_path):
    path = render_receipt_photo(receipt_text(), tmp_path / "tiny.jpg", size=(600, 800))
    assert [p["code"] for p in decode_receipt(str(path))["photo_check"]["problems"]] == ["TOO_SMALL"]


def test_blurry_photo_asks_for_a_retake(tmp_path):
    path = render_receipt_photo(receipt_text(), tmp_path / "blurry.jpg", blur=6, barcode=None)
    out = decode_receipt(str(path))
    assert out["decision"] is None
    assert {p["code"] for p in out["photo_check"]["problems"]} & {"TOO_BLURRY", "NO_RECEIPT_FOUND"}


def test_sideways_photo_is_detected_from_the_barcode(tmp_path, clean_photo):
    path = tmp_path / "sideways.jpg"
    Image.open(clean_photo).rotate(90, expand=True).save(path)
    assert [p["code"] for p in decode_receipt(str(path))["photo_check"]["problems"]] == ["SIDEWAYS"]


# ---- full OCR (slow: ~15 s per photo) ------------------------------------------------------------

@pytest.mark.ocr
@requires_tesseract
def test_photo_end_to_end(clean_photo, config):
    out = decode_receipt(str(clean_photo), config, previous_transaction_numbers=[])
    assert out["accepted"] is True, out["user_message"]
    record = out["decision"]["loyalty_record"]
    assert (record["transaction_number"], record["balance"], record["date_time"], record["card_last4"]) == (
        TRAN_NO, "$42.37", "2026-10-21T14:30:00", "4242")
    assert out["decision"]["receipt"]["store_name"] == "Downtown Flagship"


@pytest.mark.ocr
@requires_tesseract
def test_cli_writes_json_and_flags_a_duplicate(tmp_path, clean_photo):
    (tmp_path / "seen.json").write_text(json.dumps([TRAN_NO]))
    out_file = tmp_path / "result.json"
    code = main([str(clean_photo), "--config", "examples/config.example.json",
                 "--seen", str(tmp_path / "seen.json"), "--out", str(out_file)])
    result = json.loads(out_file.read_text())
    assert code == 1 and result["accepted"] is False
    assert {r["code"] for r in result["decision"]["reasons"]} == {"DUPLICATE_TRANSACTION"}


def test_cli_bad_config_exits_2(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("[1, 2]")
    (tmp_path / "r.txt").write_text(receipt_text())
    assert main([str(tmp_path / "r.txt"), "--config", str(tmp_path / "bad.json")]) == 2
    assert "config file must contain a JSON object" in capsys.readouterr().err


def test_damaged_pdf_is_unreadable_not_a_crash(tmp_path):
    pytest.importorskip("pymupdf")
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\n this is not really a pdf")
    out = decode_receipt(str(path))
    assert out["photo_check"]["problems"][0]["code"] == "UNREADABLE_FILE"
    assert out["photo_check"]["metrics"]["input_type"] == "pdf"


@pytest.mark.ocr
@requires_tesseract
def test_scanned_pdf_is_read_as_a_photo(tmp_path, clean_photo, config):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=390, height=520)
    page.insert_image(page.rect, filename=str(clean_photo))
    doc.save(path)
    out = decode_receipt(str(path), config)
    assert out["photo_check"]["metrics"]["input_type"] == "pdf-scan"
    assert out["accepted"] is True, out["user_message"]
