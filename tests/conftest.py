"""
Shared test fixtures. Every receipt here is SYNTHETIC: made-up stores, items, transaction numbers and
card digits. Images are rendered on the fly, so the repository holds no real customer data.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import zxingcpp
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from receipt_decoder import DecoderConfig

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")   # monospace, like a receipt printer

STORES = {"100001": "Downtown Flagship", "100002": "Airport Kiosk"}
TRAN_NO = "50000001-00000042"


def receipt_text(*, store_line: str = "Store: 100001", name: str = "DOWNTOWN FLAGSHIP",
                 payments: str = "        Visa:        $42.37\n                 4242",
                 totals: str = "        Subtotal:    $39.49\n        Sales Tax:    $2.88\n        Total:       $42.37",
                 tran_no: str = TRAN_NO, when: str = "10/21/26 2:30 PM") -> str:
    """One synthetic receipt in the POS layout the parser expects. Override any block to make a variant."""
    return f"""ACME OUTFITTERS
{name}
{store_line}
120 Main Street
Springfield, IL 62701
Tel: (555) 010-0199

Tran. No. {tran_no}
Reg. No. 3
{when}
Cashier            JORDAN

1    LOGO TEE BLACK M          $24.99
     100000123
1    TRAVEL MUG 16OZ           $14.50
     100000456

{totals}

{payments}
"""


def render_receipt_photo(text: str, path: Path, *, barcode: str | None = TRAN_NO, rotate: float = 1.5,
                         blur: float = 0.0, size: tuple[int, int] = (1950, 2600)) -> Path:
    """Draw `text` on 'paper', add a Code39 barcode, tilt it slightly and place it on a darker 'desk'."""
    font = ImageFont.truetype(str(FONT), 40)
    lines = text.splitlines()
    paper = Image.new("L", (1000, 60 * len(lines) + 400), 250)
    draw = ImageDraw.Draw(paper)
    for i, line in enumerate(lines):
        draw.text((40, 40 + 60 * i), line, fill=20, font=font)
    if barcode:
        code = zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(barcode, zxingcpp.BarcodeFormat.Code39),
                                               scale=3)
        paper.paste(Image.fromarray(np.array(code)).convert("L").resize((900, 140)), (50, 60 * len(lines) + 120))
    desk = Image.new("L", (1950, 2600), 120)
    desk.paste(paper.rotate(rotate, expand=True, fillcolor=120), (470, 60))
    if blur:
        desk = desk.filter(ImageFilter.GaussianBlur(blur))
    if size != desk.size:
        desk = desk.resize(size)
    desk.convert("RGB").save(path, quality=92)
    return path


requires_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None or not FONT.exists(),
                                        reason="needs the Tesseract program and the DejaVu Sans Mono font")


@pytest.fixture
def config() -> DecoderConfig:
    """The standard test deployment: two approved stores and one excluded payment type."""
    return DecoderConfig(stores=STORES, excluded_tenders=frozenset({"House Account"}))


@pytest.fixture(scope="session")
def clean_photo(tmp_path_factory) -> Path:
    """A clear, slightly tilted receipt photo (rendered once per test session)."""
    return render_receipt_photo(receipt_text(), tmp_path_factory.mktemp("photos") / "clean.jpg")
