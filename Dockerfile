# Receipt decoder with Tesseract OCR installed.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY receipt_decoder ./receipt_decoder
RUN pip install --no-cache-dir ".[pdf,heic]"

# Run as an unprivileged user
RUN useradd --create-home decoder
USER decoder

ENTRYPOINT ["python", "-m", "receipt_decoder"]
