"""
File processing service — extracts text from PDF, images, and audio.
"""
import io
import logging
from typing import Optional

logger = logging.getLogger("eduksha.file_processor")


async def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF using pdfplumber."""
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise


async def extract_text_from_image(file_bytes: bytes) -> str:
    """Extract text from image using OCR (pytesseract)."""
    try:
        from PIL import Image
        import pytesseract
        image = Image.open(io.BytesIO(file_bytes))
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}")
        raise


async def process_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Route file to appropriate extractor based on extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == "pdf":
        return await extract_text_from_pdf(file_bytes)
    elif ext in ("png", "jpg", "jpeg", "bmp", "tiff"):
        return await extract_text_from_image(file_bytes)
    elif ext in ("txt", "md"):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        # For audio/video, return placeholder
        return f"[File: {filename}] Audio/video transcription requires Whisper API. File stored for processing."
