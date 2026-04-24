"""
File processing service — extracts text from PDF and text files.
Lightweight version (no OCR/Whisper — stays under 512MB).
"""
import io
import logging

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


async def process_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Route file to appropriate extractor based on extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == "pdf":
        return await extract_text_from_pdf(file_bytes)
    elif ext in ("txt", "md", "text"):
        return file_bytes.decode("utf-8", errors="ignore")
    elif ext in ("png", "jpg", "jpeg", "bmp", "tiff"):
        return f"[Image: {filename}] Image OCR requires a paid tier. Please upload PDF or text files instead."
    else:
        return f"[File: {filename}] This file type is not supported. Please upload PDF or text files."
