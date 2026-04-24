"""
API routes with retry + fallback resilience pattern.
Every endpoint wraps AI calls with retry → on failure → deterministic fallback.
"""
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException

from ..models.schemas import (
    APIResponse,
    SummarizeRequest,
    ChatRequest,
    TestRequest,
    FlashcardRequest,
    AudioTextRequest,
)
from ..services.retry_service import with_retry
from ..services.fallback_service import (
    fallback_summary,
    fallback_chat,
    fallback_test,
    fallback_flashcards,
    fallback_audio_text,
    fallback_process_file,
)
from ..services.ai_service import (
    ai_summarize,
    ai_chat,
    ai_generate_test,
    ai_generate_flashcards,
    ai_generate_audio_text,
)
from ..services.rag_service import chunk_text, simple_search
from ..services.file_service import process_uploaded_file

logger = logging.getLogger("eduksha.routes")
router = APIRouter(prefix="/api/v1", tags=["AI Endpoints"])

# ─── In-memory storage for demo (replace with DB in production) ───
_materials: dict = {}


@router.post("/summarize", response_model=APIResponse)
async def summarize(request: SummarizeRequest):
    """Summarize study material with AI fallback."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        data = await with_retry(ai_summarize, text, timeout=25)
        return APIResponse(success=True, usedFallback=False, data=data)
    except Exception as e:
        logger.warning(f"AI summarize failed, using fallback: {e}")
        data = fallback_summary(text)
        return APIResponse(success=True, usedFallback=True, data=data)


@router.post("/chat", response_model=APIResponse)
async def chat(request: ChatRequest):
    """Chat about study material with AI fallback."""
    query = request.query.strip()
    material_id = request.materialId.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    # Get context from stored material
    context = _materials.get(material_id, "")
    if not context:
        context = query  # Use query itself as minimal context

    # RAG: find relevant chunks
    try:
        relevant_chunks = simple_search(query, context, top_k=3)
        rag_context = "\n\n".join(relevant_chunks)
    except Exception:
        rag_context = context[:2000]

    try:
        data = await with_retry(ai_chat, query, rag_context, timeout=25)
        return APIResponse(success=True, usedFallback=False, data=data)
    except Exception as e:
        logger.warning(f"AI chat failed, using fallback: {e}")
        data = fallback_chat(query, context)
        return APIResponse(success=True, usedFallback=True, data=data)


@router.post("/generate-test", response_model=APIResponse)
async def generate_test(request: TestRequest):
    """Generate MCQ test with AI fallback."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        data = await with_retry(
            ai_generate_test, text, request.numQuestions, request.difficulty, timeout=30
        )
        # Validate response has questions
        if not data.get("questions"):
            raise ValueError("AI returned empty questions")
        return APIResponse(success=True, usedFallback=False, data=data)
    except Exception as e:
        logger.warning(f"AI test generation failed, using fallback: {e}")
        data = fallback_test(text, request.numQuestions, request.difficulty)
        return APIResponse(success=True, usedFallback=True, data=data)


@router.post("/generate-flashcards", response_model=APIResponse)
async def generate_flashcards(request: FlashcardRequest):
    """Generate flashcards with AI fallback."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        data = await with_retry(
            ai_generate_flashcards, text, request.numCards, timeout=30
        )
        if not data.get("flashcards"):
            raise ValueError("AI returned empty flashcards")
        return APIResponse(success=True, usedFallback=False, data=data)
    except Exception as e:
        logger.warning(f"AI flashcard generation failed, using fallback: {e}")
        data = fallback_flashcards(text, request.numCards)
        return APIResponse(success=True, usedFallback=True, data=data)


@router.post("/generate-audio-text", response_model=APIResponse)
async def generate_audio_text(request: AudioTextRequest):
    """Generate TTS-ready text with AI fallback."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        data = await with_retry(ai_generate_audio_text, text, timeout=25)
        return APIResponse(success=True, usedFallback=False, data=data)
    except Exception as e:
        logger.warning(f"AI audio text failed, using fallback: {e}")
        data = fallback_audio_text(text)
        return APIResponse(success=True, usedFallback=True, data=data)


@router.post("/process-file", response_model=APIResponse)
async def process_file(file: UploadFile = File(...)):
    """Process uploaded file (PDF, image, text) with fallback."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="File is required")

    try:
        contents = await file.read()
        text = await process_uploaded_file(contents, file.filename)

        if not text or len(text.strip()) < 10:
            raise ValueError("No text extracted from file")

        # Store for later RAG queries
        material_id = file.filename.replace(".", "_").lower()
        _materials[material_id] = text

        # Identify topics
        topics = []
        try:
            from ..services.rag_service import _extract_keywords
        except ImportError:
            from ..services.fallback_service import _extract_keywords
            topics = _extract_keywords(text)[:10]

        data = {
            "extractedText": text,
            "topics": topics,
            "wordCount": len(text.split()),
        }
        return APIResponse(success=True, usedFallback=False, data=data)

    except Exception as e:
        logger.warning(f"File processing failed, using fallback: {e}")
        try:
            contents = await file.read()
            raw_text = contents.decode("utf-8", errors="ignore")
            data = fallback_process_file(raw_text)
            return APIResponse(success=True, usedFallback=True, data=data)
        except Exception as e2:
            return APIResponse(
                success=False,
                error=f"Failed to process file: {str(e2)}",
            )


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "eduksha-api", "version": "1.0.0"}
