from pydantic import BaseModel
from typing import Optional, Any, List


class APIResponse(BaseModel):
    """Standardized API response wrapper."""
    success: bool
    usedFallback: bool = False
    data: Optional[Any] = None
    error: Optional[str] = None


class SummarizeRequest(BaseModel):
    text: str


class ChatRequest(BaseModel):
    query: str
    materialId: str


class TestRequest(BaseModel):
    text: str
    difficulty: str = "medium"
    numQuestions: int = 5


class FlashcardRequest(BaseModel):
    text: str
    numCards: int = 10


class AudioTextRequest(BaseModel):
    text: str


class SummaryData(BaseModel):
    summary: str
    keyConcepts: List[str] = []
    examTips: List[str] = []


class ChatData(BaseModel):
    answer: str
    sources: List[str] = []


class TestQuestion(BaseModel):
    question: str
    options: List[str]
    correctAnswer: int


class TestData(BaseModel):
    questions: List[TestQuestion]
    difficulty: str
    topic: str = ""


class FlashcardItem(BaseModel):
    question: str
    answer: str


class FlashcardData(BaseModel):
    flashcards: List[FlashcardItem]
    topic: str = ""


class AudioData(BaseModel):
    audioText: str
    estimatedDuration: str = ""


class ProcessFileData(BaseModel):
    extractedText: str
    topics: List[str] = []
    wordCount: int = 0
