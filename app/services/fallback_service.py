"""
Deterministic fallback service.
Provides usable responses when AI is unavailable.
No external API calls — all logic is rule-based.
"""
import re
import logging
from typing import List, Dict

logger = logging.getLogger("eduksha.fallback")


def fallback_summary(text: str) -> Dict:
    """Extract first meaningful lines as a basic summary."""
    logger.info("Using fallback summary")
    lines = [l.strip() for l in text.split("\n") if l.strip() and len(l.strip()) > 20]
    summary_lines = lines[:10]
    summary = "\n".join(summary_lines)

    # Extract potential key concepts (capitalized phrases, bolded terms)
    concepts = _extract_keywords(text)[:8]

    return {
        "summary": summary if summary else text[:500],
        "keyConcepts": concepts,
        "examTips": ["Review the highlighted key concepts", "Focus on definitions and core terminology"],
    }


def fallback_chat(query: str, text: str) -> Dict:
    """Return the most relevant text chunk for the query."""
    logger.info("Using fallback chat")

    # Simple keyword matching
    query_words = set(query.lower().split())
    sentences = re.split(r'[.!?]+', text)
    scored = []

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 20:
            continue
        words = set(sentence.lower().split())
        overlap = len(query_words & words)
        if overlap > 0:
            scored.append((overlap, sentence))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_chunks = [s for _, s in scored[:3]]

    answer = (
        "AI is currently unavailable. Showing best possible answer from your content.\n\n"
        + "\n\n".join(best_chunks)
        if best_chunks
        else "AI is currently unavailable. Please try again later."
    )

    return {
        "answer": answer,
        "sources": ["Extracted from uploaded material"],
    }


def fallback_test(text: str, num_questions: int = 5, difficulty: str = "medium") -> Dict:
    """Generate rule-based MCQs from text using sentence-to-question conversion."""
    logger.info(f"Using fallback test generation ({num_questions} questions)")

    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 30]
    questions = []

    for i, sentence in enumerate(sentences[:num_questions]):
        # Extract key terms
        words = sentence.split()
        if len(words) < 5:
            continue

        # Simple fill-in-the-blank: remove a key word
        key_idx = len(words) // 2
        correct_answer = words[key_idx]
        blanked = " ".join(words[:key_idx] + ["_____"] + words[key_idx + 1:])

        # Generate distractors from other sentences
        distractors = _get_distractors(correct_answer, sentences, i)

        options = distractors[:3] + [correct_answer]
        # Shuffle options deterministically
        options.sort(key=lambda x: hash(x + str(i)))
        correct_idx = options.index(correct_answer)

        questions.append({
            "question": f"Fill in the blank: {blanked}",
            "options": options,
            "correctAnswer": correct_idx,
        })

    if not questions:
        questions = [{
            "question": "What is the main topic of this material?",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "correctAnswer": 0,
        }]

    return {
        "questions": questions[:num_questions],
        "difficulty": difficulty,
        "topic": "Auto-generated from content",
    }


def fallback_flashcards(text: str, num_cards: int = 10) -> Dict:
    """Generate keyword-based flashcards from text."""
    logger.info(f"Using fallback flashcard generation ({num_cards} cards)")

    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 25]
    keywords = _extract_keywords(text)
    flashcards = []

    # Method 1: Keyword-definition pairs
    for keyword in keywords[:num_cards]:
        # Find the sentence containing this keyword
        for sentence in sentences:
            if keyword.lower() in sentence.lower():
                flashcards.append({
                    "question": f"What is {keyword}?",
                    "answer": sentence,
                })
                break

    # Method 2: Sentence-based Q&A for remaining slots
    remaining = num_cards - len(flashcards)
    for sentence in sentences[:remaining]:
        if len(sentence.split()) >= 8:
            words = sentence.split()
            q_part = " ".join(words[:5])
            flashcards.append({
                "question": f"Complete: {q_part}...",
                "answer": sentence,
            })

    return {
        "flashcards": flashcards[:num_cards],
        "topic": "Auto-generated from content",
    }


def fallback_audio_text(text: str) -> Dict:
    """Clean text for TTS reading."""
    logger.info("Using fallback audio text")

    # Clean for spoken text
    cleaned = re.sub(r'\[.*?\]', '', text)  # Remove bracketed references
    cleaned = re.sub(r'\(.*?\)', '', cleaned)  # Remove parenthetical
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    # Estimate duration: ~150 words per minute
    word_count = len(cleaned.split())
    duration_min = word_count / 150

    return {
        "audioText": cleaned[:5000],
        "estimatedDuration": f"{int(duration_min)} min {int((duration_min % 1) * 60)} sec",
    }


def fallback_process_file(text: str) -> Dict:
    """Basic text extraction without AI enhancement."""
    logger.info("Using fallback file processing")

    topics = _extract_keywords(text)[:10]
    word_count = len(text.split())

    return {
        "extractedText": text,
        "topics": topics,
        "wordCount": word_count,
    }


# ─── Helpers ───

def _extract_keywords(text: str) -> List[str]:
    """Extract potential keywords/key phrases from text."""
    # Find capitalized multi-word phrases
    patterns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', text)
    # Find words after "is", "are", "defined as", etc.
    definitions = re.findall(r'(?:is|are|refers to|defined as|means)\s+([^.]+)', text, re.IGNORECASE)

    keywords = list(set(patterns))
    if not keywords:
        # Fallback: most common long words
        words = re.findall(r'\b\w{6,}\b', text.lower())
        word_freq = {}
        for w in words:
            word_freq[w] = word_freq.get(w, 0) + 1
        keywords = sorted(word_freq, key=word_freq.get, reverse=True)[:10]

    return keywords


def _get_distractors(correct: str, sentences: List[str], skip_idx: int) -> List[str]:
    """Get distractor words from other sentences."""
    distractors = set()
    for i, s in enumerate(sentences):
        if i == skip_idx:
            continue
        words = s.split()
        for w in words:
            if len(w) > 3 and w.lower() != correct.lower() and w.isalpha():
                distractors.add(w)
                if len(distractors) >= 5:
                    break
        if len(distractors) >= 5:
            break

    return list(distractors)[:3]
