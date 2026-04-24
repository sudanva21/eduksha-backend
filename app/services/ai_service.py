"""
AI Service — HuggingFace Inference API integration.
Uses Mistral-7B-Instruct as primary model.
"""
import os
import json
import re
import logging
from typing import Dict, Optional
import httpx

logger = logging.getLogger("eduksha.ai")

HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")
HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
HF_FALLBACK_MODEL = os.getenv("HF_FALLBACK_MODEL", "google/flan-t5-base")
HF_API_URL = "https://api-inference.huggingface.co/models"


async def _call_hf(prompt: str, model: str = HF_MODEL, max_tokens: int = 1024) -> str:
    """Call HuggingFace Inference API."""
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            "return_full_text": False,
        },
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{HF_API_URL}/{model}",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        result = response.json()

        if isinstance(result, list) and len(result) > 0:
            return result[0].get("generated_text", "").strip()
        elif isinstance(result, dict):
            return result.get("generated_text", str(result)).strip()
        return str(result)


async def ai_summarize(text: str) -> Dict:
    """Generate an AI-powered summary."""
    prompt = f"""<s>[INST] You are an expert academic tutor. Summarize the following study material. 
Provide:
1. A clear, concise summary (3-5 paragraphs)
2. Key concepts (list 5-8 important terms)
3. Exam tips (2-3 practical study tips)

Format your response as JSON:
{{"summary": "...", "keyConcepts": ["...", "..."], "examTips": ["...", "..."]}}

Material:
{text[:3000]}
[/INST]</s>"""

    raw = await _call_hf(prompt)
    return _parse_json_response(raw, {
        "summary": text[:500],
        "keyConcepts": [],
        "examTips": [],
    })


async def ai_chat(query: str, context: str) -> Dict:
    """Chat with AI about study material."""
    prompt = f"""<s>[INST] You are a friendly AI study assistant. Answer the student's question based on this context.
Be clear, accurate, and helpful. Use simple language.

Context from study material:
{context[:2000]}

Student's question: {query}

Format your response as JSON:
{{"answer": "your detailed answer", "sources": ["relevant topic from context"]}}
[/INST]</s>"""

    raw = await _call_hf(prompt)
    return _parse_json_response(raw, {
        "answer": "I couldn't generate an answer. Please try rephrasing your question.",
        "sources": [],
    })


async def ai_generate_test(text: str, num_questions: int = 5, difficulty: str = "medium") -> Dict:
    """Generate MCQ test questions."""
    prompt = f"""<s>[INST] You are an exam question creator. Create {num_questions} multiple choice questions from this material.
Difficulty level: {difficulty}

Material:
{text[:2500]}

Format as JSON:
{{"questions": [{{"question": "...", "options": ["A", "B", "C", "D"], "correctAnswer": 0}}], "difficulty": "{difficulty}", "topic": "..."}}

The correctAnswer is the 0-based index of the correct option.
[/INST]</s>"""

    raw = await _call_hf(prompt, max_tokens=2048)
    return _parse_json_response(raw, {
        "questions": [],
        "difficulty": difficulty,
        "topic": "",
    })


async def ai_generate_flashcards(text: str, num_cards: int = 10) -> Dict:
    """Generate flashcard Q&A pairs."""
    prompt = f"""<s>[INST] You are a study flashcard creator. Create {num_cards} flashcards from this material.
Each flashcard should test a key concept.

Material:
{text[:2500]}

Format as JSON:
{{"flashcards": [{{"question": "...", "answer": "..."}}], "topic": "..."}}
[/INST]</s>"""

    raw = await _call_hf(prompt, max_tokens=2048)
    return _parse_json_response(raw, {
        "flashcards": [],
        "topic": "",
    })


async def ai_generate_audio_text(text: str) -> Dict:
    """Generate clean, spoken-word version of text for TTS."""
    prompt = f"""<s>[INST] Rewrite this academic text for audio learning. Make it conversational, clear, and easy to listen to.
Remove references, citations, and formatting. Use natural transitions.

Text:
{text[:2500]}

Format as JSON:
{{"audioText": "...", "estimatedDuration": "X min Y sec"}}
[/INST]</s>"""

    raw = await _call_hf(prompt, max_tokens=2048)
    return _parse_json_response(raw, {
        "audioText": text[:3000],
        "estimatedDuration": "",
    })


def _parse_json_response(raw: str, default: Dict) -> Dict:
    """Try to extract JSON from AI response, fallback to default."""
    try:
        # Find JSON in response
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            parsed = json.loads(json_match.group())
            # Merge with defaults to ensure all keys exist
            for key in default:
                if key not in parsed:
                    parsed[key] = default[key]
            return parsed
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Failed to parse AI JSON: {e}")

    # If the raw response has content, use it as the main field
    if raw and len(raw) > 20:
        first_key = list(default.keys())[0]
        result = dict(default)
        result[first_key] = raw
        return result

    return default
