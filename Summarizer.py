"""
Async Adaptive Summarizer (OpenRouter + Gemini)
------------------------------------------------
- Reads config from `.env`
- Async parallel summarization
- Auto strategy (short / medium / long)
- Works with any OpenRouter model
"""

import asyncio
import os
from typing import List
from openai import AsyncOpenAI
import tiktoken
from dotenv import load_dotenv
import re

# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.getenv("MODEL", "google/gemini-1.5-flash")

if not API_KEY:
    raise ValueError("Missing OPENROUTER_API_KEY in .env")

# Initialize async OpenRouter client
client = AsyncOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "MS1 Summarizer",
    },
)

# Prompt templates
SYSTEM_PROMPT = "You are a concise, professional summarizer."

CHUNK_PROMPT = """Summarize this text in 3–5 bullet points.
Be factual, avoid assumptions, and preserve names, dates, and key facts.

TEXT:
{chunk}
"""

REDUCE_PROMPT = """Combine the following partial summaries into one cohesive,
non-redundant summary. Keep it clear, concise, and factual.

PARTIAL SUMMARIES:
{partials}
"""

# ============================================================
# TOKEN ESTIMATION + CHUNKING
# ============================================================

def estimate_tokens(text: str) -> int:
    """Estimate tokens using tiktoken (fallback-safe)."""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~4 characters per token
        return max(1, len(text) // 4)


def chunk_by_tokens(
    text: str, max_tokens: int = 1200, overlap: int = 80
) -> List[str]:
    """Split text into overlapping chunks based on estimated tokens."""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk = enc.decode(tokens[start:end])
            chunks.append(chunk)
            if end == len(tokens):
                break
            start += max_tokens - overlap
        return chunks
    except Exception:
        # Fallback: word-based splitting
        words = text.split()
        chunk_words = max(1, int(max_tokens * 0.75))
        step = max(1, chunk_words - overlap)
        chunks = []
        for i in range(0, len(words), step):
            chunks.append(" ".join(words[i:i + chunk_words]))
        return chunks

# ============================================================
# CORE SUMMARIZATION FUNCTIONS
# ============================================================

async def summarize_chunk(chunk: str) -> str:
    """Summarize one chunk asynchronously."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHUNK_PROMPT.format(chunk=chunk)},
    ]
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


async def summarize_parallel(chunks: List[str]) -> List[str]:
    """Summarize multiple chunks concurrently."""
    tasks = [summarize_chunk(c) for c in chunks]
    return await asyncio.gather(*tasks)


async def reduce_summaries(partials: List[str]) -> str:
    """Combine smaller summaries into one cohesive result."""
    merged_text = "\n\n".join(partials)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": REDUCE_PROMPT.format(partials=merged_text)},
    ]
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.15,
    )
    return response.choices[0].message.content.strip()

# ============================================================
# STRATEGIES
# ============================================================

async def summarize_short(text: str) -> str:
    """Short text → single API call."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHUNK_PROMPT.format(chunk=text)},
    ]
    response = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


async def summarize_medium(text: str) -> str:
    """Medium text → chunk + parallel + reduce."""
    chunks = chunk_by_tokens(text, max_tokens=1200, overlap=80)
    partials = await summarize_parallel(chunks)
    return await reduce_summaries(partials)


async def summarize_long(text: str) -> str:
    """Long text → multi-level recursive summarization."""
    chunks = chunk_by_tokens(text, max_tokens=1200, overlap=100)
    partials = await summarize_parallel(chunks)
    merged = await reduce_summaries(partials)

    if estimate_tokens(merged) > 4000:
        return await summarize_medium(merged)
    return merged

# ============================================================
# MASTER ENTRY POINT
# ============================================================

def summarize_auto(text: str) -> str:
    """Auto-select summarization strategy."""
    tokens = estimate_tokens(text)
    print(f"[INFO] Text size: {tokens} tokens")

    if tokens < 1500:
        strategy = summarize_short
    elif tokens < 12000:
        strategy = summarize_medium
    else:
        strategy = summarize_long

    print(f"[INFO] Using strategy: {strategy.__name__}")
    return asyncio.run(strategy(text))

# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    sample_text = (
"test summary"
)*30  # repeat for length

    print("\n=== SUMMARY ===\n")
    summary = summarize_auto(sample_text)
    print(summary)

