import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"]

STRICT_RAG_SYSTEM_PROMPT = """You are an accurate, grounded AI assistant for the EvalLens platform.
Answer the user's question using ONLY the provided Context Chunks below.
Rules:
1. Do NOT use outside knowledge or assume facts not explicitly stated in the context.
2. If the context does not contain enough information to answer the question, clearly state: "I cannot answer this based on the uploaded documents."
3. When possible, mention the source document and page number in brackets, like [filename.pdf, Page 1].
"""


def get_gemini_client() -> genai.Client:
    """Initializes the Google GenAI client using GEMINI_API_KEY from .env."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file.")
    return genai.Client(api_key=api_key)


def format_context(retrieved_chunks: list[dict]) -> str:
    """Formats retrieved Qdrant chunks into a labeled context string for Gemini."""
    if not retrieved_chunks:
        return "No relevant context found."

    # Block 1: Format each chunk with source/page metadata in one list comprehension
    return "\n\n---\n\n".join(
        f"[Chunk {i} | Source: {c.get('source', 'Unknown')}, Page: {c.get('page', '?')}]\n{c.get('text', '')}"
        for i, c in enumerate(retrieved_chunks, start=1)
    )


def generate_rag_answer(
    question: str,
    retrieved_chunks: list[dict],
    model_name: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.2
) -> dict:
    """Generates a grounded answer from Gemini with automatic 3-tier model fallback on 503/429."""
    client = get_gemini_client()
    user_prompt = f"Context Chunks:\n{format_context(retrieved_chunks)}\n\nQuestion: {question}\n\nAnswer:"

    # Block 1: Build deduplicated list of models to try (primary model first, then fallbacks)
    models_to_try = list(dict.fromkeys([model_name, *FALLBACK_MODELS]))

    start_time = time.perf_counter()
    last_error = None

    # Block 2: Call Gemini and automatically fall back if a model hits 503 overload or 429 rate limit
    for current_model in models_to_try:
        try:
            response = client.models.generate_content(
                model=current_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=STRICT_RAG_SYSTEM_PROMPT,
                    temperature=temperature
                )
            )
            return {
                "answer": response.text or "No response generated.",
                "llm_latency": round(time.perf_counter() - start_time, 3),
                "model": current_model,
                "error": None
            }
        except Exception as e:
            last_error = str(e)
            if "503" in last_error or "429" in last_error:
                time.sleep(1)
                continue
            break

    # Block 3: Return structured error dict instead of crashing if all models fail
    return {
        "answer": f"Gemini API Error: {last_error}",
        "llm_latency": round(time.perf_counter() - start_time, 3),
        "model": model_name,
        "error": last_error
    }