import random
from pydantic import BaseModel, Field
from google.genai import types

from utils.document_processor import load_document, chunk_pages
from utils.llm_generator import get_gemini_client, DEFAULT_GEMINI_MODEL


class QAPair(BaseModel):
    question: str = Field(description="A clear, specific question answerable strictly from the passage.")
    reference_answer: str = Field(description="A concise, factual reference answer based solely on the passage.")


def generate_eval_dataset(
    file_paths: list[str],
    num_questions: int = 5,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    model_name: str = DEFAULT_GEMINI_MODEL
) -> list[dict]:
    """Samples substantial chunks across documents and generates grounded Q&A pairs via Gemini."""
    # Block 1: Load, chunk, and filter out short headers/footers (< 200 chars) in one pass
    substantial_chunks = [
        c
        for path in file_paths
        for c in chunk_pages(load_document(path), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if len(c["text"]) >= 200
    ]
    if not substantial_chunks:
        return []

    # Block 2: Randomly sample chunks across the corpus and initialize Gemini once
    sampled = random.sample(substantial_chunks, min(num_questions, len(substantial_chunks)))
    client = get_gemini_client()
    dataset = []

    # Block 3: Generate one structured Q&A pair per sampled chunk
    for chunk in sampled:
        prompt = (
            "Generate 1 specific, fact-based question and concise reference answer strictly from this excerpt:\n\n"
            f"{chunk['text']}"
        )
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=QAPair,
                    temperature=0.3
                )
            )
            if res.parsed:
                dataset.append({
                    "question": res.parsed.question,
                    "reference_answer": res.parsed.reference_answer,
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "ground_truth_context": chunk["text"]
                })
        except Exception:
            continue

    return dataset