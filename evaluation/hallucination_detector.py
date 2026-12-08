from pydantic import BaseModel, Field
from google.genai import types

from utils.llm_generator import get_gemini_client, format_context, DEFAULT_GEMINI_MODEL


class ClaimCheck(BaseModel):
    claim: str = Field(description="A single factual statement extracted from the generated answer.")
    supported: bool = Field(description="True ONLY if the claim is directly supported by the retrieved context.")
    evidence_or_reason: str = Field(description="Exact quote/source supporting the claim, or why it is unsupported.")


class HallucinationReport(BaseModel):
    claims: list[ClaimCheck] = Field(description="List of all factual claims verified against the context.")


def diagnose_failure(row: dict, threshold: float = 0.8) -> list[str]:
    """Flags specific RAG failure modes (Hallucination, Retrieval Miss, Noise, Low Accuracy)."""
    # Block 1: Map each RAGAS metric key to its diagnostic failure label
    checks = [
        ("faithfulness", "Hallucination Risk (Faithfulness: {val})"),
        ("context_recall", "Retrieval Miss (Context Recall: {val})"),
        ("context_precision", "Noisy Retrieval (Context Precision: {val})"),
        ("answer_correctness", "Low Correctness ({val})"),
    ]

    # Block 2: Return formatted warning badges for any metric scoring below threshold
    return [
        label.format(val=row[key])
        for key, label in checks
        if row.get(key) is not None and row[key] < threshold
    ]


def analyze_answer_claims(
    generated_answer: str,
    retrieved_chunks: list[dict],
    model_name: str = DEFAULT_GEMINI_MODEL
) -> list[dict]:
    """Splits an answer into atomic claims and verifies each strictly against retrieved chunks."""
    client = get_gemini_client()

    # Block 1: Build strict claim-verification prompt with formatted evidence chunks
    prompt = (
        "Break the Generated Answer into individual factual claims and verify each strictly against the Retrieved Context.\n"
        "Mark 'supported' as True ONLY if explicitly stated in or directly implied by the Retrieved Context.\n\n"
        f"Retrieved Context:\n{format_context(retrieved_chunks)}\n\n"
        f"Generated Answer:\n{generated_answer}"
    )

    # Block 2: Force structured JSON output matching HallucinationReport at temperature 0.0
    try:
        res = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=HallucinationReport,
                temperature=0.0
            )
        )
        return [c.model_dump() for c in res.parsed.claims] if res.parsed else []
    except Exception:
        return []