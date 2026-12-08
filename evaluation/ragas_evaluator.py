import time
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness
)

from utils.rag_pipeline import ask_rag
from utils.vector_store import DEFAULT_COLLECTION_NAME
from utils.llm_generator import get_gemini_client, DEFAULT_GEMINI_MODEL


import traceback


def _safe_score(scorer, **kwargs) -> float | None:
    """Runs one RAGAS metric scorer with retry and handles both MetricResult and raw float outputs."""
    for attempt in range(2):
        try:
            res = scorer.score(**kwargs)
            raw = res.value if hasattr(res, "value") else res
            val = float(raw) if raw is not None else None
            time.sleep(0.4)  # Pace judge requests to stay under Gemini free-tier RPM limits
            return None if (val is None or val != val) else round(val, 4)
        except Exception as e:
            err = str(e)
            if attempt == 0 and ("429" in err or "503" in err or "RESOURCE_EXHAUSTED" in err):
                time.sleep(3)
                continue
            print(f"[RAGAS Judge Error] {type(scorer).__name__}: {err}")
            traceback.print_exc()
            return None


def evaluate_dataset(
    eval_rows: list[dict],
    embedding_model: SentenceTransformer,
    qdrant_client: QdrantClient,
    top_k: int = 3,
    rag_model: str = DEFAULT_GEMINI_MODEL,
    judge_model: str = DEFAULT_GEMINI_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    progress_callback=None
) -> list[dict]:
    """Runs each question through the RAG pipeline and scores it with all 5 RAGAS metrics."""
    # Block 1: Reuse get_gemini_client() and initialize the 5 RAGAS 0.4 metric scorers once
    judge_llm = llm_factory(judge_model, provider="google", client=get_gemini_client())
    judge_emb = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    faithfulness = Faithfulness(llm=judge_llm)
    relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_emb)
    precision = ContextPrecision(llm=judge_llm)
    recall = ContextRecall(llm=judge_llm)
    correctness = AnswerCorrectness(llm=judge_llm, embeddings=judge_emb)

    results = []
    total = len(eval_rows)

    for idx, row in enumerate(eval_rows):
        question = str(row.get("question", "")).strip()
        reference = str(row.get("reference_answer", "")).strip()
        if not question:
            continue

        # Block 2: Execute the actual RAG pipeline (retrieval + generation)
        rag_out = ask_rag(
            question=question,
            embedding_model=embedding_model,
            qdrant_client=qdrant_client,
            top_k=top_k,
            llm_model=rag_model,
            collection_name=collection_name
        )
        answer = rag_out["answer"]
        chunks = rag_out["retrieved_chunks"]
        contexts = [c["text"] for c in chunks]

        # Block 3: Score metrics (skip scoring if LLM hit an API error so averages stay accurate)
        has_err = bool(rag_out.get("error"))
        has_ref = bool(reference) and not has_err

        results.append({
            "question": question,
            "reference_answer": reference,
            "generated_answer": answer,
            "retrieved_chunks": chunks,
            "faithfulness": None if has_err else _safe_score(faithfulness, user_input=question, response=answer, retrieved_contexts=contexts),
            "answer_relevance": None if has_err else _safe_score(relevancy, user_input=question, response=answer),
            "context_precision": _safe_score(precision, user_input=question, reference=reference, retrieved_contexts=contexts) if has_ref else None,
            "context_recall": _safe_score(recall, user_input=question, retrieved_contexts=contexts, reference=reference) if has_ref else None,
            "answer_correctness": _safe_score(correctness, user_input=question, response=answer, reference=reference) if has_ref else None,
            "retrieval_latency": rag_out["retrieval_latency"],
            "llm_latency": rag_out["llm_latency"],
            "total_latency": rag_out["total_latency"],
            "error": rag_out.get("error")
        })

        if progress_callback:
            progress_callback((idx + 1) / total)
        time.sleep(0.5)

    return results