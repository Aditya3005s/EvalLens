import time
import uuid
import pandas as pd
from qdrant_client import QdrantClient

from utils.embeddings import load_embedding_model
from utils.rag_pipeline import ingest_document
from evaluation.ragas_evaluator import evaluate_dataset


def run_configuration_benchmark(
    file_paths: list[str],
    eval_rows: list[dict],
    qdrant_client: QdrantClient,
    configs: list[dict],
    progress_callback=None
) -> pd.DataFrame:
    """Benchmarks multiple RAG configurations using isolated temporary Qdrant collections."""
    records = []

    for idx, cfg in enumerate(configs):
        chunk_size = cfg.get("chunk_size", 500)
        chunk_overlap = cfg.get("chunk_overlap", 100)
        top_k = cfg.get("top_k", 3)
        embed_name = cfg.get("embed_model", "all-MiniLM-L6-v2")

        # Block 1: Load embedding model and create an isolated temporary Qdrant collection
        embed_model = load_embedding_model(embed_name)
        temp_collection = f"bench_{uuid.uuid4().hex[:8]}"

        try:
            # Block 2: Index all documents into the temp collection and record ingestion time
            t0 = time.perf_counter()
            total_chunks = sum(
                ingest_document(
                    path, embed_model, qdrant_client,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    collection_name=temp_collection
                )["chunks_stored"]
                for path in file_paths
            )
            indexing_time = round(time.perf_counter() - t0, 3)

            # Block 3: Evaluate the test dataset against this configuration
            res_df = pd.DataFrame(
                evaluate_dataset(
                    eval_rows, embed_model, qdrant_client,
                    top_k=top_k,
                    collection_name=temp_collection
                )
            )

            # Block 4: Aggregate latency and RAGAS quality metrics for this configuration
            records.append({
                "Configuration": cfg["name"],
                "Embedding Model": embed_name,
                "Chunk Size": chunk_size,
                "Top-K": top_k,
                "Total Chunks": total_chunks,
                "Indexing Time (s)": indexing_time,
                "Avg Retrieval (s)": round(res_df["retrieval_latency"].mean(), 4),
                "Avg LLM (s)": round(res_df["llm_latency"].mean(), 3),
                "Avg Total Latency (s)": round(res_df["total_latency"].mean(), 3),
                "Faithfulness": round(res_df["faithfulness"].dropna().mean(), 3),
                "Answer Relevance": round(res_df["answer_relevance"].dropna().mean(), 3),
                "Context Precision": round(res_df["context_precision"].dropna().mean(), 3),
                "Context Recall": round(res_df["context_recall"].dropna().mean(), 3),
                "Answer Correctness": round(res_df["answer_correctness"].dropna().mean(), 3),
            })

        finally:
            # Block 5: Always delete the temporary Qdrant collection after each experiment
            if qdrant_client.collection_exists(temp_collection):
                qdrant_client.delete_collection(temp_collection)

        if progress_callback:
            progress_callback((idx + 1) / len(configs))

    return pd.DataFrame(records)