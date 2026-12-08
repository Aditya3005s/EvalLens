import time
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from utils.document_processor import load_document, chunk_pages
from utils.embeddings import embed_chunks, embed_texts
from utils.vector_store import upsert_chunks, search_similar_chunks, DEFAULT_COLLECTION_NAME
from utils.llm_generator import generate_rag_answer, DEFAULT_GEMINI_MODEL


def ingest_document(
    file_path: str,
    embedding_model: SentenceTransformer,
    qdrant_client: QdrantClient,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> dict:
    """Runs the full ingestion pipeline: Parse -> Chunk -> Embed -> Store in Qdrant."""
    start_time = time.perf_counter()

    # Block 1: Parse file into pages, then slice into overlapping chunks and embed in one batch
    pages = load_document(file_path)
    embedded_chunks = embed_chunks(
        chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        embedding_model
    )

    # Block 2: Save vectors + metadata to Qdrant and return indexing stats
    stored_count = upsert_chunks(qdrant_client, embedded_chunks, collection_name=collection_name)
    return {
        "pages_extracted": len(pages),
        "chunks_stored": stored_count,
        "ingestion_time": round(time.perf_counter() - start_time, 3)
    }


def ask_rag(
    question: str,
    embedding_model: SentenceTransformer,
    qdrant_client: QdrantClient,
    top_k: int = 3,
    llm_model: str = DEFAULT_GEMINI_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> dict:
    """Runs the full RAG query pipeline: Embed Question -> Retrieve Chunks -> Generate Grounded Answer."""
    total_start = time.perf_counter()

    # Block 1: Retrieval stage — vectorize the question and fetch top-K matches from Qdrant
    retrieval_start = time.perf_counter()
    retrieved_chunks = search_similar_chunks(
        qdrant_client,
        query_vector=embed_texts([question], embedding_model)[0],
        top_k=top_k,
        collection_name=collection_name
    )
    retrieval_latency = round(time.perf_counter() - retrieval_start, 3)

    # Block 2: Generation stage — inject retrieved context into Gemini and capture latency + errors
    gen = generate_rag_answer(question=question, retrieved_chunks=retrieved_chunks, model_name=llm_model)

    # Block 3: Package answer, evidence chunks, and decoupled latency metrics
    return {
        "question": question,
        "answer": gen["answer"],
        "retrieved_chunks": retrieved_chunks,
        "retrieval_latency": retrieval_latency,
        "llm_latency": gen["llm_latency"],
        "total_latency": round(time.perf_counter() - total_start, 3),
        "error": gen["error"]
    }