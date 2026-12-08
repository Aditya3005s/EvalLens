import uuid
from qdrant_client import QdrantClient, models

DEFAULT_DB_PATH = "qdrant_db"
DEFAULT_COLLECTION_NAME = "evallens_docs"


def get_qdrant_client(db_path: str = DEFAULT_DB_PATH) -> QdrantClient:
    """Opens a persistent local Qdrant database on disk."""
    return QdrantClient(path=db_path)


def upsert_chunks(
    client: QdrantClient,
    embedded_chunks: list[dict],
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> int:
    """Auto-creates the Qdrant collection if needed and stores embedded chunks as Points."""
    if not embedded_chunks:
        return 0

    # Block 1: Create collection on first insert using vector dimension (384 for MiniLM)
    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=len(embedded_chunks[0]["vector"]),
                distance=models.Distance.COSINE
            )
        )

    # Block 2: Build PointStructs with deterministic IDs (re-indexing updates instead of duplicating)
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{c['source']}_{c['page']}_{c['chunk_id']}")),
            vector=c["vector"],
            payload={
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "source": c["source"],
                "page": c["page"]
            }
        )
        for c in embedded_chunks
    ]

    # Block 3: Save all points to Qdrant in one batch
    client.upsert(collection_name=collection_name, points=points)
    return len(points)


def search_similar_chunks(
    client: QdrantClient,
    query_vector: list[float],
    top_k: int = 3,
    collection_name: str = DEFAULT_COLLECTION_NAME
) -> list[dict]:
    """Finds the top-K closest chunks in Qdrant using cosine similarity."""
    if not client.collection_exists(collection_name=collection_name):
        return []

    # Block 1: Query Qdrant and extract rounded similarity score + metadata in one pass
    hits = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    return [
        {
            "score": round(h.score, 4),
            "text": h.payload.get("text", ""),
            "source": h.payload.get("source", ""),
            "page": h.payload.get("page", 0),
            "chunk_id": h.payload.get("chunk_id", -1)
        }
        for h in hits
    ]