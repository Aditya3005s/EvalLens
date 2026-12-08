from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Loads a local SentenceTransformer embedding model (384-D for MiniLM)."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model: SentenceTransformer) -> list[list[float]]:
    """Encodes a list of strings into unit-length Python float vectors for Qdrant."""
    if not texts:
        return []
    # Block 1: Batch-encode all texts and convert NumPy array -> Python list of floats
    return model.encode(texts, normalize_embeddings=True).tolist()


def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> list[dict]:
    """Batch-encodes all chunk texts and attaches a 'vector' key to each chunk dict."""
    if not chunks:
        return []

    # Block 1: Encode every chunk's text in a single vectorized batch
    vectors = embed_texts([c["text"] for c in chunks], model)

    # Block 2: Pair each original chunk dictionary with its matching vector
    return [{**chunk, "vector": vec} for chunk, vec in zip(chunks, vectors)]