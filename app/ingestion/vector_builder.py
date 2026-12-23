from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


class LocalEmbedder:
    """Local CPU embedder using intfloat/multilingual-e5-small (384 dims)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        prepared = [t if t.startswith("passage: ") else f"passage: {t}" for t in texts]
        vectors = self.model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        prepared = query if query.startswith("query: ") else f"query: {query}"
        vector = self.model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache
def get_embedder() -> LocalEmbedder:
    """Return cached LocalEmbedder singleton."""
    settings = get_settings()
    return LocalEmbedder(settings.embedding_model)
