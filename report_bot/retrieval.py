"""Find the passages most relevant to a section."""

import numpy as np

from .documents import Passage

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedder():
    """Return a function that maps texts to vectors. Downloads the model on first use."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME).encode


class PassageIndex:
    def __init__(self, passages: list[Passage], embed):
        if not passages:
            raise ValueError("There is no text to search")
        # Repeated headers and duplicate files would otherwise crowd out other passages.
        self.passages = list({passage.text: passage for passage in reversed(passages)}.values())[
            ::-1
        ]
        self.embed = embed
        self.vectors = self._encode([passage.text for passage in self.passages])

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self.embed(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def search(self, query: str, count: int = 6, diversity: float = 0.3) -> list[Passage]:
        """Maximal marginal relevance: relevant passages that don't repeat each other."""
        relevance = self.vectors @ self._encode([query])[0]
        chosen: list[int] = []
        repeats = np.zeros(len(self.passages))
        while len(chosen) < min(count, len(self.passages)):
            scores = (1 - diversity) * relevance - diversity * repeats
            scores[chosen] = -np.inf
            best = int(scores.argmax())
            chosen.append(best)
            repeats = np.maximum(repeats, self.vectors @ self.vectors[best])
        return [self.passages[i] for i in chosen]
