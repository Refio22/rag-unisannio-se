from typing import List
import torch
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Servizio centralizzato per la generazione di embedding semantici.
    Garantisce coerenza vettoriale tra fase di indicizzazione e fase di retrieval.
    """

    def __init__(self, model_name: str = "nickprock/sentence-bert-base-italian-uncased"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_name, device=self.device)

    def encode_query(self, text: str) -> List[float]:
        """Genera il vettore normalizzato per una singola query."""
        if not text or not text.strip():
            raise ValueError("Il testo della query non può essere vuoto.")
        vector = self._model.encode(
            text.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()

    def encode_batch(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """Genera i vettori normalizzati per una lista di testi in batch."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
