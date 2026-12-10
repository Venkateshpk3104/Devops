import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class SemanticQueryCache:
    """In-memory cosine similarity cache for near-duplicate prompt acceleration (< 5ms, $0.00)."""

    def __init__(self, similarity_threshold: float = 0.94, max_entries: int = 256):
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: List[Tuple[np.ndarray, float, Dict[str, Any]]] = []

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        # Lightweight deterministic n-gram + token hash embedding (zero extra model load)
        vec = np.zeros(512, dtype=np.float32)
        tokens = text.lower().strip().split()
        for i, tok in enumerate(tokens):
            vec[hash(tok) % 512] += 1.0
            if i + 1 < len(tokens):
                vec[hash(tok + "_" + tokens[i + 1]) % 512] += 1.5
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def lookup(self, prompt: str, budget_sec: float) -> Optional[Dict[str, Any]]:
        if not self._entries:
            return None
        q_vec = self._embed(prompt)
        best_sim = -1.0
        best_payload = None
        for emb, cached_sla, payload in self._entries:
            sim = float(np.dot(q_vec, emb))
            if sim > best_sim and cached_sla <= budget_sec + 0.25:
                best_sim = sim
                best_payload = payload
        if best_sim >= self.threshold and best_payload is not None:
            return {**best_payload, "_cache_similarity": round(best_sim, 4)}
        return None

    def store(self, prompt: str, budget_sec: float, payload: Dict[str, Any]) -> None:
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append((self._embed(prompt), budget_sec, payload))
