"""Sentence embeddings with an on-disk cache (many runs reuse the same texts)."""
import pickle
from pathlib import Path

import numpy as np

from .config import text_hash


class Embedder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.backend = cfg["embed_backend"]
        self._model = None
        self._cache_path = Path(cfg["cache_dir"]) / f"emb_{self.backend}.pkl"
        self._cache = {}
        if self._cache_path.exists():
            with open(self._cache_path, "rb") as f:
                self._cache = pickle.load(f)
        self._dirty = False

    @property
    def name(self):
        return {"minilm": "MiniLM", "ollama": self.cfg["ollama_embed_model"], "hash": "hash"}[self.backend]

    def _encode_new(self, texts):
        if self.backend == "minilm":
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                local = Path(self.cfg["models_dir"]) / "all-MiniLM-L6-v2"
                self._model = SentenceTransformer(str(local) if local.exists() else self.cfg["embed_model"])
            return self._model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        if self.backend == "ollama":
            import ollama
            out = []
            for i in range(0, len(texts), 64):
                out.extend(ollama.embed(model=self.cfg["ollama_embed_model"], input=texts[i:i + 64])["embeddings"])
            v = np.asarray(out, dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
        if self.backend == "hash":  # offline tests only
            from sklearn.feature_extraction.text import HashingVectorizer
            v = HashingVectorizer(n_features=2048, ngram_range=(1, 2), alternate_sign=False,
                                  norm="l2").transform(texts).toarray().astype(np.float32)
            return v
        raise ValueError(self.backend)

    def encode(self, texts):
        texts = list(texts)
        keys = [text_hash(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            uniq = list(dict.fromkeys(texts[i] for i in missing))
            vecs = self._encode_new(uniq)
            for t, v in zip(uniq, vecs):
                self._cache[text_hash(t)] = np.asarray(v, dtype=np.float32)
            self._dirty = True
            self.save()
        return np.stack([self._cache[k] for k in keys]) if texts else np.zeros((0, 1), np.float32)

    def save(self):
        if self._dirty:
            tmp = self._cache_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(self._cache, f)
            tmp.replace(self._cache_path)
            self._dirty = False
