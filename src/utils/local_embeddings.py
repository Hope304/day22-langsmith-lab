"""Local deterministic embeddings for offline FAISS indexing.

This is a lightweight hashing embedding implementation used when the LLM
provider does not expose an embeddings API, such as DeepSeek.
"""
import hashlib
import math
import re
from typing import List

from langchain_core.embeddings import Embeddings


class LocalHashingEmbeddings(Embeddings):
    """Simple token hashing embeddings with L2 normalization."""

    def __init__(self, dim: int = 1536):
        self.dim = dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]
